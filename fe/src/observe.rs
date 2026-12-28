// What the engine did of late, for an agent that cannot see the dashboard: its telemetry added up by the second for the
// last five minutes (Log), and summed over a window as JSON (report): the timeline as busy shares, the miss heatmap as
// misses per layer, the memory, the caches, and what stands out in them.
use crate::ipc;
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};

const KEEP: usize = 300; // seconds
const KINDS: usize = 32;

#[derive(Default)]
struct Second {
    at: u64,                         // unix seconds
    busy: BTreeMap<u16, [u64; KINDS]>, // ns by telemetry row and job kind
    misses: Vec<u32>,                // the experts missed, by layer
    steps: u32,
    stats: Vec<Value>,
}

#[derive(Default)]
pub struct Log {
    seconds: VecDeque<Second>,
    rows: Vec<(String, String)>, // the hello's: name, group
    misses: Option<u16>,         // the row of the experts' misses
    kinds: Vec<String>,
    bounds: Vec<usize>, // the layers' split
    gpus: Vec<u64>,     // each stage's GPU
    requests: VecDeque<Value>, // done, the last ones
    machine: VecDeque<(u64, Value)>, // machine metrics
}

fn now() -> u64 {
    crate::unix_nanos() / 1_000_000_000
}
fn word<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    b[at..at + N].try_into().unwrap()
}
fn round(x: f64) -> f64 {
    (if x.abs() < 10. { (x * 100.).round() / 100. } else { (x * 10.).round() / 10. }) + 0. // (no -0)
}
fn mib(v: &Value) -> i64 {
    (v.as_f64().unwrap_or(0.) / 1048576.).round() as i64
}
fn list(v: &Value) -> impl Iterator<Item = &Value> {
    v.as_array().into_iter().flatten()
}

impl Log {
    fn second(&mut self) -> &mut Second {
        let at = now();
        if self.seconds.back().is_none_or(|s| s.at != at) {
            self.seconds.push_back(Second { at, ..Second::default() });
            while self.seconds.front().is_some_and(|s| s.at + (KEEP as u64) < at) {
                self.seconds.pop_front();
            }
        }
        self.seconds.back_mut().unwrap()
    }

    // another engine: its rows and layers are its own
    pub fn hello(&mut self, meta: &Value) {
        let rows: Vec<_> = list(&meta["rows"]).map(|r| (r["name"].as_str().unwrap_or("").to_owned(), r["group"].as_str().unwrap_or("").to_owned())).collect();
        self.seconds.clear();
        self.requests.clear();
        self.misses = rows.iter().position(|r| r.0 == "experts misses").map(|i| i as u16);
        self.rows = rows;
        self.kinds = list(&meta["kinds"]).map(|k| k.as_str().unwrap_or("").to_owned()).collect();
        self.bounds = list(&meta["bounds"]).map(|b| b.as_u64().unwrap_or(0) as usize).collect();
        self.gpus = list(&meta["memory"]["devices"]).map(|d| d["gpu"].as_u64().unwrap_or(0)).collect();
    }

    // an EVENTS frame: the time, then spans of 32 bytes (Ev in rt/core.h)
    pub fn events(&mut self, body: &[u8]) {
        let (misses, layers) = (self.misses, self.bounds.last().copied().unwrap_or(0));
        let second = self.second();
        for e in body.get(8..).unwrap_or_default().chunks_exact(32) {
            let row = u16::from_le_bytes(word(e, 24));
            let (layer, flags) = (i16::from_le_bytes(word(e, 28)), u16::from_le_bytes(word(e, 30)));
            if flags & 2 != 0 {
                continue; // a span that opens
            }
            if misses == Some(row) {
                if (layer as usize) < layers {
                    second.misses.resize(layers, 0);
                    second.misses[layer as usize] += u32::from_le_bytes(word(e, 20));
                }
                continue;
            }
            let span = u64::from_le_bytes(word(e, 8)).saturating_sub(u64::from_le_bytes(word(e, 0)));
            second.busy.entry(row).or_default()[(e[26] as usize).min(KINDS - 1)] += span;
        }
    }

    pub fn step(&mut self) {
        self.second().steps += 1;
    }

    pub fn stats(&mut self, stats: &Value) {
        self.second().stats.push(stats.clone());
    }

    pub fn done(&mut self, seq: &Value, end: &Value) {
        let reason = ["", "stop", "length", "cancelled", "context full"].get(end["reason"].as_u64().unwrap_or(0) as usize);
        self.requests.push_back(json!({"ended":now(), "prompt":seq["prompt"], "generated":seq["gen"], "end":reason}));
        while self.requests.len() > 20 {
            self.requests.pop_front();
        }
    }

    pub fn machine(&mut self, sys: &Value) {
        let mut sys = sys.clone();
        if let Some(map) = sys.as_object_mut() {
            map.retain(|k, _| ["cpu", "ram_used", "ram_total", "gpus", "proc_read"].contains(&k.as_str()));
        }
        self.machine.push_back((crate::unix_nanos() / 1_000_000, sys));
        while self.machine.front().is_some_and(|(t, _)| t + 1000 * (KEEP as u64) < crate::unix_nanos() / 1_000_000) {
            self.machine.pop_front();
        }
    }

    // the last `seconds`, with the frames that hold for now; notes: what stands out
    pub fn report(&self, seconds: u64, frames: &BTreeMap<u16, ipc::Record>, active: Vec<Value>, queued: usize) -> Value {
        let frame = |kind: u16| frames.get(&kind).and_then(|f| serde_json::from_slice::<Value>(&f.body).ok()).unwrap_or_default();
        let (hello, memory, stats, config) = (frame(ipc::HELLO), frame(ipc::MEM), frame(ipc::STATS), frame(ipc::CONFIG));
        let from = now().saturating_sub(seconds);
        let window: Vec<&Second> = self.seconds.iter().filter(|s| s.at >= from).collect();
        let samples: Vec<&Value> = window.iter().flat_map(|s| &s.stats).collect();
        let working: Vec<&Value> = samples.iter().copied().filter(|s| s["steps_s"].as_f64().unwrap_or(0.) > 0.).collect();
        // of the time that steps ran: an idle engine has no hit rate
        let mean = |key: &str| {
            let weight = |s: &Value| s["steps_s"].as_f64().unwrap_or(0.);
            let all: f64 = working.iter().map(|s| weight(s)).sum();
            round(working.iter().map(|s| s[key].as_f64().unwrap_or(0.) * weight(s)).sum::<f64>() / all.max(1e-9))
        };
        let rate = |key: &str| round(working.iter().map(|s| s[key].as_f64().unwrap_or(0.)).sum::<f64>() / working.len().max(1) as f64);
        let rise = |get: &dyn Fn(&Value) -> f64| match (samples.first(), samples.last()) {
            (Some(a), Some(b)) => (get(b) - get(a)).max(0.),
            _ => 0.,
        };
        let steps: u32 = window.iter().map(|s| s.steps).sum();
        let active_s = working.len() as f64 / 4.; // (a stats frame every 250 ms)

        // the lanes' busy shares of the time that steps ran
        let mut busy: BTreeMap<u16, [u64; KINDS]> = BTreeMap::new();
        for s in window.iter().filter(|s| s.steps > 0) {   // (not a start's loading)
            for (row, kinds) in &s.busy {
                let sum = busy.entry(*row).or_default();
                kinds.iter().enumerate().for_each(|(k, ns)| sum[k] += ns);
            }
        }
        let share = |ns: u64, lanes: usize| round((100. * ns as f64 / (active_s.max(0.25) * 1e9 * lanes.max(1) as f64)).min(100.));
        let lanes = |f: &dyn Fn(&str) -> bool| -> Value {
            let of: Vec<u16> = (0..self.rows.len()).filter(|&i| f(&self.rows[i].0)).map(|i| i as u16).collect();
            let mut kinds = [0u64; KINDS];
            for row in &of {
                busy.get(row).into_iter().flatten().enumerate().for_each(|(k, ns)| kinds[k] += ns);
            }
            let by: serde_json::Map<String, Value> = kinds.iter().enumerate().filter(|(_, ns)| share(**ns, of.len()) >= 0.5)
                .map(|(k, ns)| (self.kinds.get(k).cloned().unwrap_or("other".into()), json!(share(*ns, of.len())))).collect();
            json!({"busy":share(kinds.iter().sum(), of.len()), "by":by})
        };

        // the layers: where the experts are and which are missed
        let layers = self.bounds.last().copied().unwrap_or(0);
        let mut misses = vec![0u64; layers];
        for s in &window {
            s.misses.iter().enumerate().for_each(|(l, n)| misses[l] += *n as u64);
        }
        let total: u64 = misses.iter().sum();
        let moe = hello["memory"]["layer_experts"].as_u64().unwrap_or(0) > 0;
        let residency: Vec<(u64, u64)> = list(&stats["caches"]["residency"]).map(|r| (r[0].as_u64().unwrap_or(0), r[1].as_u64().unwrap_or(0))).collect();

        let machine = self.machine.back().map(|(_, m)| m.clone()).unwrap_or_default();
        let gpu_of = |stage: usize| self.gpus.get(stage).copied().unwrap_or(stage as u64);
        let mut notes: Vec<String> = Vec::new();
        let mut gpus = Vec::new();
        let mut burden = Vec::new(); // each GPU's misses a layer
        for stage in 0..self.gpus.len() {
            let gpu = gpu_of(stage);
            let real = &machine["gpus"][gpu as usize];
            let mut parts = serde_json::Map::new();
            for space in list(&memory).filter(|s| s["device"] == stage) {
                let name = space["name"].as_str().unwrap_or("").trim_start_matches(&format!("GPU{gpu} ")).to_owned();
                let name = if name == "VRAM" { "weights and workspaces".into() } else { name };
                parts.insert(name, json!(mib(&space["cap"])));
            }
            let mut g = json!({"gpu":gpu, "name":hello["memory"]["devices"][stage]["name"], "display":real["display_active"],
                "vram_mib":{"total":mib(&hello["memory"]["devices"][stage]["total"]), "used_by_all":mib(&real["mem_used"]), "engine":parts},
                "compute":lanes(&|n| n == format!("GPU{gpu} compute")), "to_gpu":lanes(&|n| n == format!("GPU{gpu} h2d"))["busy"],
                "from_gpu":lanes(&|n| n == format!("GPU{gpu} d2h"))["busy"]});
            if let (Some(&a), Some(&b)) = (self.bounds.get(stage), self.bounds.get(stage + 1)) {
                g["layers"] = json!([a, b - 1]);
                if moe {
                    let missed: u64 = misses[a..b].iter().sum();
                    g["experts_resident"] = json!(residency.iter().skip(a).take(b - a).map(|r| r.0).sum::<u64>());
                    g["experts_of"] = json!((b - a) as u64 * hello["memory"]["layer_experts"].as_u64().unwrap_or(0));
                    g["misses_per_step"] = json!(round(missed as f64 / steps.max(1) as f64));
                    g["share_of_misses"] = json!(round(100. * missed as f64 / total.max(1) as f64));
                    burden.push((gpu, missed as f64 / (b - a) as f64, 100. * missed as f64 / total.max(1) as f64));
                }
            }
            if let (Some(budget), Some(usage)) = (stats["wddm"][stage]["budget"].as_f64(), stats["wddm"][stage]["usage"].as_f64()) {
                g["windows_budget_mib"] = json!({"budget":(budget / 1048576.) as i64, "used":(usage / 1048576.) as i64});
                if usage > budget {
                    notes.push(format!("GPU{gpu} is past the VRAM Windows grants the engine: it pages, which stalls the GPU. A larger reserve_mib there leaves more free."));
                }
            }
            gpus.push(g);
        }
        burden.sort_by(|a, b| b.1.total_cmp(&a.1));
        if let [most, .., least] = burden[..]
            && steps > 20
            && total as f64 / steps as f64 > 4.
            && most.1 > 1.5 * least.1
        {
            notes.push(format!("GPU{} has {:.0}% of the expert misses, {:.1} times as many a layer as GPU{}: moving a layer or two off it (split) spreads them.",
                most.0, most.2, most.1 / least.1.max(0.01), least.0));
        }

        let caches = &stats["caches"];
        let hits = rise(&|s| s["caches"]["ngram_hits"].as_f64().unwrap_or(0.));
        let lost = rise(&|s| s["caches"]["ngram_misses"].as_f64().unwrap_or(0.));
        let reads = rise(&|s| s["xreads"].as_f64().unwrap_or(0.));
        let ram_free = (machine["ram_total"].as_f64().unwrap_or(0.) - machine["ram_used"].as_f64().unwrap_or(0.)) / 1048576.;
        let spare = ram_free - (machine["ram_total"].as_f64().unwrap_or(0.) / 8. / 1048576.).max(16384.);
        let full = |used: &str, cap: &str| caches[used].as_f64().unwrap_or(0.) > 0.9 * caches[cap].as_f64().unwrap_or(f64::MAX);
        if full("ngram_used", "ngram_cap") && hits + lost > 100. && lost > 0.1 * (hits + lost) && spare > 2048. {
            notes.push(format!("{:.0}% of the n-gram rows were read from disk, and {:.0} GiB of RAM could be used: a larger ngram_dram_mib (now {} MiB) keeps more of them.",
                100. * lost / (hits + lost), spare / 1024., mib(&caches["ngram_cap"])));
        }
        let resident: u64 = residency.iter().map(|r| r.0).sum();
        let of = layers as f64 * hello["memory"]["layer_experts"].as_f64().unwrap_or(0.);
        let on_cpu = hello["memory"]["expert_bytes"].as_f64().unwrap_or(0.) * (1. - resident as f64 / of.max(1.)); // what the cache could hold
        if reads > 50. && spare > 2048. && full("expert_used", "expert_cap") && caches["expert_cap"].as_f64().unwrap_or(0.) < 0.95 * on_cpu {
            notes.push(format!("{reads:.0} experts were read from disk in this window, and {:.0} GiB of RAM could be used: a larger expert_dram_mib (now {} MiB) keeps more of them.",
                spare / 1024., mib(&caches["expert_cap"])));
        }
        if queued > 0 {
            notes.push(format!("{queued} requests wait for a slot: more slots (or KV pages) let more run at once."));
        }
        if steps == 0 {
            notes.push("Nothing ran in this window: send the kind of request to tune for, or POST /tune/measure, then look again.".into());
        }

        let disk = {
            let in_window: Vec<_> = self.machine.iter().filter(|(t, _)| t / 1000 >= from).collect();
            match (in_window.first(), in_window.last()) {
                (Some(a), Some(b)) if b.0 > a.0 && b.1["proc_read"].as_f64() >= a.1["proc_read"].as_f64() =>
                    Some(round((b.1["proc_read"].as_f64().unwrap_or(0.) - a.1["proc_read"].as_f64().unwrap_or(0.)) / 1048576. / ((b.0 - a.0) as f64 / 1000.))),
                _ => None,
            }
        };
        let compute: Vec<(u64, Option<u16>)> = (0..self.gpus.len()).map(|s| gpu_of(s))
            .map(|g| (g, self.rows.iter().position(|r| r.0 == format!("GPU{g} compute")).map(|i| i as u16))).collect();
        // at most 60 rows of the window, each over `every` seconds
        let every = seconds.div_ceil(60).max(1);
        let mut columns = vec!["seconds_ago".to_owned(), "generated_tok_s".into(), "prompt_tok_s".into(), "expert_misses".into()];
        columns.extend(compute.iter().map(|(g, _)| format!("GPU{g}_busy")));
        let mut table: BTreeMap<u64, Vec<&Second>> = BTreeMap::new();
        for s in window.iter().filter(|s| s.steps > 0) {
            table.entry((now().saturating_sub(s.at)) / every).or_default().push(s);
        }
        let over = |s: &[&Second], f: &dyn Fn(&Second) -> f64| round(s.iter().map(|s| f(s)).sum::<f64>() / every as f64);
        let quarter = |s: &Second, key: &str| s.stats.iter().map(|v| v[key].as_f64().unwrap_or(0.) / 4.).sum::<f64>(); // (four frames a second)
        let history: Vec<Value> = table.iter().rev().map(|(ago, s)| {
            let mut row = vec![json!(ago * every), json!(over(s, &|s| quarter(s, "gen_s"))), json!(over(s, &|s| quarter(s, "prefill_s"))),
                json!(over(s, &|s| s.misses.iter().map(|&n| n as f64).sum()))];
            row.extend(compute.iter().map(|(_, r)| json!(over(s, &|s| r.and_then(|r| s.busy.get(&r)).map_or(0., |k| k.iter().sum::<u64>() as f64 / 1e7)).min(100.))));
            json!(row)
        }).collect();

        let value = |key: &str| list(&config["items"]).find(|i| i["key"] == key).map(|i| i["value"].clone()).unwrap_or_default();
        let mut out = json!({
            "window_s":seconds, "worked_s":active_s, "notes":notes,
            "speed":{"generated_tok_s":rate("gen_s"), "prompt_tok_s":rate("prefill_s"), "step_ms":mean("step_ms"), "steps":steps,
                "active":active.len(), "queued":queued, "slots":hello["slots"], "drafts_s":rate("drafts_s"), "drafts_kept_percent":mean("mtp_accept")},
            "gpus":gpus,
            "cpu":{"workers":lanes(&|n| n.starts_with("CPU w") || n.starts_with("CPU ")), "machine_percent":machine["cpu"]},
            "disk":{"io_lanes":lanes(&|n| n.starts_with("IO")), "engine_read_mib_s":disk},
            "ram_mib":{"total":mib(&machine["ram_total"]), "free":ram_free as i64, "expert_cache":mib(&caches["expert_used"]), "expert_cache_cap":mib(&caches["expert_cap"]),
                "ngram_cache":mib(&caches["ngram_used"]), "ngram_cache_cap":mib(&caches["ngram_cap"]), "snapshots":mib(&caches["snapshot_used"]), "snapshots_cap":mib(&caches["snapshot_cap"])},
            "kv":{"context":hello["ctx"], "pages":hello["kv_pages"], "page_tokens":hello["kv_page_tokens"], "format":hello["kv_format"]},
            "requests":{"active":active, "done":self.requests},
            "history":{"columns":columns, "rows":history},
        });
        if moe {
            out["experts"] = json!({"hit_percent":mean("expert_hit"), "misses_s":rate("miss_s"), "promoted_s":rate("promo_s"), "read_from_disk":reads,
                "policy":value("expert_policy"), "columns":["layer", "in_vram", "in_ram", "misses_per_step"],
                "layers":(0..layers).map(|l| { let r = residency.get(l).copied().unwrap_or_default(); json!([l, r.0, r.1, round(misses[l] as f64 / steps.max(1) as f64)]) }).collect::<Vec<_>>()});
        }
        if hits + lost > 0. {
            out["ngrams"] = json!({"hit_percent":round(100. * hits / (hits + lost)), "rows_from_disk":lost});
        }
        out
    }
}
