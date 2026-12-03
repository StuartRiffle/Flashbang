// Settings page: the engine's settings (F_CONFIG: rt/config.h) by section, changed with POST /settings and saved to
// flashbang.yaml at once. A setting at its default shows "Auto": the runtime decides (a default is written commented
// out, so a new default reaches it). Restart settings apply after "Restart engine"; drain ones rebuild the memory
// between steps (a dense model restarts for them too). The Memory page owns the budgets and DRAM caches; a few
// developer knobs are only in the file and on the command line. The Server card holds the front end's own settings
// (/server: the port, the model alias, the Chat page's history and its folder), there with or without an engine. With no engine running (none loaded, or
// it stopped) the front end still serves and saves the settings; a stopped engine's banner gives its reason and the
// settings changed since it last ran, with Undo and restart.
import { st, fmtBytes } from "./state.js";
import { primaryMemoryKeys } from "./memory-plan.js";

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const HIDDEN = new Set(["model", "ipc", "stats", "poll_spin_us", "poll_max_us", "yarn_original", "worker_affinity",
  "reasoning_budget_percent", "reasoning_budget_levels"]);
const ICON = {   // 16 x 16 strokes, like the navigation's
  gpu: '<rect x="2" y="4" width="12" height="8" rx="1"/><rect x="5" y="6.5" width="3" height="3"/><path d="M4 12v2M7 12v2M10 12v2M14 6h1M14 10h1"/>',
  cpu: '<rect x="4" y="4" width="8" height="8" rx="1"/><path d="M6 2v2M10 2v2M6 12v2M10 12v2M2 6h2M2 10h2M12 6h2M12 10h2"/>',
  streams: '<path d="M2 4h9M2 8h12M2 12h7"/>',
  clock: '<circle cx="8" cy="8" r="6"/><path d="M8 4.5V8l2.5 1.5"/>',
  mtp: '<path d="M2 4l5 4-5 4zM8 4l5 4-5 4z"/>',
  eye: '<path d="M1.5 8s2.5-4.5 6.5-4.5S14.5 8 14.5 8 12 12.5 8 12.5 1.5 8 1.5 8z"/><circle cx="8" cy="8" r="2"/>',
  experts: '<rect x="2" y="2" width="5" height="5" rx="1"/><rect x="9" y="2" width="5" height="5" rx="1"/><rect x="2" y="9" width="5" height="5" rx="1"/><rect x="9" y="9" width="5" height="5" rx="1"/>',
  chat: '<path d="M2.5 3h11v7.5h-6L4.5 13v-2.5h-2z"/>',
  disk: '<ellipse cx="8" cy="4" rx="5.5" ry="2"/><path d="M2.5 4v8c0 1.1 2.5 2 5.5 2s5.5-.9 5.5-2V4M2.5 8c0 1.1 2.5 2 5.5 2s5.5-.9 5.5-2"/>',
  more: '<circle cx="4" cy="8" r="1"/><circle cx="8" cy="8" r="1"/><circle cx="12" cy="8" r="1"/>',
};

export function settings(host, banner, pathEl, restartBtn, msg) {
  let cfg = null, editing = false, msgTimer = 0, served = 0;   // served: the port the front end serves on
  const custom = new Set();   // keys switched to Custom here, kept so even while their value equals the default
  const item = (k) => cfg.items.find((s) => s.key === k);
  const val = (k) => item(k)?.value;
  const h = () => st.hello || {};
  const qfn = () => h().memory?.kind === "qfn";
  const experts = () => qfn() || h().memory?.kind === "dsf";   // a model with an expert cache (DSF: the CPU policy only)
  const ngpu = () => h().gpus || 1;
  const gpuName = (d) => `GPU${d}${st.sys?.gpus?.[d] ? " · " + st.sys.gpus[d].name.replace("NVIDIA GeForce ", "") : ""}`;

  function say(text, sticky) {
    msg.textContent = text;
    clearTimeout(msgTimer);
    if (!sticky) msgTimer = setTimeout(() => (msg.textContent = ""), 4000);
  }

  async function post(key, value) {
    const changes = typeof key === "object" ? key : { [key]: value };
    say("Saving…", true);
    try {
      const r = await (await fetch("/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes) })).json();
      say(r.error?.message || r.error || "Saved");
    } catch { say("The front end did not answer", true); }
  }

  // the Server card: read, or changed and read back; a new port moves this page there
  async function server(changes) {
    let s;
    try {
      const r = await fetch("/server", changes && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(changes) });
      s = await r.json();
      if (!r.ok) return say(s.error?.message || r.statusText, true);
    } catch { return say("The front end did not answer", true); }
    if (changes) say("Saved");
    if (changes?.port && s.serving !== served) {
      say(`Moving to port ${s.serving}…`, true);
      location.href = `${location.protocol}//${location.hostname}:${s.serving}/#settings`;
      return;
    }
    served = s.serving;
    const field = (input, send) => {
      input.onfocus = () => (editing = true);
      input.onblur = () => (editing = false);
      input.onkeydown = (k) => { if (k.key === "Enter") send(); };
      return input;
    };
    const port = field(el("input"), () => apply.click()), apply = el("button", "", "Apply");
    port.type = "number";
    port.min = 1;
    port.max = 65535;
    port.value = s.port;
    port.setAttribute("aria-label", "Port");
    apply.disabled = true;
    port.oninput = () => (apply.disabled = !(+port.value >= 1 && +port.value <= 65535) || +port.value === s.port);
    apply.onclick = () => { if (!apply.disabled) { editing = false; server({ port: +port.value }); } };
    const ports = el("div", "inline");
    ports.append(port, apply);
    const alias = field(el("input", "wide"), () => alias.blur());
    alias.value = s.alias;
    alias.placeholder = "none";
    alias.setAttribute("aria-label", "Model alias");
    alias.onchange = () => { editing = false; server({ alias: alias.value }); };
    const line = (label, control, help) => {
      const r = el("div", "setrow"), lab = el("div", "setl"), ctl = el("div", "setc");
      lab.append(el("div", "setk", label), el("div", "seth", help));
      ctl.append(control);
      r.append(lab, ctl);
      return r;
    };
    const history = el("button", `switch${s.chat_history ? " on" : ""}`);
    history.setAttribute("role", "switch");
    history.setAttribute("aria-checked", String(s.chat_history));
    history.setAttribute("aria-label", "Chat history");
    history.onclick = () => server({ chat_history: !s.chat_history });
    const folder = el("div", "stack"), picks = el("div", "inline"), change = el("button", "", "Change…");
    change.onclick = async () => {
      try {
        const r = await (await fetch("/pick-folder", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ start: s.chats_dir }) })).json();
        if (r.path) server({ chats_dir: r.path });
      } catch { say("The front end did not answer", true); }
    };
    picks.append(change);
    if (!s.chats_default) {
      const reset = el("button", "", "Default");
      reset.onclick = () => server({ chats_dir: "" });
      picks.append(reset);
    }
    folder.append(el("code", "set-folder", s.chats_dir), picks);
    document.getElementById("set-server-rows").replaceChildren(
      line("Port", ports, s.flag ? `This run serves on ${s.serving}, set by --port; a change here is saved for when the app starts without it.`
        : `The API (http://127.0.0.1:${s.serving}/v1 for coding clients) and this dashboard. A change moves both at once: requests in flight finish on the old port, this page follows, and clients need the new address. Default: 11434.`),
      line("Model alias", alias, `A second name /v1/models lists for the loaded model, whichever it is (now ${s.model || "none: no model loaded"}), ` +
        "so a client set up with it keeps working when the model changes. Requests go to the loaded model whatever name they give. Empty: no alias. Default: current."),
      line("Chat history", history, "Saves every chat on the Chat page as a JSON file, its images and files inside, to resume or delete there. " +
        "Off: a chat lasts as long as the page. Default: off."),
      ...(s.chat_history ? [line("Chat folder", folder, "One JSON file per chat; chats already in the old folder stay there. Default: chats in the data folder.")] : []));
  }

  // undo: first the settings the stopped engine last ran with
  async function restart(undo) {
    restartBtn.disabled = true;
    say("Restarting the engine: it reloads the model (about 30 s)…", true);
    try {
      const r = await fetch("/restart", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ undo }) });
      if (!r.ok) say((await r.json()).error?.message || r.statusText, true);
    } catch { /* the link drops while it restarts */ }
    setTimeout(() => (restartBtn.disabled = false), 5000);
  }
  restartBtn.onclick = () => restart(false);

  // ---- controls: each takes the setting's record and returns an element
  function seg(it, opts, onPick = (v) => post(it.key, v), current = it.value) {
    const box = el("div", "seg");
    for (const [v, text, title] of opts) {
      const b = el("button", v === current ? "on" : "", text);
      b.setAttribute("aria-pressed", String(v === current));
      if (title) b.title = title;
      b.onclick = () => { if (v !== current) onPick(v); };
      box.append(b);
    }
    return box;
  }

  function toggle(it) {
    const on = it.value === "1", b = el("button", `switch${on ? " on" : ""}`);
    b.setAttribute("role", "switch");
    b.setAttribute("aria-checked", String(on));
    b.setAttribute("aria-label", it.key);
    b.onclick = () => post(it.key, on ? "0" : "1");
    return b;
  }

  function slider(label, value, min, max, step, fmt, send) {
    const box = el("div", "budget-slider"), range = el("input"), out = el("output", "", fmt(value));
    range.type = "range";
    range.min = min;
    range.max = Math.max(min, max);
    range.step = step;
    range.value = value;
    range.setAttribute("aria-label", label);
    range.oninput = () => { editing = true; out.textContent = fmt(+range.value); };
    range.onchange = () => { editing = false; send(+range.value); };
    range.onblur = () => (editing = false);
    box.append(range, out);
    return box;
  }

  // Auto (the default), optionally Off (a value), or Custom: build(box) adds the custom controls
  function autoOr(it, build, { autoText = "Auto", off } = {}) {
    const mode = off !== undefined && it.value === off ? "off" : it.value !== it.default || custom.has(it.key) ? "custom" : "auto";
    const box = el("div", "stack"), opts = [["auto", autoText]];
    if (off !== undefined) opts.push(["off", "Off"]);
    opts.push(["custom", "Custom"]);
    box.append(seg(it, opts, (m) => {
      if (m === "custom") { custom.add(it.key); render(); return; }
      custom.delete(it.key);
      post(it.key, m === "off" ? off : it.default);
    }, mode));
    if (mode === "custom") build(box);
    return box;
  }

  // a number: Auto, maybe Off, or a slider from the value in force (cur when at Auto); vals: a coarse slider over a list
  function auto(it, { min, max, step = 1, fmt = String, cur, off, autoText, vals }) {
    return autoOr(it, (box) => {
      const v = it.value !== it.default && it.value !== off ? +it.value : cur ?? +it.default;
      if (vals) {
        const list = [...new Set([...vals, v])].sort((a, b) => a - b);
        box.append(slider(it.key, list.indexOf(v), 0, list.length - 1, 1, (i) => fmt(list[i]), (i) => post(it.key, String(list[i]))));
      } else box.append(slider(it.key, Math.min(Math.max(v, min), max), min, max, step, fmt, (n) => post(it.key, String(n))));
    }, { autoText, off });
  }

  // a size over a list of values (MiB or GiB), the first maybe 0: off
  function sizes(it, list, unit) {
    const v = +it.value, all = [...new Set([...list, v])].sort((a, b) => a - b), f = (n) => (n ? fmtBytes(n * unit) : "Off");
    return slider(it.key, all.indexOf(v), 0, all.length - 1, 1, (i) => f(all[i]), (i) => post(it.key, String(all[i])));
  }

  const gpuPick = (it, autoText) => seg(it, [[it.default, autoText], ...Array.from({ length: ngpu() }, (_, d) => [String(d), `GPU${d}`, gpuName(d)])]);

  // the first layer of each GPU after GPU0, one slider each, kept increasing
  function split(it) {
    const n = ngpu(), layers = h().bounds?.at(-1) || 48;
    return autoOr(it, (box) => {
      let b = it.value !== it.default ? it.value.split(",").map(Number) : (h().bounds || []).slice(1, -1);
      if (b.length !== n - 1) b = Array.from({ length: n - 1 }, (_, i) => Math.round(layers * (i + 1) / n));
      b.forEach((x, i) => box.append(slider(`GPU${i + 1} first layer`, x, 1, layers - 1, 1, (v) => `GPU${i + 1} from layer ${v}`, (v) => {
        b[i] = v;
        for (let j = i + 1; j < b.length; j++) b[j] = Math.max(b[j], b[j - 1] + 1);
        for (let j = i - 1; j >= 0; j--) b[j] = Math.min(b[j], b[j + 1] - 1);
        post(it.key, b.join(","));
      })));
    });
  }

  // per-GPU MiB lists (expert_mib): no cap, or a slider per GPU
  function gpuMib(it) {
    return autoOr(it, (box) => {
      const vals = it.value ? it.value.split(",").map(Number) : [];
      const tot = (d) => Math.floor((st.sys?.gpus?.[d]?.mem_total || 24 * 2 ** 30) / 2 ** 20);
      const all = Array.from({ length: ngpu() }, (_, d) => vals[Math.min(d, vals.length - 1)] || tot(d));
      all.forEach((v, d) => box.append(slider(`GPU${d} expert cache cap`, v, 1024, tot(d), 256, (n) => `GPU${d} ≤ ${fmtBytes(n * 2 ** 20)}`, (n) => {
        all[d] = n;
        post(it.key, all.join(","));
      })));
    }, { autoText: "No cap" });
  }

  function path(it, autoText) {
    return autoOr(it, (box) => {
      const inp = el("input", "wide");
      inp.value = it.value;
      inp.placeholder = "a folder";
      inp.setAttribute("aria-label", it.key);
      inp.onfocus = () => (editing = true);
      inp.onblur = () => (editing = false);
      inp.onchange = () => { editing = false; post(it.key, inp.value); };
      inp.onkeydown = (k) => { if (k.key === "Enter") inp.blur(); };
      box.append(inp);
    }, { autoText });
  }

  function workers(it) {
    const cpu = it.key === "workers", count = +it.value, cores = st.sys?.cores || 64;
    const mode = cpu ? (count > 0 ? "custom" : val("worker_affinity") === "none" ? "all" : count < 0 ? "half" : "core") : count > 0 ? "custom" : "auto";
    if (!cpu) return auto(it, { min: 1, max: cores, cur: st.stats?.workers || 8, fmt: (n) => `${n} threads` });
    const box = el("div", "stack"), select = el("select");
    select.setAttribute("aria-label", "CPU workers");
    for (const [v, text] of [["core", "Auto: one per physical core"], ["half", "Half the physical cores"], ["all", "Every logical CPU, unpinned"], ["custom", "Custom"]]) {
      const o = el("option", "", text);
      o.value = v;
      select.append(o);
    }
    select.value = mode;
    select.onchange = () => {
      const m = select.value, n = m === "custom" ? Math.max(4, st.stats?.workers || 4) : m === "half" ? -1 : 0;
      post({ workers: String(n), worker_affinity: m === "all" ? "none" : "core" });
    };
    box.append(select);
    if (mode === "custom") box.append(slider("CPU worker count", count, 4, Math.max(4, cores, count), 1, (n) => `${n} threads`,
      (n) => post({ workers: String(n), worker_affinity: "core" })));
    return box;
  }

  function generic(it) {
    if (it.type === "bool") return toggle(it);
    if (it.type === "choice") return seg(it, it.choices.split(",").map((c) => [c, c]));
    const inp = el("input", it.type === "str" ? "wide" : "");
    inp.type = it.type === "int" ? "number" : "text";
    inp.value = it.value;
    inp.setAttribute("aria-label", it.key);
    inp.onfocus = () => (editing = true);
    inp.onblur = () => (editing = false);
    inp.onchange = () => { editing = false; post(it.key, inp.value); };
    inp.onkeydown = (k) => { if (k.key === "Enter") inp.blur(); };
    return inp;
  }

  // the reasoning budget: Off, Auto (a share of the output limit by reasoning effort), one share, or one per effort
  function reasoning(it) {
    const box = el("div", "stack"), auto = [25, 50, 75];
    box.append(seg(it, [["off", "Off"], ["auto", "Auto", "Low reasoning effort 25%, medium 50%, high 75%"], ["percent", "Percent"], ["custom", "Custom"]]));
    if (it.value === "percent") {
      const p = item("reasoning_budget_percent");
      box.append(slider("Reasoning budget", +p.value, 5, 95, 5, (n) => `${n}% of the output limit`, (n) => post(p.key, String(n))));
    } else if (it.value === "custom") {
      const l = item("reasoning_budget_levels"), v = auto.map((d, i) => +l.value.split(",")[i] || d);
      ["Low", "Medium", "High"].forEach((name, i) => box.append(slider(`${name} reasoning effort`, v[i], 5, 95, 5, (n) => `${name} effort: ${n}%`, (n) => {
        v[i] = n;
        post(l.key, v.join(","));
      })));
    }
    return box;
  }

  const fmtTok = (n) => (n >= 1024 ? `${+(n / 1024).toFixed(1)}K tokens` : `${n} tokens`);
  const FORMATS = { f32: "FP32", f16: "FP16", bf16: "BF16", e4m3: "FP8" };
  const formats = (it) => seg(it, it.choices.split(",").map((c) => [c, FORMATS[c] || c]));
  const multi = () => ngpu() > 1;

  // the sections: [key, label, control, help, shown]
  const SECTIONS = () => [
    ["GPUs", "gpu", [
      ["gpus", "GPUs in use", (it) => {
        const n = Math.max(1, st.sys?.gpus?.length || ngpu());   // more than the machine has means all of them
        return seg(it, Array.from({ length: n }, (_, i) => [String(i + 1), String(i + 1)]), (v) => post(it.key, v), String(Math.min(+it.value, n)));
      }, "How many GPUs the engine runs on, in order."],
      ["split", "Layer split", split, "Which layers each GPU runs. Auto divides them by each GPU's speed in a short benchmark at startup, counting the output head as part of the last GPU's work. DeepSeek splits only where its layers allow.", multi],
      ["head_gpu", "Last stage", (it) => gpuPick(it, "Auto"), "The GPU that runs the last layers, the output head and the MTP layer. Auto: the last GPU.", multi],
      ["residual_format", "Handoff between GPUs", formats, "The activations passed from one GPU to the next. 16-bit halves the PCIe traffic and is slightly less exact.", multi],
      ["expert_mib", "Expert cache cap", gpuMib, "The most VRAM each GPU gives the expert cache. Without a cap it takes what the budget leaves.", qfn],
    ]],
    ["CPU", "cpu", [
      ["workers", "CPU workers", workers, "Threads that compute the experts the GPUs miss, and the other CPU work."],
      ["io_workers", "IO workers", workers, "Threads that read the model, expert bundles and n-gram rows. Auto: as many as the CPU workers."],
      ["cpu_domains", "CPU domains", (it) => seg(it, [["numa", "NUMA nodes"], ["l3", "L3 caches"], ["one", "One"]]),
        "Groups the CPU experts and their DRAM caches by NUMA node, by L3 cache (a Ryzen's CCDs), or as one.", qfn],
      ["direct_io", "Direct IO", toggle, "Reads the model and snapshot files past the OS file cache, so only Flashbang's own caches hold them in RAM."],
    ]],
    ["Streams and formats", "streams", [
      ["slots", "Streams in VRAM", (it) => auto(it, { min: 2, max: 64, cur: h().slots, fmt: (n) => `${n} streams` }),
        "Streams that run at once; more wait and take turns a KV page at a time. Auto sizes them to the free VRAM."],
      ["kv_pages", "KV cache", (it) => {
        const ctxPages = Math.ceil((+val("context") || 32768) / 128), kvb = h().kv_token_bytes || 0;
        return auto(it, { min: ctxPages, max: Math.max(8192, 4 * (h().kv_pages || 0)), step: 64, cur: h().kv_pages,
          fmt: (n) => `${fmtTok(n * 128)}${kvb ? " · " + fmtBytes(n * 128 * kvb) : ""}` });
      }, "Room for the running streams' tokens, at least one full context. Auto: 1536 tokens a stream."],
      ["yarn_factor", "Long context (YaRN)", (it) => seg(it, [["1", "Off"], ["2", "2× · 512K"], ["4", "4× · 1M"]]),
        "Stretches the native 262K positions to 512K or about 1M tokens. It changes short prompts a little too: leave it off unless needed."],
      ["kv_format", "KV cache format", formats, "FP8 (E4M3, without scales) halves the KV cache of FP16. The Qwen models only: DeepSeek and Inkling use FP16 instead."],
      ["state_format", "Recurrent state format", formats, "The GDN state of every stream, a fixed size whatever its length; FP32 doubles it."],
    ]],
    ["Scheduling", "clock", [
      ["waves", "Waves", (it) => auto(it, { min: 1, max: 8, cur: st.waves || 2, fmt: (n) => `${n} waves` }),
        "Steps in flight at once, each with its own workspaces. Auto: two per GPU for QFN (they fill the gaps of the CPU experts), about four in all for DeepSeek, one per GPU for dense models."],
      ["stage0_waves", "Waves in the first GPU", (it) => auto(it, { min: 1, max: Math.max(1, st.waves || 2), cur: Math.max(1, Math.round((st.waves || 2) / ngpu())), fmt: (n) => `${n} waves` }),
        "More fill the gaps of one wave's CPU experts, fewer keep the waves pipelined over the GPUs. Auto: the waves over the GPUs.", multi],
      ["prefill_budget", "Prompt tokens per step", (it) => auto(it, { min: 16, max: 256, step: 16, cur: 256, autoText: "No cap", fmt: fmtTok }),
        "Caps the prompt tokens a step takes beside the decoding streams: smoother decoding, a later first token."],
      ["prefill_overlap", "Prompt chunks in flight", (it) => auto(it, { min: 2, max: 6, off: "1", cur: 3, fmt: (n) => `${n} chunks` }),
        "A prompt's next chunks start on idle waves while its last one runs, so GPU work overlaps the CPU experts. Auto: 3.", qfn],
      ["graphs", "CUDA graphs", (it) => auto(it, { min: 1, max: 64, off: "0", cur: 16, fmt: (n) => `up to ${fmtTok(n)}` }),
        "Prepared at startup for steps of up to this many tokens; bigger steps launch kernel by kernel. More cost startup time and VRAM. Auto: 16."],
    ]],
    ["Speculative decoding", "mtp", [
      ["mtp", "MTP drafts", toggle, "Drafts tokens with the model's MTP layer (a token per step) or DeepSeek's DSpark drafter (a block of up to 5) and checks them in the next step: faster at light load."],
      ["mtp_streams", "Draft up to", (it) => auto(it, { min: 1, max: 64, cur: h().mtp_streams || 8, fmt: (n) => `${n} streams` }),
        "Drafting stops above this many running streams (under load the GPUs do better without), and that many slots keep a second state buffer (DeepSeek: every slot may draft, each step checks the drafts that pay for their cost). Auto: 8; dense models measure it at startup.",
        () => val("mtp") === "1"],
    ]],
    ["Vision", "eye", [
      ["vision", "Images", toggle, "Loads the vision encoder so chat requests can carry images; its weights and workspace take VRAM."],
      ["vision_max_tokens", "Largest image", (it) => auto(it, { min: 256, max: 4096, step: 256, cur: 1024,
        fmt: (n) => `${n} tokens · ${Math.round(Math.sqrt(n)) * 32} px²` }), "Bigger images are scaled down to this many tokens of 32 × 32 pixels. Auto: 1024.", () => val("vision") === "1"],
      ["vision_gpu", "Vision GPU", (it) => gpuPick(it, "Auto"), "Where the encoder runs, between that GPU's steps. Auto: the GPU with the most SMs.",
        () => val("vision") === "1" && multi()],
    ]],
    ["Chat", "chat", [
      ["reasoning_budget", "Reasoning budget", reasoning,
        "The most of a reply's output limit the model may spend thinking; past it the thinking is closed, so the reply still answers. " +
        "Auto: 25% at low reasoning effort, 50% at medium, 75% at high (and without an effort). A request's reasoning_budget_tokens overrides it."],
    ]],
    ["Experts", "experts", [
      ["expert_policy", "Cache misses", (it) => seg(it, [["cpu", "CPU"], ["upload", "Upload"], ["hybrid", "Hybrid"]]),
        "Experts the GPU cache misses: computed on the CPU, uploaded to the GPU, or uploaded only for steps with a long prompt (hybrid).", qfn],
      ["promote", "Promotions", toggle, "Swaps hot experts into the GPU cache while serving. Off keeps the same residency every run, for A/B tests.",
        () => experts() && (!qfn() || val("expert_policy") === "cpu")],
      ["preload", "Preload", (it) => seg(it, [["off", "Off"], ["background", "While serving"], ["wait", "Before serving"]]),
        "Fills the expert DRAM cache, and the n-gram table if it fits whole, at startup.", experts],
      ["expert_upload_rows", "Upload from", (it) => auto(it, { min: 1, max: 32, cur: 1, fmt: (n) => `${n} token${n > 1 ? "s" : ""}` }),
        "Uploads a missing expert only when this many tokens route to it; thinner misses compute on the CPU. Auto: every miss.", () => qfn() && val("expert_policy") !== "cpu"],
      ["expert_upload_min", "Long prompt", (it) => auto(it, { min: 16, max: 1024, step: 16, cur: 128, fmt: fmtTok }),
        "A prompt segment this long makes a step a long-prompt step: hybrid uploads only for those, with the threshold below. Auto: 128.",
        () => qfn() && val("expert_policy") !== "cpu"],
      ["expert_prefill_rows", "Upload from, long prompts", (it) => auto(it, { min: 1, max: 32, cur: +val("expert_upload_rows") || 1, autoText: "Same", fmt: (n) => `${n} token${n > 1 ? "s" : ""}` }),
        "The upload threshold for long-prompt steps.", () => qfn() && val("expert_policy") !== "cpu"],
      ["expert_host_copies", "Keep host copies", toggle, "Keeps uploaded experts in the DRAM cache too, so evicting one needs no copy back.",
        () => qfn() && val("expert_policy") !== "cpu"],
    ]],
    ["Prompt cache", "disk", [
      ["kv_dram_mib", "Snapshots in RAM", (it) => sizes(it, [0, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536], 2 ** 20),
        "Recent streams' KV cache and state: a request that starts with a cached prefix resumes there instead of prefilling it."],
      ["kv_min_tokens", "Snapshot streams from", (it) => auto(it, { off: "0", cur: 256, vals: [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384], fmt: fmtTok }),
        "Streams shorter than this get no snapshot at their end; chat and code completion cache points are kept anyway. Auto: 256 tokens."],
      ["kv_disk_days", "Keep on disk", (it) => auto(it, { off: "0", cur: 7, vals: [1, 2, 3, 7, 14, 30, 60, 90, 180, 365], fmt: (n) => `${n} day${n > 1 ? "s" : ""}` }),
        "Snapshots also go to disk and are deleted after this long. Auto: a week."],
      ["kv_disk_gib", "Disk cache size", (it) => sizes(it, [4, 8, 16, 32, 64, 128, 256, 512, 1024], 2 ** 30),
        "Past this the oldest snapshots are deleted first.", () => val("kv_disk_days") !== "0"],
      ["kv_dir", "Disk cache folder", (it) => path(it, "Temp folder"), "One file per snapshot, safe to delete at any time. Auto: flashbang-kv in the temp folder.",
        () => val("kv_disk_days") !== "0"],
    ]],
  ];

  function row(it, label, control, help) {
    const r = el("div", "setrow"), lab = el("div", "setl"), name = el("div", "setk", label);
    if (it.cls === "restart" || (it.cls === "drain" && !experts())) {
      const b = el("span", "badge restart", "restart");
      b.title = "applies when the engine restarts";
      name.append(b);
    }
    if (cfg.model && (it.per_model || it.src === "model")) {
      const b = el("span", "badge model", cfg.model);
      b.title = it.src === "model" ? `${cfg.model}'s own value (its section of flashbang.yaml)`
        : `a change is saved for ${cfg.model} only (its section of flashbang.yaml); until then the shared value`;
      name.append(b);
    }
    lab.title = `${it.key} in flashbang.yaml: ${it.help}`;
    lab.append(name, el("div", "seth", help));
    const ctl = el("div", "setc");
    ctl.append(control(it));
    r.append(lab, ctl);
    return r;
  }

  function card(title, icon, rows) {
    const c = el("section", "card setcard"), hd = el("div", "card-h");
    hd.innerHTML = `<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.4" aria-hidden="true">${ICON[icon]}</svg>`;
    hd.append(el("h2", "", title));
    c.append(hd, ...rows);
    return c;
  }

  const label = (k) => SECTIONS().flatMap((s) => s[2]).find((x) => x[0] === k)?.[1] || k.replace(/_/g, " ");
  const shownValue = (v) => (v === "" ? "Auto" : v);

  // the engine stopped (why, and the settings it last ran with), or none loaded; then the restart settings waiting
  let shownEngine = "";
  function renderBanner() {
    const e = st.sys?.engine || {};
    shownEngine = JSON.stringify([e.status, e.error, e.undo, e.label, cfg.restart]);
    banner.replaceChildren();
    restartBtn.classList.toggle("primary", cfg.restart.length > 0 || e.status === "error");
    if (e.status === "error") {
      const box = el("div", "set-stopped");
      box.append(el("div", "", `${e.label || "The engine"} stopped: ${e.error}`));
      const undo = Object.entries(e.undo || {});
      if (undo.length) {
        const changes = undo.map(([k, old]) => `${label(k)} ${shownValue(item(k)?.value ?? "")} (was ${shownValue(old)})`);
        const line = el("div", "set-undo", `Changed since it last ran: ${changes.join(", ")}. `);
        const b = el("button", "", "Undo and restart");
        b.title = "Put back the settings it last ran with, then start it";
        b.onclick = () => restart(true);
        line.append(b);
        box.append(line);
      }
      box.append(el("div", "hint", "Change the settings below and press Restart engine, or load another model on the Model page."));
      banner.append(box);
    } else if (e.status === "unloaded") {
      banner.append(el("div", "hint", "No model loaded: changes are saved for when one loads."));
    }
    if (cfg.restart.length && (e.status === "ready" || e.status === "loading")) {
      const names = cfg.restart.map(label);
      banner.append(el("div", "set-pending", `Saved, waiting for a restart: ${names.join(", ")}`));
    }
  }

  function render() {
    if (!cfg || editing) return;
    pathEl.textContent = cfg.path;
    renderBanner();
    const shown = new Set(), cards = [];
    for (const [title, icon, items] of SECTIONS()) {
      const rows = [];
      for (const [key, label, control, help, when] of items) {
        const it = item(key);
        if (!it) continue;
        shown.add(key);
        if (!when || when()) rows.push(row(it, label, control, help));
      }
      if (rows.length) cards.push(card(title, icon, rows));
    }
    const rest = cfg.items.filter((it) => !shown.has(it.key) && !HIDDEN.has(it.key) && !primaryMemoryKeys.has(it.key));
    if (rest.length) cards.push(card("Other", "more", rest.map((it) => row(it, it.key.replace(/_/g, " "), generic, it.help))));
    host.replaceChildren(...cards, document.getElementById("set-server"), document.getElementById("set-interface"));
  }

  server();
  return { set(j) {
    if (cfg && cfg.restart.length && !j.restart.length && !j.offline) say("The engine is back with the new settings");
    cfg = j;
    render();
  }, render() { render(); if (!editing) server(); },
  engine() {   // F_SYS: the banner follows the engine's state
    const e = st.sys?.engine || {};
    if (cfg && JSON.stringify([e.status, e.error, e.undo, e.label, cfg.restart]) !== shownEngine) renderBanner();
  } };
}
