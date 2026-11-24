export const MiB = 2 ** 20, GiB = 2 ** 30;
export const primaryMemoryKeys = new Set(["vram_limit_mib", "reserve_mib", "ngram_dram_mib", "expert_preload_all", "expert_dram_mib", "context"]);
export const list = (v) => String(v || "").split(",").filter((s) => s.trim()).map(Number);
export const perGPU = (v, d, fallback = 0) => { const a = list(v); return a[Math.min(d, a.length - 1)] ?? fallback; };
export const gpuOf = (h, d) => h.memory?.devices?.[d]?.gpu ?? d;   // engine device d's GPU number (head_gpu reorders devices)
export const round64 = (n) => Math.ceil(n / 64) * 64;
export const pci = (v = "") => v.toLowerCase().split(":").map((p, i) => i ? p : parseInt(p, 16).toString(16)).join(":");

export function graphMargin(v, h, d) {
  const split = list(v.split), bounds = split.length === h.gpus - 1 && split.every((x) => x > 0) ? [0, ...split, h.bounds.at(-1)] : h.bounds;
  const layers = bounds[d + 1] - bounds[d];
  return round64((+v.waves || h.rows.filter((r) => r.group === "steps").length || 2) * (32 + .36 * (+v.graphs || 0) * layers));
}

const CONTEXT = 768;   // MiB: the engine's CUDA context and libraries, outside its arena (about 680 MiB measured)
export const graphUse = (margin) => round64(margin / 2);   // graphs grew 15-60% of their reserve (QFN, 2 GPUs)

export function gpuLimits(v, h, sys, spaces) {
  return (h.memory?.devices || []).map((dev, d) => {
    const physical = sys?.gpus?.find((g) => pci(g.pci) === pci(dev.pci));
    const tracked = spaces.filter((s) => s.device === d).reduce((n, s) => n + s.cap, 0);
    const other = physical ? Math.max(0, physical.mem_used - tracked) / MiB : 0;
    const display = physical?.display_active ?? (d === 0);
    // a budget is the engine's own VRAM: its CUDA context, graphs and arena; Windows and other apps use the rest
    const base = CONTEXT, apps = Math.max(0, other - CONTEXT - graphUse(graphMargin(v, h, d)));
    const fixedSpaces = spaces.filter((s) => s.device === d && !/graph/i.test(s.name) && !/experts/i.test(s.name));
    const pages = Math.max(+v.kv_pages || h.kv_pages, Math.ceil(+v.context / 128));
    const growth = Math.max(1, pages / h.kv_pages), slots = Math.max(1, (+v.slots || h.slots) / h.slots);
    const waves = Math.max(1, (+v.waves || stWaves(h)) / stWaves(h));
    const fixed = fixedSpaces.reduce((n, s) => n + s.cap + (s.parts || []).reduce((extra, p) => {
      const scale = /KV cache|KV keys|KV values|indexer cache/.test(p.label) ? growth :
        /QSA scores/.test(p.label) ? Math.max(1, +v.context / h.ctx) * waves :
        /recurrent|Convolution tails/i.test(p.label) ? slots : /work|workspace/i.test(s.name) ? waves : 1;
      return extra + p.bytes * (scale - 1);
    }, 0), 0) / MiB;
    const min = Math.max(2, Math.ceil((fixed + base + graphUse(graphMargin(v, h, d)) + 256) / 1024));
    const max = Math.floor(((physical?.mem_total || dev.total) / MiB - (physical ? apps + 512 : display ? 2048 : 0)) / 1024);
    return { name: dev.name.replace("NVIDIA GeForce ", ""), base, min, max, fixed, display, apps };
  });
}

const stWaves = (h) => h.rows.filter((r) => r.group === "steps").length || 1;

export function cacheBytes(v, h) {
  return (h.memory?.expert_bytes ? (+v.expert_preload_all ? h.memory.expert_bytes : Math.max(0, +v.expert_dram_mib || 0) * MiB) : 0) +
    Math.min(h.memory?.ngram_bytes || 0, Math.max(0, +v.ngram_dram_mib || 0) * MiB) + Math.max(0, +v.kv_dram_mib || 0) * MiB;
}

export function hostLimit(cfg, h, sys) {
  if (!sys?.ram_total) return 0;
  const available = sys.ram_total - sys.ram_used;
  const reclaim = Math.min(Math.max(0, (sys.proc_rss || 0) - 4 * GiB), cacheBytes(cfg, h));   // the resident part of today's caches
  return Math.max(0, Math.min(sys.ram_total - 8 * GiB, available + reclaim - 8 * GiB));
}

export function arenaSettings(v, h, budgets, limits) {
  const margins = budgets.map((_, d) => graphMargin(v, h, d));
  const byGPU = (f) => { const a = []; budgets.forEach((b, d) => (a[gpuOf(h, d)] = f(b, d))); return Array.from(a, (x) => x ?? 0).join(","); };
  return { vram_limit_mib: byGPU((b, d) => Math.floor(b * 1024 - limits[d].base - graphUse(margins[d]))),
    reserve_mib: byGPU((_, d) => margins[d] + (limits[d].display ? 256 : 0)) };
}

export function optimizeMemory(v, h, budgets) {
  const n = budgets.length, total = budgets.reduce((a, b) => a + b, 0), out = {};
  if (h.memory.kind === "dsf") throw Error("Optimize does not support DeepSeek yet: its defaults size the caches to the machine.");
  if (h.memory.kind === "qfn") {
    if (n > 2 || h.memory.expert_bytes > 55 * GiB) throw Error("Optimize currently supports QFN Q3 on one or two GPUs.");
    let slots, waves, context, split = 0;
    if (n === 1) {
      const b = budgets[0] - (+v.mtp ? 2 : 0);
      slots = b < 12 ? 8 : b < 20 ? 16 : 32;
      waves = 2;
      context = b < 11 ? 8192 : b < 16 ? 16384 : 32768;
    } else {
      slots = total < 24 ? 16 : total < 40 ? 32 : 64;
      waves = total < 40 ? 2 : 4;
      context = total < 24 ? 8192 : total < 32 ? 16384 : 32768;
      const vision = +v.vision ? (budgets[0] * 1.5 <= budgets[1] ? 1 : 0) : -1;
      const room = budgets.map((b, d) => Math.max(1, b - (d ? 1.5 : 2.5) - (d === vision ? 1 : 0) - (d === n - 1 && +v.mtp ? 2 : 0)));
      split = Math.max(4, Math.min(44, Math.round(48 * room[0] / (room[0] + room[1]) / 4) * 4));
      out.vision_gpu = String(vision);
    }
    Object.assign(out, { slots, waves, context, split, expert_policy: n === 1 && budgets[0] <= 8 ? "cpu" : "upload",
      expert_upload_rows: n === 1 && budgets[0] <= 10 ? 4 : 2, expert_prefill_rows: 4, expert_host_copies: 1,
      expert_mib: "0", direct_io: "1", graphs: Math.min(16, slots / waves) });
  } else {
    Object.assign(out, { slots: 0, waves: 1, graphs: 16, context: 8192, split: h.bounds.slice(1, -1).join(",") || "0" });
  }
  out.context = Math.max(32768, +v.context);
  Object.assign(out, { kv_pages: out.context * 2 / 128, state_format: "bf16", kv_format: "f16", yarn_factor: "1" });
  return Object.fromEntries(Object.entries(out).map(([k, val]) => [k, String(val)]));
}
