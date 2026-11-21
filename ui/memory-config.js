import { st, fmtBytes } from "./state.js";
import { MiB, GiB, list, perGPU, gpuOf, graphMargin, graphUse, gpuLimits, cacheBytes, hostLimit, arenaSettings, optimizeMemory } from "./memory-plan.js";

const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const cacheSizes = [16, 64, 256, 1024, 4096, 8192, 16384, 32768];
const expertSizes = [0, 1024, 4096, 8192, 16384, 24576, 32768, 40960, 49152, 65536, 98304];

export function memoryConfig(host) {
  let cfg = null, draft = {}, budgets = null, budgetDirty = false, pending = null, message = "";
  let available = false;
  const current = () => Object.fromEntries((cfg?.items || []).map((s) => [s.key, s.value]));
  const values = () => ({ ...current(), ...draft });
  const change = (key, value) => { draft[key] = String(value); message = ""; render(); };
  function row(label, control, hint) {
    const box = el("div", undefined, "mem-control"), lab = el("label", label);
    if (control.tagName === "INPUT" || control.tagName === "SELECT") {
      control.id = "memory-" + label.toLowerCase().replace(/[^a-z0-9]+/g, "-");
      lab.htmlFor = control.id;
    }
    box.append(lab, control);
    if (hint) box.append(el("div", hint, "seth"));
    return box;
  }
  function select(value, options, action) {
    const s = el("select");
    for (const [v, label, disabled] of options) {
      const o = el("option", label); o.value = v; o.disabled = !!disabled; s.append(o);
    }
    s.value = value;
    s.onchange = () => action(s.value);
    return s;
  }
  function slider(label, value, min, max, step, format, action) {
    const box = el("div", undefined, "budget-slider"), range = el("input"), output = el("output", format(value));
    range.type = "range"; range.min = min; range.max = Math.max(min, max); range.step = step; range.value = value;
    range.disabled = max < min;
    range.setAttribute("aria-label", label);
    const update = () => { output.textContent = format(+range.value); range.setAttribute("aria-valuetext", output.textContent); };
    range.oninput = update;
    range.onchange = () => action(+range.value);
    update(); box.append(range, output);
    return box;
  }
  function coarse(label, value, sizes, max, action) {
    const options = [...new Set([...sizes.filter((n) => n <= max), value])].sort((a, b) => a - b);
    return slider(label, options.indexOf(value), 0, options.length - 1, 1, (i) => fmtBytes(options[i] * MiB), (i) => action(options[i]));
  }
  function render() {
    const focus = host.contains(document.activeElement) ? document.activeElement : null;
    const focusId = focus?.id, focusLabel = focus?.getAttribute("aria-label");
    available = !!(cfg && st.hello?.memory && st.sys?.ram_total && st.sys.backend !== false);
    if (!available) {
      host.replaceChildren(el("h2", "Memory configuration"), el("p", "Load a model to configure its memory budgets.", "sub"));
      return;
    }
    const h = st.hello, v = values(), limits = gpuLimits(v, h, st.sys, st.mem || []);
    if (!budgets) budgets = limits.map((lim, d) => Math.min(lim.max, Math.max(lim.min,
      Math.round((perGPU(v.vram_limit_mib, gpuOf(h, d), lim.max * 1024 - lim.base - graphUse(graphMargin(v, h, d))) + lim.base + graphUse(graphMargin(v, h, d))) / 1024))));
    budgets = budgets.map((b, d) => Math.max(limits[d].min, Math.min(limits[d].max, b)));
    const changed = budgetDirty || Object.keys(draft).length > 0;
    const errors = [];
    if (cfg.restart.includes("gpus")) errors.push("Restart after changing the GPU count before configuring memory.");
    budgets.forEach((b, d) => { if (b < limits[d].min || b > limits[d].max) errors.push(`GPU ${d} needs a budget between ${limits[d].min} and ${limits[d].max} GiB.`); });
    const hostMax = hostLimit(current(), h, st.sys), used = cacheBytes(v, h);
    if (used > hostMax) errors.push("These DRAM caches exceed available RAM with 8 GiB left for runtime and the system.");
    if (+v.slots > 64 || +v.mtp_streams > 64 || +v.context < 128 || +v.context > 1048576) errors.push("Slots must be 0–64 and context 128–1,048,576 tokens.");
    if (+v.kv_pages && +v.kv_pages * 128 < +v.context) errors.push("KV capacity must hold at least one full context.");
    const split = list(v.split);
    if (split.some((n) => n !== 0) && (split.length !== h.gpus - 1 || split.some((n, i) => n <= (split[i - 1] || 0) || n >= h.bounds.at(-1))))
      errors.push("Layer split must list increasing layer boundaries, one between each GPU (or 0 for auto).");
    const next = budgetDirty ? { ...draft, ...arenaSettings(v, h, budgets, limits) } : { ...draft };
    if (budgetDirty && limits.some((_, d) => perGPU(next.vram_limit_mib, gpuOf(h, d)) < 1024)) errors.push("Not enough VRAM remains after headroom; reduce graph rows or waves.");
    if (budgetDirty && limits.some((lim, d) => perGPU(next.vram_limit_mib, gpuOf(h, d)) < lim.fixed + 256))
      errors.push("The budget must cover fixed buffers and the selected context.");
    const header = el("div", undefined, "card-h"); header.append(el("h2", "Memory configuration"));
    const body = [header, el("p", "Set budgets, optimize the layout, then apply together.", "sub")];
    limits.forEach((lim, d) => body.push(row(`GPU ${d} · ${lim.name}`,
      slider(`GPU ${d} VRAM budget`, budgets[d], lim.min, lim.max, 1, (n) => `${n} GiB`, (n) => {
        budgets[d] = n; budgetDirty = true; message = ""; render();
      }), `the engine's own VRAM: ${fmtBytes(lim.base * MiB)} for the CUDA context, ${fmtBytes(graphUse(graphMargin(v, h, d)) * MiB)} for graphs, the rest its arena (mostly expert cache); Windows and other apps use about ${fmtBytes(lim.apps * MiB)} more`)));
    body.push(row("Context tokens", slider("Context tokens", +v.context, 32768, 262144, 32768, (n) => `${n / 1024}k`, (n) => {
      draft.context = String(n);
      if (+v.kv_pages && +v.kv_pages * 128 < n) draft.kv_pages = String(n / 128);
      budgetDirty = true; message = ""; render();
    })));
    body.push(el("div", `DRAM caches: ${fmtBytes(used)} / ${fmtBytes(hostMax)} available`, "memory-total"));
    if (h.memory.ngram_bytes) {
      const full = Math.ceil(h.memory.ngram_bytes / MiB), cap = +v.ngram_dram_mib;
      const mode = cap === 0 ? "disk" : cap >= full && v.preload !== "off" ? "full" : "cache";
      body.push(row("N-grams", select(mode, [["disk", "Stream from disk"], ["cache", "DRAM LRU cache"],
        ["full", `Preload all · ${fmtBytes(h.memory.ngram_bytes)}`, used - Math.min(cap * MiB, h.memory.ngram_bytes) + h.memory.ngram_bytes > hostMax]], (m) => {
        draft.ngram_dram_mib = String(m === "disk" ? 0 : m === "full" ? full : Math.min(64, full - 1));
        if (m === "full") draft.preload = "wait";
        message = ""; render();
      })));
      if (mode === "cache") body.push(row("N-gram cache", coarse("N-gram cache size", cap, cacheSizes,
        Math.min(full - 1, (hostMax - used) / MiB + cap), (n) => change("ngram_dram_mib", n)), "64 MiB is a useful starting point; give spare RAM to experts."));
    }
    if (h.memory.expert_bytes) {
      const full = +v.expert_preload_all, size = h.memory.expert_bytes;
      body.push(row("Experts in DRAM", select(full ? "full" : "cache", [["cache", "Bounded cache / disk"],
        ["full", `Preload all · ${fmtBytes(size)}`, used - (full ? size : +v.expert_dram_mib * MiB) + size > hostMax]], (mode) => {
        draft.expert_preload_all = mode === "full" ? "1" : "0";
        if (mode === "cache") draft.expert_dram_mib = String(Math.min(32768, Math.max(0, Math.floor((hostMax - used + size) / GiB)) * 1024));
        message = ""; render();
      })));
      if (!full) body.push(row("Expert cache", coarse("Expert DRAM cache size", +v.expert_dram_mib, expertSizes,
        Math.max(0, (hostMax - used) / MiB + +v.expert_dram_mib), (n) => change("expert_dram_mib", n)), "Zero reads uncached experts from disk."));
    }
    const actions = el("div", undefined, "memory-actions"), optimize = el("button", "Optimize"), apply = el("button", "Apply changes"), reset = el("button", "Reset edits");
    optimize.onclick = () => {
      try {
        Object.assign(draft, optimizeMemory(values(), h, budgets)); budgetDirty = true;
        message = "Suggested settings are ready to review below.";
      } catch (e) { message = e.message; }
      render();
    };
    apply.disabled = !changed || errors.length > 0 || !!pending;
    apply.onclick = async () => {
      if (cacheBytes(values(), h) > hostLimit(current(), h, st.sys)) { message = "Available RAM changed; reduce the cache sizes."; render(); return; }
      const fresh = gpuLimits(values(), h, st.sys, st.mem || []);
      if (budgetDirty && fresh.some((lim, d) => budgets[d] < lim.min || budgets[d] > lim.max)) { message = "Available VRAM changed; review the budget limits."; render(); return; }
      if (budgetDirty) Object.assign(next, arenaSettings(values(), h, budgets, fresh));
      pending = next; message = "Applying memory settings…"; render();
      try {
        const r = await fetch("/settings", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(next) });
        const result = await r.json();
        if (!r.ok || result.error) throw Error(result.error?.message || result.error || "Could not apply settings");
      } catch (e) { pending = null; message = e.message; render(); }
    };
    reset.disabled = !changed || !!pending;
    reset.onclick = () => { draft = {}; budgets = null; budgetDirty = false; message = ""; render(); };
    optimize.disabled = !!pending || limits.some((l) => l.min > l.max);
    actions.append(optimize, apply, reset); body.push(actions);
    if (errors.length) body.push(el("p", errors.join(" "), "warn"));
    if (message) { const msg = el("p", message, "sub"); msg.setAttribute("role", "status"); body.push(msg); }
    const summary = el("div", undefined, "memory-summary");
    for (const [name, value] of [["Slots", +v.slots || "Auto"], ["Context", Number(v.context).toLocaleString()],
      ["KV capacity", +v.kv_pages ? `${(+v.kv_pages * 128).toLocaleString()} tokens` : "Auto"], ["Waves", +v.waves || "Auto"],
      ["Layer split", v.split === "0" ? "Auto" : v.split], ["MTP", +v.mtp ? (+v.mtp_streams ? `On · up to ${v.mtp_streams} streams` : "On") : "Off"]]) {
      const r = el("div"); r.append(el("span", name), el("strong", String(value))); summary.append(r);
    }
    body.push(summary);
    if (cfg.model) body.push(el("p", `VRAM budgets, slots, KV capacity, waves and the layer split are saved for ${cfg.model} only (its section of flashbang.yaml); the rest for every model.`, "sub"));
    if (cfg.restart.length) {
      const restart = el("button", "Restart engine");
      restart.disabled = changed || !!pending;
      restart.onclick = async () => {
        restart.disabled = true; message = "Restarting with the saved settings…";
        try { const r = await fetch("/restart", { method: "POST" }); if (!r.ok) throw Error("Could not restart the engine"); }
        catch (e) { message = e.message; restart.disabled = false; }
        render();
      };
      body.push(el("p", "Saved changes need an engine restart.", "warn"), restart);
    }
    host.replaceChildren(...body);
    if (pending) host.querySelectorAll("input, select").forEach((control) => { control.disabled = true; });
    const restore = focusId ? document.getElementById(focusId) : focusLabel ? host.querySelector(`[aria-label="${CSS.escape(focusLabel)}"]`) : null;
    restore?.focus({ preventScroll: true });
  }
  return {
    set(data) {
      cfg = data;
      if (pending && Object.entries(pending).every(([k, v]) => current()[k] === v)) {
        pending = null; draft = {}; budgets = null; budgetDirty = false; message = "Memory settings saved.";
      }
      render();
    },
    reset() { cfg = null; draft = {}; budgets = null; budgetDirty = false; pending = null; render(); },
    render() {
      if (!available || st.sys?.backend === false) render();
      else {
        const limits = gpuLimits(values(), st.hello, st.sys, st.mem || []);
        const sliders = host.querySelectorAll('input[aria-label$="VRAM budget"]');
        if (limits.some((lim, d) => +sliders[d]?.min !== lim.min || +sliders[d]?.max !== Math.max(lim.min, lim.max))) { render(); return; }
        const total = host.querySelector(".memory-total");
        if (total) total.textContent = `DRAM caches: ${fmtBytes(cacheBytes(values(), st.hello))} / ${fmtBytes(hostLimit(current(), st.hello, st.sys))} available`;
      }
    },
  };
}
