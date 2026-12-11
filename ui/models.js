// Model page: a row per model with a cell per package (quant: its size, whether it fits this machine, installed,
// loaded or downloading; a loaded variant lights its package too), a package's variants (Unlock, abliterated: a patch
// over it, its size + the patch's) in cells of their own color under it, and the selected package's details and actions
// beside them (download with progress, cancel, resume, load / unload / delete; a click on a cell pulses the one it asks
// for next), from the front end's /catalog. The loaded model's settings above them: settings.js
import { st } from "./state.js";

const ABOUT = {   // a model's tagline and its description
  qfn: ["125B MoE · 6B active", "125B hybrid MoE, 6B active per token. Experts that miss VRAM run on the CPU from RAM, so RAM plus VRAM sets its speed."],
  "27b": ["dense 27B", "Dense 27B: its weights must fit in VRAM."],
  "9b": ["dense 9B", "Dense 9B: its weights must fit in VRAM."],
  dsf: ["552B MoE · Engram", "552B MoE with 197B of Engram n-gram tables. Experts that miss VRAM run on the CPU from a DRAM cache in front of the package, so RAM plus VRAM, then the drive, sets its speed."],
  ink: ["26B looped MoE · 3B active", "26B MoE whose middle 12 layers run three times a token, 3B active per token, natively NVFP4. Every expert must be on the GPUs, so its weights must fit in VRAM."],
  "35b": ["35B MoE · 3B active", "35B hybrid MoE, 3B active per token, with a 20B n-gram table read from the drive and RAM. Experts that miss VRAM run on the CPU from RAM, as Flash Next's do, so RAM plus VRAM sets its speed."],
  glm: ["320B MoE · 18B active", "320B hybrid MoE, 18B active per token. Experts that miss VRAM run on the CPU from RAM, so RAM plus VRAM sets its speed."],
};

const el = (tag, text, cls) => {
  const e = document.createElement(tag);
  if (text !== undefined) e.textContent = text;
  if (cls) e.className = cls;
  return e;
};
const gb = (n) => `${(n / 1e9).toFixed(n < 10e9 ? 1 : 0)} GB`;   // files, as the Hub counts them
const gib = (n) => `${Math.round(n / 2 ** 30)} GiB`;               // memory
const eta = (s) => (s >= 3600 ? `${Math.floor(s / 3600)} h ${Math.round((s % 3600) / 60)} min` : s >= 60 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);
const post = async (url, body) => {
  const r = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  const j = await r.json();
  if (!r.ok) throw Error(j.error?.message || j.error || r.statusText);
  return j;
};
const running = (p) => p.job?.state === "downloading" || p.job?.state === "verifying";
const failed = (p) => p.job && !["downloading", "verifying", "done", "cancelled"].includes(p.job.state);
const again = (p) => p.partial || p.job?.state === "cancelled";   // a download to resume
const shown = (p) => p.published || p.installed || again(p) || !!p.job;
const LABEL = { abliterated: "Unlock" };   // a variant's word in its cell
const VARIANT = {   // what a variant is, after its catalog entry's about
  abliterated: "Abliterated: the direction in its activations that makes it refuse is projected out of the weights that write it, so it answers what the stock model declines, while its other behavior stays close to the stock model's (small KL divergence). It has no built-in guardrails.",
};
const PULSE = 2700;   // ms the next action pulses after a click on a cell (three beats)
const fitText = (p) => (p.fits ? (p.moe ? "fits in RAM + VRAM" : "fits in VRAM") : p.moe ? "larger than RAM + VRAM: slower" : "too large for VRAM");

export function modelsView(host) {
  let data = null, busy = false, message = "", sel = null, picked = false, drawn = "", held = false;
  let pulse = null;   // [the package last clicked, when]

  // a redraw replaces the buttons: not between a press and its release, which would lose the click
  host.addEventListener("pointerdown", () => (held = true));
  window.addEventListener("pointerup", () => { if (held) { held = false; setTimeout(draw); } });

  async function act(fn) {
    message = "";
    try { const j = await fn(); if (j?.packages) data = j; } catch (e) { message = e.message; }
    draw();
    refresh();
  }

  async function refresh() {
    if (busy) return;
    busy = true;
    try { const r = await fetch("/catalog"); if (r.ok) data = await r.json(); } catch { /* the front end is restarting */ }
    busy = false;
    draw();
  }

  function bar(job, mini) {
    const b = el("div", undefined, "mdl-bar" + (mini ? " mini" : "")), fill = el("i");
    fill.style.width = `${(100 * (job.total ? Math.min(1, job.done / job.total) : 0)).toFixed(1)}%`;
    b.classList.toggle("check", job.state === "verifying");
    b.append(fill);
    return b;
  }

  function progress(job) {
    const box = el("div", undefined, "mdl-progress"), f = job.total ? Math.min(1, job.done / job.total) : 0;
    const left = job.rate > 0 ? ` · ${eta((job.total - job.done) / job.rate)} left` : "";
    const text = job.state === "verifying" ? `checking the download · ${(100 * f).toFixed(0)}%`
      : `${gb(job.done)} of ${gb(job.total)} · ${(job.rate / 1e6).toFixed(0)} MB/s${left}`;
    box.append(bar(job), el("div", text, "mdl-ptext"));
    return box;
  }

  function button(label, fn, primary, id = label) {
    const b = el("button", label);
    b.id = `mdl-act-${id}`;   // a redraw gives the focus back by it
    if (primary) b.className = "on";
    b.onclick = () => act(fn);
    return b;
  }

  // the cell's second line: loaded, a download's progress, installed, or what is left to do
  function state(p, lit) {
    const s = el("div", undefined, "mdl-cs"), engine = st.sys?.engine;
    if (lit && engine?.status === "error") {
      s.classList.add("err");
      s.textContent = "stopped";
    } else if (lit) {
      s.classList.add("live");
      s.textContent = engine?.status === "loading" ? "loading…" : "loaded";
    } else if (running(p) || waits(p)) {   // a variant without a download of its own: its package's
      const job = running(p) ? p.job : waits(p).job, f = job.total ? job.done / job.total : 0;
      s.append(bar(job, true), el("span", job.state === "verifying" ? "check" : `${Math.floor(100 * f)}%`));
    } else if (p.installed) {
      s.classList.add("on");
      s.textContent = "installed";
    } else if (failed(p)) {
      s.classList.add("err");
      s.textContent = "stopped";
    } else if (again(p)) {
      s.classList.add("part");
      s.textContent = "partial";
    } else s.textContent = p.published ? "available" : "not published";
    return s;
  }

  // a variant's package while it downloads for it
  function waits(p) {
    const b = p.variant && !p.base_installed && data.packages.find((x) => x.key === p.base);
    return b && running(b) ? b : null;
  }

  function cell(p) {
    const on = p.key === sel, lit = p.loaded || data.packages.some((x) => x.loaded && x.base === p.key);   // a loaded variant's package too
    const c = el("button", undefined, "mdl-cell" + (p.variant ? " var" : "") + (p.installed ? " have" : "") + (lit ? " live" : "") + (on ? " sel" : ""));
    c.id = `mdl-${p.key}`;
    c.setAttribute("aria-pressed", String(on));
    c.title = `${p.name}${p.fits == null ? "" : ": " + fitText(p)}${p.recommended ? " · recommended" : ""}`;
    const top = el("div", undefined, "mdl-ct");
    top.append(el("b", p.variant ? LABEL[p.variant] || p.variant : p.quant));
    if (p.recommended) top.append(el("span", "★", "mdl-star"));
    top.append(el("span", p.size ? (p.variant ? "+" : "") + gb(p.size) : "—", "mdl-sz" + (p.fits == null ? "" : p.fits ? " ok" : " no")));   // its color: the fit
    c.append(top, state(p, lit));
    c.onclick = () => { sel = p.key; picked = true; pulse = [p.key, performance.now()]; draw(); };
    return c;
  }

  function models(list, quants) {
    const card = el("div", undefined, "card"), h = el("div", undefined, "card-h");
    const rec = data.packages.find((p) => p.recommended);
    h.append(el("h2", "Models"), el("span", `this PC: ${gib(data.ram)} RAM · ${gib(data.vram)} VRAM`, "sub"));
    card.append(h, el("div", rec ? `Recommended to start with: ${rec.name}, the largest Qwen3.8 Flash Next package that runs at full speed here.`
      : "No package of Qwen3.8 Flash Next is in the catalog.", "mdl-lead"));
    if (data.update) {   // a newer release: its installer replaces the program and starts it again
      const u = el("div", `Flashbang ${data.update} is available (this is ${data.version}). Updating restarts the app; models and settings stay.`, "mdl-update");
      u.append(button("Update", () => post("/update", {}), true));
      card.append(u);
    }
    if (message) card.append(el("div", message, "mdl-err"));
    const rows = el("div", undefined, "mdl-models");
    rows.style.setProperty("--quants", quants.length);
    for (const [id, packages] of list) {
      const row = el("div", undefined, "mdl-model"), name = el("div", undefined, "mdl-name"), cells = el("div", undefined, "mdl-cells");
      name.append(el("b", packages[0].model_name), el("span", ABOUT[id]?.[0] || ""));
      name.title = ABOUT[id]?.[1] || "";
      for (const q of quants) {   // the package, then its variants under it
        const col = el("div", undefined, "mdl-col");
        for (const p of packages.filter((x) => x.quant === q && shown(x)).sort((a, b) => !!a.variant - !!b.variant)) col.append(cell(p));
        cells.append(col);
      }
      row.append(name, cells);
      rows.append(row);
    }
    const legend = el("div", undefined, "mdl-legend");
    for (const [mark, text] of [[el("span", "GB", "mdl-sz ok"), "runs at full speed here"], [el("span", "GB", "mdl-sz no"), "slower here, or too large"],
      [el("span", "★", "mdl-star"), "recommended"], [el("span", undefined, "mdl-swatch have"), "installed"], [el("span", undefined, "mdl-swatch"), "on the Hub"],
      ...(data.packages.some((p) => p.variant && shown(p)) ? [[el("span", undefined, "mdl-swatch var"), "Unlock: the abliterated variant, + a patch over the package"]] : [])]) {
      const s = el("span");
      s.append(mark, text);
      legend.append(s);
    }
    card.append(rows, legend);
    return card;
  }

  // the selected package: what it is, whether it fits, its state, and what can be done with it
  function detail(p) {
    const card = el("div", undefined, "card mdl-detail"), h = el("div", undefined, "card-h");
    h.append(el("h2", p.name));
    const stopped = p.loaded && st.sys?.engine?.status === "error";   // selected, but its engine stopped
    if (stopped) h.append(el("span", "stopped", "mdl-badge"));
    else if (p.loaded) h.append(el("span", st.sys?.engine?.status === "loading" ? "loading" : "loaded", "mdl-badge live"));
    else if (p.installed) h.append(el("span", "installed", "mdl-badge"));
    if (p.recommended) h.append(el("span", "recommended", "mdl-tag"));
    const base = p.base && data.packages.find((x) => x.key === p.base);   // a variant's package
    card.append(h, el("div", ABOUT[p.model]?.[1] || "", "mdl-about"));
    if (p.variant) card.append(el("div", `${VARIANT[p.variant] || ""} It is ${p.about}. Its tensors replace the ${p.quant} package's as the model loads.`, "mdl-about mdl-var"));
    const facts = el("div", undefined, "mdl-facts");
    const fact = (k, v, cls) => facts.append(el("span", k, "k"), el("span", v, "v" + (cls ? " " + cls : "")));
    fact("size", p.size ? gb(p.size) + (base ? `, over ${base.name}${base.installed ? "" : base.size ? ` (${gb(base.size)}, not installed)` : ""}` : "") : "—");
    if (p.fits != null) fact("this PC", fitText(p), "mdl-fit " + (p.fits ? "ok" : "no"));
    if (p.core) fact("weights", `${gb(p.core)} to hold in ${p.moe ? "RAM + VRAM" : "VRAM"}`);
    if (p.source) fact("source", p.source);
    if (p.file) fact("file", p.file);
    card.append(facts);

    const acts = el("div", undefined, "mdl-acts"), notes = [];
    const loaded = data.packages.find((x) => x.loaded);
    if (stopped) {
      acts.append(button("Load again", () => post("/engine", { model: p.key }), true), button("Unload", () => post("/engine", { model: null })));
    } else if (p.loaded) {
      acts.append(button("Unload", () => post("/engine", { model: null })), button("Reload", () => post("/restart", {})));
    } else if (p.installed) {
      acts.append(button("Load", () => post("/engine", { model: p.key }), true),
        button("Delete", () => confirm(`Delete ${p.file}?`) && post("/catalog", { action: "delete", key: p.key })));
      if (loaded) notes.push(el("div", `Loading it unloads ${loaded.name}.`, "hint"));
    } else if (running(p)) {
      card.append(progress(p.job));
      acts.append(button("Cancel", () => post("/catalog", { action: "cancel", key: p.key })));
    } else if (!p.published) {
      notes.push(el("div", "Not published yet.", "hint"));
    } else {
      if (failed(p)) notes.push(el("div", `The download stopped: ${p.job.state}`, "mdl-err"));
      acts.append(button(again(p) ? "Resume" : "Download", () => post("/catalog", { action: "download", key: p.key }), p.recommended || again(p)));
      const need = (p.size || 0) + (base && !base.installed ? base.size || 0 : 0);   // a variant's package comes with it
      if (base && !base.installed) notes.push(el("div", `Downloading it downloads ${base.name} too.`, "hint"));
      if (again(p)) acts.append(button("Discard", () => post("/catalog", { action: "delete", key: p.key })));
      else if (need && data.free < need) notes.push(el("div", `It needs ${gb(need)} free; the models folder has ${gb(data.free)}.`, "warn"));
    }
    card.append(...notes);
    const go = acts.firstChild, since = pulse?.[0] === p.key ? performance.now() - pulse[1] : PULSE;   // what the click asks for next
    if (go && !p.loaded && !running(p) && since < PULSE) {
      go.classList.add("pulse");
      go.style.animationDelay = `${-since}ms`;   // a redraw carries on where it was
    }
    if (acts.childElementCount) card.append(acts);
    return card;
  }

  function draw() {
    if (!data) {
      host.replaceChildren(el("div", "Reading the model catalog…", "card"));
      return;
    }
    const visible = data.packages.filter(shown);
    // until one is picked: the loaded package, a download, the recommended one, an installed one
    if (!picked || !visible.some((p) => p.key === sel))
      sel = (visible.find((p) => p.loaded) || visible.find(running) || visible.find((p) => p.recommended) || visible.find((p) => p.installed) || visible[0])?.key;
    const key = JSON.stringify([data, sel, pulse, message, st.sys?.engine?.status, st.sys?.engine?.error]);
    if (held || key === drawn) return;
    drawn = key;
    const groups = new Map(), quants = [...new Set(data.packages.map((p) => p.quant))].filter((q) => visible.some((p) => p.quant === q));
    for (const p of data.packages) {
      if (!groups.has(p.model)) groups.set(p.model, []);
      groups.get(p.model).push(p);
    }
    const list = [...groups].filter(([, packages]) => packages.some(shown));
    const focus = host.contains(document.activeElement) ? document.activeElement.id : "";
    const layout = el("div", undefined, "mdl-layout"), p = visible.find((x) => x.key === sel);
    layout.append(models(list, quants));
    if (p) layout.append(detail(p));
    host.replaceChildren(layout);
    if (focus) document.getElementById(focus)?.focus({ preventScroll: true });
  }

  return { render: refresh };
}
