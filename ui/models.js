// Model page: the packages of each model (Q2, Q3, Q4) with whether they fit this machine, downloads with their
// progress, load / unload / delete, and the folders for packages and the KV disk cache (the front end's /catalog)
import { fmtBytes } from "./state.js";

const ABOUT = {
  qfn: "125B hybrid MoE, 6B active per token. Experts that miss VRAM run on the CPU from RAM, so RAM plus VRAM sets its speed.",
  "27b": "Dense 27B: its weights must fit in VRAM.",
  "9b": "Dense 9B: its weights must fit in VRAM.",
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

export function modelsView(host) {
  let data = null, busy = false, message = "";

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

  function progress(job) {
    const box = el("div", undefined, "mdl-progress"), bar = el("div", undefined, "mdl-bar"), fill = el("i");
    const f = job.total ? Math.min(1, job.done / job.total) : 0;
    fill.style.width = `${(100 * f).toFixed(1)}%`;
    bar.classList.toggle("check", job.state === "verifying");
    bar.append(fill);
    const left = job.rate > 0 ? ` · ${eta((job.total - job.done) / job.rate)} left` : "";
    const text = job.state === "verifying" ? `checking the download · ${(100 * f).toFixed(0)}%`
      : `${gb(job.done)} of ${gb(job.total)} · ${(job.rate / 1e6).toFixed(0)} MB/s${left}`;
    box.append(bar, el("div", text, "mdl-ptext"));
    return box;
  }

  function button(label, fn, primary) {
    const b = el("button", label);
    if (primary) b.className = "on";
    b.onclick = () => act(fn);
    return b;
  }

  function row(p) {
    const r = el("div", undefined, "mdl-row" + (p.recommended ? " rec" : "") + (p.loaded ? " loaded" : ""));
    const name = el("div", undefined, "mdl-q");
    name.append(el("b", p.quant));
    if (p.recommended) name.append(el("span", "recommended", "mdl-tag"));
    const info = el("div", undefined, "mdl-info");
    info.append(el("div", p.size ? gb(p.size) : "—"), el("div", p.source || "", "mdl-src"));
    const dense = p.model !== "qfn";
    const fit = p.fits == null ? el("div") : el("div", p.fits ? (dense ? "fits in VRAM" : "fits in RAM + VRAM")
      : (dense ? "too large for VRAM" : "larger than RAM + VRAM: slower"), "mdl-fit " + (p.fits ? "ok" : "no"));
    const state = el("div", undefined, "mdl-state"), acts = el("div", undefined, "mdl-acts");
    const job = p.job, running = job && (job.state === "downloading" || job.state === "verifying");
    if (p.loaded) {
      state.append(el("span", "loaded", "mdl-badge live"));
      acts.append(button("Unload", () => post("/engine", { model: null })));
    } else if (p.installed) {
      state.append(el("span", "installed", "mdl-badge"));
      acts.append(button("Load", () => post("/engine", { model: p.key }), true),
        button("Delete", () => confirm(`Delete ${p.file}?`) && post("/catalog", { action: "delete", key: p.key })));
    } else if (running) {
      state.append(progress(job));
      acts.append(button("Cancel", () => post("/catalog", { action: "cancel", key: p.key })));
    } else if (!p.published) {
      state.append(el("span", "not published yet", "mdl-muted"));
    } else {
      if (job && job.state !== "done" && job.state !== "cancelled") state.append(el("span", job.state, "mdl-err"));
      const again = p.partial || job?.state === "cancelled";
      acts.append(button(again ? "Resume" : "Download", () => post("/catalog", { action: "download", key: p.key }), p.recommended || again));
      if (again) acts.append(button("Discard", () => post("/catalog", { action: "delete", key: p.key })));
    }
    r.append(name, info, fit, state, acts);
    return r;
  }

  function folder(title, path, free, isDefault, key, note) {
    const box = el("div", undefined, "mdl-folder");
    const head = el("div", undefined, "mdl-fh");
    head.append(el("b", title), el("span", `${fmtBytes(free)} free`, "mdl-muted"));
    const line = el("div", undefined, "mdl-fl");
    line.append(el("code", path), button("Change…", async () => {
      const r = await post("/pick-folder", { start: path });
      return r.path ? post("/paths", { key, dir: r.path }) : null;
    }));
    if (!isDefault) line.append(button("Default", () => post("/paths", { key, dir: "" })));
    box.append(head, line, el("div", note, "hint"));
    return box;
  }

  function draw() {
    if (!data) {
      host.replaceChildren(el("div", "Reading the model catalog…", "card"));
      return;
    }
    const cards = [];
    const top = el("div", undefined, "card"), h = el("div", undefined, "card-h");
    const rec = data.packages.find((p) => p.recommended);
    h.append(el("h2", "Models"), el("span", `this PC: ${gib(data.ram)} RAM · ${gib(data.vram)} VRAM`, "sub"));
    top.append(h, el("div", rec ? `Recommended to start with: ${rec.name}, the largest Qwen3.8 Flash Next package that runs at full speed here.`
      : "No package of Qwen3.8 Flash Next is in the catalog.", "mdl-lead"));
    if (data.update) {   // a newer release: its installer replaces the program and starts it again
      const u = el("div", `Flashbang ${data.update} is available (this is ${data.version}). Updating restarts the app; models and settings stay.`, "mdl-update");
      u.append(button("Update", () => post("/update", {}), true));
      top.append(u);
    }
    if (message) top.append(el("div", message, "mdl-err"));
    cards.push(top);
    const groups = new Map();
    for (const p of data.packages) {
      if (!groups.has(p.model)) groups.set(p.model, []);
      groups.get(p.model).push(p);
    }
    for (const [id, list] of groups) {
      const c = el("div", undefined, "card"), ch = el("div", undefined, "card-h");
      ch.append(el("h2", list[0].model_name), el("span", ABOUT[id] || "", "sub"));
      c.append(ch, ...list.map(row));
      cards.push(c);
    }
    const s = el("div", undefined, "card"), sh = el("div", undefined, "card-h");
    sh.append(el("h2", "Storage"));
    s.append(sh, folder("Model packages", data.models_dir, data.free, data.models_default, "models_dir",
      "Packages already in the old folder stay there when this changes; move them over to keep them."),
    folder("KV disk cache", data.kv_dir, data.kv_free, data.kv_default, "kv_dir",
      "Snapshots of conversations, so a returning prompt skips its prefill; safe to delete. Takes effect when the engine next starts."));
    cards.push(s);
    host.replaceChildren(...cards);
  }

  return { render: refresh };
}
