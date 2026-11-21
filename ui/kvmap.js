// KV page table (dashboard, right column): the pool of KV pages in VRAM (each page KP tokens, the same page on every GPU
// for its attention layers), one cell per page, 32 to a row (4096 tokens). A page takes the color of its sequence's own
// wave (the one it decodes in; its prompt's chunks run on idle waves and leave it): full brightness and outlined in white while a step of that sequence runs, half brightness while
// held otherwise, and once let go a quarter, darkening slowly to free (dark grey) like a phosphor. A free page that keeps
// its tokens (the engine gives it to a stream that starts with them without a copy, and to others last) stays dim with
// an outline in its color until it is taken again. Copies mark the pages they move with moving stripes: light ones
// moving right for a load (a restore, or a parked stream coming back), dark ones moving left for a store (a snapshot
// save or a park). A big pool shows its first 1024 pages, doubling the view while higher pages are held, kept or
// copied, and halving it again once they have been free for a while (the engine hands out empty pages from 0 again
// whenever every page is free).
import { st, css, fmtBytes, showTip, waveName, waveColor } from "./state.js";

const COLS = 32;          // pages a row
const GAP = 2;            // between cells
const MAX_H = 480;        // rows get flatter past this height
const FADE = 60000;       // ms from the last use to free
const GLOW = 150;         // ms of afterglow when a step ends
const DMA_HOLD = 200;     // ms a copy's stripes stay after it is done
const VIEW = 1024;        // pages shown at first
const SHRINK = 5000;      // ms the pages past half the view stay unused before it halves

const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const mix = (a, b, f) => a.map((v, i) => v + (b[i] - v) * f);
const rgbStr = (c) => `rgb(${c.map(Math.round).join(",")})`;
const clamp = (v) => Math.max(0, Math.min(1, v));

export function kvmap(cv, tip) {
  const ctx = cv.getContext("2d");
  let height = 100;
  let pitch = 12;         // cell pitch across
  let rowP = 12;          // and down
  let cellH = 10;
  let pages = [];         // per page: { id (its sequence, 0 none), w (wave, -1 free), t (last use, ms), held, kept (free, its tokens kept), k (its index in the sequence) }
  let owned = new Map();  // sequence id -> its pages, in order
  let dma = new Map();    // page -> the copy shown, { dir, t1 (0: in flight) }
  let shown = VIEW;       // pages in view (the first ones)
  let tFit = 0;           // since when the pages in use fit half the view

  const npages = () => (st.hello && st.hello.kv_pages) || 32;
  const kp = () => (st.hello && st.hello.kv_page_tokens) || 128;
  const view = () => Math.min(shown, npages());

  function reset() {
    pages = Array.from({ length: npages() }, () => ({ id: 0, w: -1, t: 0, held: false, kept: false, k: 0 }));
    owned = new Map();
    dma = new Map();
    shown = VIEW;
    tFit = 0;
  }

  // the view: doubled at once to show every page held or copied, halved after they fit half of it for SHRINK ms
  function zoom(now) {
    let top = 0;
    for (const ps of owned.values()) for (const p of ps) top = Math.max(top, p + 1);
    for (const p of dma.keys()) top = Math.max(top, p + 1);
    for (let p = Math.min(pages.length, npages()) - 1; p >= top; p--) if (pages[p].kept) top = p + 1;
    const old = shown;
    while (top > shown && shown < npages()) shown *= 2;
    if (shown > VIEW && top <= shown / 2) {
      if (!tFit) tFit = now;
      else if (now - tFit > SHRINK) {
        shown /= 2;
        tFit = 0;
      }
    } else tFit = 0;
    if (Math.min(old, npages()) !== view()) resize();
  }

  function resize() {
    const rows = Math.max(1, Math.ceil(view() / COLS)), W = cv.parentElement.clientWidth;
    pitch = Math.max(4, Math.floor((W - 4) / COLS));
    rowP = Math.max(5, Math.min(Math.max(pitch, 10), Math.floor(MAX_H / rows)));   // square cells, unless too narrow or too many
    cellH = rowP - GAP;
    height = rows * rowP + 2;
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(W * dpr)) cv.width = Math.round(W * dpr);
    if (cv.height !== Math.round(height * dpr)) cv.height = Math.round(height * dpr);
    cv.style.height = height + "px";
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  // a sequence's pages now (empty: it let them go); new ones are claimed, dropped ones start to fade
  function setPages(j) {
    const now = performance.now();
    for (const p of owned.get(j.id) || [])
      if (pages[p] && pages[p].id === j.id && !j.pages.includes(p)) pages[p].held = false;
    j.pages.forEach((p, k) => {
      const x = pages[p];
      if (!x) return;
      if (x.id !== j.id || !x.held) x.t = now;
      Object.assign(x, { id: j.id, w: j.w, held: true, kept: false, k });
    });
    if (j.pages.length) owned.set(j.id, j.pages);
    else owned.delete(j.id);
  }

  // freed pages that keep their tokens until they are taken again
  function cache(j) {
    for (const p of j.pages) if (pages[p] && !pages[p].held) pages[p].kept = true;
  }

  // a copy queued (state 0) or done
  function kv(j) {
    const now = performance.now();
    for (const p of j.pages || []) {
      if (!j.state) dma.set(p, { dir: j.dir, park: j.park, t1: 0 });
      else if (dma.has(p)) dma.get(p).t1 = now;
    }
  }

  function draw(now) {
    if (pages.length !== npages()) reset();
    zoom(now);
    const W = cv.clientWidth, n = view();
    const free = rgb(css("--kv-free"));
    const wc = Array.from({ length: 8 }, (_, w) => rgb(waveColor(w)));
    ctx.fillStyle = css("--surface-1");
    ctx.fillRect(0, 0, W, height);

    // per held page: its sequence now (wave, lit while its step runs)
    const live = new Map();   // sequence id -> { w, lit }
    for (const id of owned.keys()) {
      const q = st.seqs.get(id), s = q && q.slot >= 0 ? st.slots[q.slot] : null;
      const run = s && s.id === id && !s.released;
      const lit = run ? clamp(1 + (s.lit - now) / GLOW) : 0;
      live.set(id, { w: q ? q.w : -1, lit });
    }

    for (let p = 0; p < n; p++) {
      const x = pages[p], r = Math.floor(p / COLS), c = p % COLS, X = 2 + c * pitch, Y = r * rowP;
      const o = x.held ? live.get(x.id) : null;
      if (o) {
        if (o.w >= 0) x.w = o.w;
        if (o.lit > 0) x.t = now;
      }
      const f = x.w >= 0 ? Math.max(0, 1 - (now - x.t) / FADE) ** 2 : 0;   // darkens fastest at first
      if (x.w >= 0 && f <= 0 && !x.held && !x.kept) {
        x.w = -1;
        x.id = 0;
      }
      let col = free;
      if (x.w >= 0) {
        const lit = o ? o.lit : 0;
        col = mix(free, wc[x.w % 8], x.held ? 0.5 + 0.5 * lit : x.kept ? 0.15 : 0.25 * f);
      }
      ctx.fillStyle = rgbStr(col);
      ctx.fillRect(X, Y, pitch - GAP, cellH);
      if (x.kept && x.w >= 0) {
        ctx.strokeStyle = rgbStr(mix(free, wc[x.w % 8], 0.6));
        ctx.lineWidth = 1;
        ctx.strokeRect(X + 0.5, Y + 0.5, pitch - GAP - 1, cellH - 1);
      }
      if (o && o.lit > 0) {
        ctx.strokeStyle = `rgba(255, 255, 255, ${o.lit})`;
        ctx.lineWidth = 1;
        ctx.strokeRect(X + 0.5, Y + 0.5, pitch - GAP - 1, cellH - 1);
      }

      const d = dma.get(p);
      if (d && d.t1 && now - d.t1 > DMA_HOLD) dma.delete(p);
      else if (d) {   // a copy: stripes moving in its direction
        const P = 6, inb = d.dir === "in", o2 = ((now / 12) % P) * (inb ? 1 : -1), w = pitch - GAP;
        ctx.save();
        ctx.globalAlpha = d.t1 ? clamp(1 - (now - d.t1) / DMA_HOLD) : 1;
        ctx.beginPath();
        ctx.rect(X, Y, w, cellH);
        ctx.clip();
        ctx.strokeStyle = inb ? "rgba(255, 255, 255, 0.85)" : "rgba(5, 11, 24, 0.8)";
        ctx.lineWidth = 2;
        ctx.beginPath();
        for (let a = o2 - cellH - P; a < w + P; a += P) {
          ctx.moveTo(X + a, Y + cellH);
          ctx.lineTo(X + a + cellH, Y);
        }
        ctx.stroke();
        ctx.restore();
      }
    }
  }

  // the waves' colors, free, and the copies
  function legend(host) {
    const item = (bg, text) => {
      const s = document.createElement("span"), i = document.createElement("i");
      i.style.background = bg;
      s.append(i, text);
      return s;
    };

    const waves = Array.from({ length: Math.max(1, st.waves) }, (_, w) => item(`var(--wave-${w % 8})`, `wave ${waveName(w)}`));
    const stripes = (c, a) => `repeating-linear-gradient(${a}deg, ${c} 0 2px, transparent 2px 5px), var(--wave-0)`;
    const kept = item("var(--kv-free)", "kept");
    kept.firstChild.style.boxShadow = "inset 0 0 0 1px var(--wave-0)";
    host.replaceChildren(...waves, item("var(--kv-free)", "free"), kept, item(stripes("#fff", 45), "load"),
      item(stripes("rgba(5, 11, 24, 0.75)", 135), "store"));
  }

  cv.addEventListener("pointermove", (m) => {
    const rect = cv.getBoundingClientRect(), px = m.clientX - rect.left, py = m.clientY - rect.top;
    const c = Math.floor((px - 2) / pitch), p = Math.floor(py / rowP) * COLS + c;
    if (c < 0 || c >= COLS || p < 0 || p >= Math.min(pages.length, view())) {
      tip.style.display = "none";
      return;
    }
    const x = pages[p], kvb = (st.hello && st.hello.kv_token_bytes) || 0;
    const lines = [`${kp()} tokens · KV ${fmtBytes(kp() * kvb)} over the GPUs`];
    if (x.w < 0) lines.push("free");
    else {
      lines.push(`${x.held ? "held by" : "last held by"} request #${x.id} · wave ${waveName(x.w)}`,
        `its tokens ${x.k * kp()}-${(x.k + 1) * kp() - 1}`);
      if (!x.held) lines.push(`let go ${((performance.now() - x.t) / 1000).toFixed(1)} s ago`);
      if (x.kept) lines.push("keeps its tokens: a stream that starts with them takes it back without a copy");
    }
    const d = dma.get(p);
    if (d) lines.push(`${d.dir === "in" ? (d.park ? "coming back from host memory" : "restoring a snapshot") : d.park ? "parking in host memory" : "saving a snapshot"}${d.t1 ? " (done)" : ""}`);
    showTip(tip, px, py, `page ${p}`, lines, cv.parentElement);
  });
  cv.addEventListener("pointerleave", () => (tip.style.display = "none"));
  const used = () => pages.filter((x) => x.held).length;   // pages held now
  const kept = () => pages.filter((x) => x.kept && !x.held).length;   // free pages that keep their tokens
  return { reset, resize, setPages, cache, kv, draw, legend, used, kept, shown: view };
}
