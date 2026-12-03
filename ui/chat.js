// Chat page: a conversation with the loaded model over /v1/chat/completions (streamed), for quick questions and to
// see that a model works. Images (with the vision encoder on) and UTF-8 text files attach by the button, by pasting or
// by dropping them; a text file goes into its message as a fenced block. The meter is the conversation's share of the
// context, as the front end counts it (/chat/tokens: the template's prompt, images included), plus the reply's tokens
// while it streams. With chat history on (Settings, Server; off by default) every chat is saved as a JSON file with
// its attachments inside (/chats), and the list beside it resumes or deletes them; off, a chat lasts as long as the
// page.
import { st, fmtBytes } from "./state.js";
import { markdown, build } from "./markdown.js";

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};

const IMAGES = ["image/png", "image/jpeg", "image/gif", "image/webp", "image/bmp"];   // what the front end decodes
const IMAGE_URL = /^data:image\/(png|jpeg|gif|webp|bmp);base64,[A-Za-z0-9+/=]+$/;
const MAX_IMAGE = 20 << 20, MAX_TEXT = 1 << 20;
const EFFORTS = [["", "Default"], ["none", "None"], ["low", "Low"], ["medium", "Medium"], ["high", "High"]];
const ICON = {   // 16 x 16 strokes, like the navigation's
  plus: '<path d="M8 3v10M3 8h10"/>',
  trash: '<path d="M3 4.5h10M6.5 4.5V3h3v1.5M4.5 4.5l.6 8.5h5.8l.6-8.5"/>',
  copy: '<rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M10.5 5.5v-2a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2"/>',
  done: '<path d="M3 8.5l3 3 7-7"/>',
  redo: '<path d="M13 8a5 5 0 1 1-1.5-3.5M13 2.5v3h-3"/>',
  clip: '<path d="M10.5 4.5l-5 5a1.4 1.4 0 0 0 2 2l5.5-5.5a2.8 2.8 0 0 0-4-4L3.5 7.5a4.2 4.2 0 0 0 6 6l4-4"/>',
  send: '<path d="M8 13V3M3.5 7.5L8 3l4.5 4.5"/>',
  stop: '<rect x="4" y="4" width="8" height="8" rx="1.5" fill="currentColor"/>',
  file: '<path d="M4 1.5h5l3.5 3.5v9.5h-8.5z"/><path d="M9 1.5V5h3.5"/>',
  close: '<path d="M4 4l8 8M12 4l-8 8"/>',
  sliders: '<path d="M2 4.5h7M12 4.5h2M2 11.5h2M7 11.5h7"/><circle cx="10.5" cy="4.5" r="1.5"/><circle cx="5.5" cy="11.5" r="1.5"/>',
};
const svg = (name) => `<svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON[name]}</svg>`;

function iconBtn(name, label, act, cls = "") {
  const b = el("button", `icon ${cls}`);
  b.innerHTML = svg(name);
  b.title = label;
  b.setAttribute("aria-label", label);
  b.onclick = act;
  return b;
}

const json = (body, method = "POST") => ({ method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
async function call(url, init) {
  const r = await fetch(url, init), j = await r.json().catch(() => ({}));
  if (!r.ok) throw Error(j.error?.message || `${r.status} ${r.statusText}`);
  return j;
}

const newId = () => new Date().toISOString().slice(0, 19).replace(/[-:]/g, "").replace("T", "-") + "-" + Math.random().toString(36).slice(2, 7);
const fmtK = (n) => (n >= 1000 ? `${(n / 1000).toFixed(n < 10000 ? 1 : 0)}K` : String(n));
const ago = (t) => {
  const s = (Date.now() - t) / 1000;
  return s < 60 ? "just now" : s < 3600 ? `${Math.floor(s / 60)} min ago` : s < 86400 ? `${Math.floor(s / 3600)} h ago` : new Date(t).toLocaleDateString();
};
const titleOf = (c) => {
  const m = c.messages.find((x) => x.role === "user" && (x.content.trim() || x.attachments?.length));
  const line = m?.content.trim().split("\n")[0] || m?.attachments?.[0]?.name || "";
  return line.length > 60 ? `${line.slice(0, 57).trimEnd()}…` : line;
};

// a text file for the model: its name, then its text in a fence longer than any it holds
function fileBlock(a) {
  let run = 2;
  for (const m of a.text.matchAll(/`{3,}/g)) run = Math.max(run, m[0].length);
  const fence = "`".repeat(run + 1);
  return `${a.name}:\n${fence}\n${a.text}${a.text.endsWith("\n") ? "" : "\n"}${fence}`;
}

// a chat from a file, keeping only what the page makes: user and assistant text, raster images, text files
function normalize(j) {
  const str = (v) => (typeof v === "string" ? v : ""), num = (v) => (typeof v === "number" && isFinite(v) ? v : 0);
  const att = (a) => (a?.kind === "image" && IMAGE_URL.test(a.data) ? { kind: "image", name: str(a.name), type: str(a.type), size: num(a.size), data: a.data }
    : a?.kind === "text" && typeof a.text === "string" ? { kind: "text", name: str(a.name), type: str(a.type), size: num(a.size), text: a.text } : null);
  const messages = (Array.isArray(j.messages) ? j.messages : []).filter((m) => m?.role === "user" || m?.role === "assistant").map((m) => {
    const out = { role: m.role, content: str(m.content), time: num(m.time) };
    if (m.role === "user") out.attachments = (Array.isArray(m.attachments) ? m.attachments : []).map(att).filter(Boolean);
    for (const k of ["reasoning", "error", "model", "finish"]) if (str(m[k])) out[k] = m[k];
    if (m.usage) out.usage = { prompt: num(m.usage.prompt), completion: num(m.usage.completion), reasoning: num(m.usage.reasoning) };
    if (m.stats) out.stats = { first: num(m.stats.first), seconds: num(m.stats.seconds), thinking: num(m.stats.thinking) };
    return out;
  });
  return { version: 1, id: j.id, title: str(j.title), created: num(j.created) || Date.now(), updated: num(j.updated) || Date.now(), system: str(j.system),
    reasoning: EFFORTS.some(([v]) => v === j.reasoning) ? j.reasoning : "", temperature: typeof j.temperature === "number" ? j.temperature : null, messages };
}

export function chatView(host) {
  const fresh = (from) => ({ version: 1, id: newId(), title: "", created: Date.now(), updated: Date.now(),
    system: from?.system ?? "", reasoning: from?.reasoning ?? "", temperature: from?.temperature ?? null, messages: [] });
  let chat = fresh(), stored = false;   // stored: the chat has a file (an emptied one is saved too)
  let drafts = [], busy = null;          // busy: { controller, m } while a reply streams
  let history = { enabled: false, dir: "", chats: [] };
  let used = null, context = 0, countError = "", counting = 0, generated = 0;
  let note = null, noteTimer = 0, shownEngine = "", saving = Promise.resolve(), countTimer = 0;
  const views = new WeakMap();   // message -> its elements while shown

  const engine = () => st.sys?.engine || {};
  const ready = () => engine().status === "ready";

  // ---- the page: saved chats | header, options, conversation, composer
  const side = el("div", "card chat-side"), sideHead = el("div", "card-h");
  const newBtn = el("button", "chat-new");
  newBtn.innerHTML = `${svg("plus")}<span>New chat</span>`;
  sideHead.append(el("h2", "", "Chats"));
  const saveRow = el("div", "chat-save"), saveSwitch = el("button", "switch");
  saveSwitch.setAttribute("role", "switch");
  saveSwitch.setAttribute("aria-label", "Save chats");
  saveRow.append(el("span", "", "Save chats"), saveSwitch);
  const listBox = el("div", "chat-list"), where = el("div", "hint chat-where");
  side.append(sideHead, newBtn, saveRow, listBox, where);

  const main = el("div", "card chat-main"), head = el("div", "chat-head");
  const name = el("div", "chat-name"), title = el("h2"), model = el("span", "pill");
  name.append(title, model);
  const ctx = el("div", "chat-ctx"), ctxBar = el("div", "t"), ctxFill = el("i"), ctxText = el("span", "v");
  ctxBar.append(ctxFill);
  ctx.append(el("span", "k", "Context"), ctxBar, ctxText);
  const optsBtn = el("button", "chat-optbtn");
  optsBtn.innerHTML = `${svg("sliders")}<span>Options</span>`;
  optsBtn.setAttribute("aria-expanded", "false");
  head.append(name, ctx, optsBtn);

  const opts = el("div", "chat-opts"), system = el("textarea"), effort = el("div", "seg"), temp = el("input");
  opts.hidden = true;
  system.rows = 3;
  system.placeholder = "None";
  system.setAttribute("aria-label", "System prompt");
  temp.type = "number";
  temp.min = 0;
  temp.max = 2;
  temp.step = 0.1;
  temp.placeholder = "Default";
  temp.setAttribute("aria-label", "Temperature");
  opts.append(el("label", "", "System prompt"), system, el("label", "", "Reasoning effort"), effort, el("label", "", "Temperature"), temp);

  const log = el("div", "chat-log");
  const compose = el("div", "chat-compose"), draftsBox = el("div", "chat-drafts"), box = el("div", "chat-input");
  const input = el("textarea"), files = el("input"), sendBtn = el("button", "chat-send"), status = el("div", "chat-status");
  const attachBtn = iconBtn("clip", "Attach images or text files", () => files.click(), "chat-attach");
  input.rows = 1;
  input.placeholder = "Message the model";
  input.setAttribute("aria-label", "Message");
  files.type = "file";
  files.multiple = true;
  files.hidden = true;
  box.append(attachBtn, input, sendBtn);
  compose.append(draftsBox, box, status, files);
  main.append(head, opts, log, compose);

  const dialog = el("dialog", "chat-dialog");
  host.append(side, main, dialog);

  // ---- saved chats
  async function refresh() {
    try { history = await call("/chats"); } catch { /* the front end is restarting */ }
    sideList();
  }

  function sideList() {
    saveSwitch.classList.toggle("on", history.enabled);
    saveSwitch.setAttribute("aria-checked", String(history.enabled));
    where.replaceChildren();
    if (!history.enabled) {
      listBox.replaceChildren(el("div", "chat-off", "History is off: a chat lasts as long as this page, and New chat ends it. " +
        "Turn on Save chats to keep each one as a JSON file, its images and files inside."));
      return;
    }
    const folder = el("code", "", history.dir);
    folder.title = history.dir;
    where.append("Saved in ", folder, " · ");
    const set = el("a", "", "change");
    set.href = "#settings";
    where.append(set);
    if (!history.chats.length) return listBox.replaceChildren(el("div", "chat-off", "No saved chats yet."));
    listBox.replaceChildren(...history.chats.map((c) => {
      const row = el("div", `chat-item${c.id === chat.id ? " on" : ""}`), open = el("button", "chat-open");
      open.append(el("b", "", c.title || "Untitled chat"), el("span", "", `${c.messages} message${c.messages === 1 ? "" : "s"} · ${ago(c.updated)}`));
      open.title = `${c.title || "Untitled chat"}\n${new Date(c.updated).toLocaleString()} · ${fmtBytes(c.bytes)}`;
      open.onclick = () => load(c.id);
      if (c.id === chat.id) open.setAttribute("aria-current", "true");
      const del = iconBtn("trash", `Delete ${c.title || "this chat"}`, () => {
        if (!del.classList.contains("confirm")) {
          del.classList.add("confirm");
          del.textContent = "Delete";
          setTimeout(() => del.isConnected && sideList(), 3000);
        } else drop(c.id);
      }, "chat-del");
      row.append(open, del);
      return row;
    }));
  }

  async function load(id) {
    if (busy) return say("Stop the reply first");
    if (id === chat.id) return;
    try {
      chat = normalize(await call(`/chats/${encodeURIComponent(id)}`));
      stored = true;
      note = null;
      changed(false);
      log.scrollTop = log.scrollHeight;
    } catch (e) { say(`Cannot open the chat: ${e.message}`, true); }
  }

  async function drop(id) {
    if (busy && id === chat.id) return say("Stop the reply first");
    try { await call(`/chats/${encodeURIComponent(id)}`, { method: "DELETE" }); } catch (e) { return say(`Not deleted: ${e.message}`, true); }
    if (id === chat.id) {
      chat = fresh(chat);
      stored = false;
      changed(false);
    }
    refresh();
  }

  // the whole chat again (without a reply still streaming), one save at a time
  function save() {
    if (!history.enabled || (!chat.messages.length && !stored)) return;
    const c = chat;
    c.title = titleOf(c);
    c.updated = Date.now();
    const body = JSON.stringify({ ...c, messages: c.messages.filter((m) => m !== busy?.m) });
    saving = saving.then(async () => {
      try {
        await call(`/chats/${c.id}`, { method: "PUT", headers: { "Content-Type": "application/json" }, body });
        if (c === chat) stored = true;
        await refresh();
      } catch (e) { say(`Not saved: ${e.message}`, true); }
    });
  }

  saveSwitch.onclick = async () => {
    try { await call("/server", json({ chat_history: !history.enabled })); } catch (e) { return say(e.message, true); }
    await refresh();
    if (history.enabled) save();
  };

  newBtn.onclick = () => {
    if (busy) return say("Stop the reply first");
    const old = chat, wasStored = stored, lost = old.messages.length && !history.enabled;
    chat = fresh(old);
    stored = false;
    changed(false);
    if (lost) offer("Started a new chat; the last one was not saved.", "Bring it back", () => { chat = old; stored = wasStored; changed(false); });
    input.focus();
  };

  // ---- the request: the system prompt, then user text (files first) with images before it, and replies' text
  function apiMessages() {
    const out = [];
    if (chat.system.trim()) out.push({ role: "system", content: chat.system });
    for (const m of chat.messages) {
      if (m.role === "assistant") {
        if (m.content) out.push({ role: "assistant", content: m.content });
        continue;
      }
      const atts = m.attachments || [];
      const text = [...atts.filter((a) => a.kind === "text").map(fileBlock), m.content].filter(Boolean).join("\n\n");
      const images = atts.filter((a) => a.kind === "image").map((a) => ({ type: "image_url", image_url: { url: a.data } }));
      out.push({ role: "user", content: images.length ? [...images, ...(text ? [{ type: "text", text }] : [])] : text });
    }
    return out;
  }

  function request(messages) {
    const r = { model: "current", messages };
    if (chat.reasoning) r.reasoning_effort = chat.reasoning;
    if (chat.temperature !== null) r.temperature = chat.temperature;
    return r;
  }

  async function send(again) {
    if (busy || !ready()) return;
    if (!again) {
      const text = input.value.trim();
      if (!text && !drafts.length) return;
      chat.messages.push({ role: "user", content: text, attachments: drafts, time: Date.now() });
      input.value = "";
      drafts = [];
      showDrafts();
      fit();
    }
    note = null;
    const messages = apiMessages(), m = { role: "assistant", content: "", reasoning: "", time: Date.now() };
    chat.messages.push(m);
    const controller = new AbortController(), t0 = performance.now();
    busy = { controller, m };
    generated = 0;
    redraw(true);
    composer();
    save();
    recount();
    let first = 0, thought = 0, usage = null;
    try {
      const r = await fetch("/v1/chat/completions", { ...json({ ...request(messages), stream: true, stream_options: { include_usage: true } }), signal: controller.signal });
      if (!r.ok) throw Error((await r.json().catch(() => ({}))).error?.message || `${r.status} ${r.statusText}`);
      const reader = r.body.pipeThrough(new TextDecoderStream()).getReader();
      let buf = "";
      for (;;) {
        const { value, done } = await reader.read();
        if (done) break;
        buf += value;
        for (let cut; (cut = buf.indexOf("\n\n")) >= 0;) {
          const data = buf.slice(0, cut).split("\n").filter((l) => l.startsWith("data:")).map((l) => l.slice(5).trim()).join("\n");
          buf = buf.slice(cut + 2);
          if (!data || data === "[DONE]") continue;
          const j = JSON.parse(data);
          if (j.error) throw Error(j.error.message || "The reply failed");
          if (j.usage) usage = j.usage;
          const c = j.choices?.[0], d = c?.delta || {};
          if (d.reasoning_content || d.content) {
            first ||= performance.now();
            generated++;
          }
          if (d.reasoning_content) m.reasoning += d.reasoning_content;
          if (d.content) {
            if (m.reasoning && !thought) thought = performance.now();
            m.content += d.content;
          }
          if (c?.finish_reason) m.finish = c.finish_reason;
          paint(m);
        }
      }
    } catch (e) {
      if (e.name === "AbortError") m.finish = "stopped";
      else m.error = e.message;
    }
    const end = performance.now();
    m.model = engine().label || engine().model || "";
    if (usage) m.usage = { prompt: usage.prompt_tokens, completion: usage.completion_tokens, reasoning: usage.completion_tokens_details?.reasoning_tokens || 0 };
    if (first) m.stats = { first: (first - t0) / 1000, seconds: (end - first) / 1000, thinking: m.reasoning ? ((thought || end) - first) / 1000 : 0 };
    if (!m.reasoning) delete m.reasoning;
    busy = null;
    generated = 0;
    redraw();
    composer();
    save();
    recount();
  }

  function regenerate(m) {
    if (busy) return;
    if (m.role === "assistant") chat.messages.splice(chat.messages.indexOf(m), 1);
    send(true);
  }

  function remove(m) {
    const i = chat.messages.indexOf(m);
    if (busy || i < 0) return;
    chat.messages.splice(i, 1);
    changed();
    offer("Message deleted.", "Undo", () => {
      chat.messages.splice(Math.min(i, chat.messages.length), 0, m);
      changed();
    });
  }

  // after the chat changed as a whole: everything shown again, counted again, maybe saved
  function changed(write = true) {
    redraw();
    options();
    composer();
    sideList();
    recount();
    if (write) save();
  }

  // ---- the context meter
  async function recount() {
    const seq = ++counting, messages = apiMessages();
    if (!ready()) {
      used = null;
      countError = "No model loaded";
    } else if (!messages.some((m) => m.role !== "system")) {   // (a template may refuse a prompt without a user turn)
      used = 0;
      countError = "";
      context = st.hello?.ctx || context;
    } else {
      try {
        const j = await call("/chat/tokens", json(request(messages)));
        if (seq !== counting) return;
        used = j.tokens;
        context = j.context;
        countError = "";
      } catch (e) {
        if (seq !== counting) return;
        used = null;
        countError = `Cannot count the conversation's tokens: ${e.message}`;
      }
    }
    meter();
  }

  function meter() {
    const n = used === null ? null : used + generated, f = n !== null && context ? n / context : 0;
    ctxFill.style.width = `${Math.min(100, f * 100).toFixed(1)}%`;
    ctxFill.className = f >= 0.9 ? "crit" : f >= 0.75 ? "warn" : "";
    ctxText.textContent = n === null ? "—" : `${fmtK(n)} / ${fmtK(context)}`;
    ctx.title = n === null ? countError || "Not counted yet" : `${n.toLocaleString()} of ${context.toLocaleString()} tokens of context${busy ? ", the reply so far included" : ""}: ` +
      "the conversation as the model's chat template renders it, images included. A reply can take the rest.";
  }

  // ---- header, options, composer
  function header() {
    const e = engine();
    title.textContent = titleOf(chat) || "New chat";
    title.title = title.textContent;
    model.textContent = e.status === "ready" ? e.label : e.status === "loading" ? `loading ${e.label}…` : e.status === "error" ? "engine stopped" : "no model loaded";
    model.className = `pill ${ready() ? "live" : "down"}`;
    meter();
  }

  function options() {
    system.value = chat.system;
    temp.value = chat.temperature ?? "";
    effort.replaceChildren(...EFFORTS.map(([v, text]) => {
      const b = el("button", v === chat.reasoning ? "on" : "", text);
      b.setAttribute("aria-pressed", String(v === chat.reasoning));
      b.title = v ? `reasoning_effort ${v}` : "The model's own default";
      b.onclick = () => { chat.reasoning = v; options(); recount(); save(); };
      return b;
    }));
    optsBtn.classList.toggle("set", !!(chat.system.trim() || chat.reasoning || chat.temperature !== null));
  }
  system.oninput = () => {
    chat.system = system.value;
    optsBtn.classList.toggle("set", !!(chat.system.trim() || chat.reasoning || chat.temperature !== null));
    clearTimeout(countTimer);
    countTimer = setTimeout(recount, 500);
  };
  system.onchange = () => save();
  temp.onchange = () => {
    chat.temperature = temp.value === "" || !(+temp.value >= 0) ? null : Math.min(2, +temp.value);
    options();
    save();
  };
  optsBtn.onclick = () => {
    opts.hidden = !opts.hidden;
    optsBtn.classList.toggle("on", !opts.hidden);
    optsBtn.setAttribute("aria-expanded", String(!opts.hidden));
  };

  function composer() {
    sendBtn.innerHTML = svg(busy ? "stop" : "send");
    sendBtn.title = busy ? "Stop the reply (Esc)" : "Send (Enter)";
    sendBtn.setAttribute("aria-label", busy ? "Stop" : "Send");
    sendBtn.classList.toggle("stop", !!busy);
    sendBtn.disabled = !busy && (!ready() || (!input.value.trim() && !drafts.length));
    header();
    showStatus();
  }

  function say(text, error) {
    note = { text, error };
    clearTimeout(noteTimer);
    noteTimer = setTimeout(() => { note = null; showStatus(); }, 6000);
    showStatus();
  }

  function offer(text, label, act) {
    note = { text, label, act };
    clearTimeout(noteTimer);
    noteTimer = setTimeout(() => { note = null; showStatus(); }, 10000);
    showStatus();
  }

  function showStatus() {
    status.replaceChildren();
    if (note) {
      status.append(el("span", note.error ? "chat-err" : "", note.text));
      if (note.act) {
        const b = el("button", "", note.label);
        b.onclick = () => { const act = note.act; note = null; act(); showStatus(); };
        status.append(b);
      }
      return;
    }
    const line = el("span");
    if (!ready()) line.append(...notReady());
    else line.append(busy ? "Esc or the button stops the reply" : "Enter sends, Shift+Enter starts a new line");
    status.append(line);
  }

  // why there is nothing to talk to, and where to go
  function notReady() {
    const e = engine(), page = (hash, text) => {
      const a = el("a", "", text);
      a.href = hash;
      return a;
    };
    if (e.status === "loading") return [`Loading ${e.label}…`];
    if (e.status === "error") return ["The engine stopped: see ", page("#settings", "Settings"), ", or load a model on the ", page("#model", "Model page"), "."];
    return ["No model loaded: choose one on the ", page("#model", "Model page"), "."];
  }

  const fit = () => {
    input.style.height = "auto";
    input.style.height = `${input.scrollHeight + 2}px`;
  };
  input.oninput = () => { fit(); composer(); };
  input.onkeydown = (k) => {
    if (k.key === "Enter" && !k.shiftKey && !k.isComposing) {
      k.preventDefault();
      send();
    } else if (k.key === "Escape" && busy) busy.controller.abort();
  };
  sendBtn.onclick = () => (busy ? busy.controller.abort() : send());

  // ---- attachments: images as data URLs, text files as text
  const dataUrl = (f) => new Promise((ok, fail) => {
    const r = new FileReader();
    r.onload = () => ok(r.result);
    r.onerror = () => fail(r.error);
    r.readAsDataURL(f);
  });

  async function attach(list) {
    for (const f of list) {
      const name = f.name || (IMAGES.includes(f.type) ? "pasted image" : "pasted text");
      try {
        if (IMAGES.includes(f.type)) {
          if (f.size > MAX_IMAGE) throw Error(`larger than ${MAX_IMAGE >> 20} MB`);
          const data = await dataUrl(f);
          if (!IMAGE_URL.test(data)) throw Error("cannot be read");
          drafts.push({ kind: "image", name, type: f.type, size: f.size, data });
        } else {
          if (f.size > MAX_TEXT) throw Error(`larger than ${MAX_TEXT >> 20} MB, the limit for a text file`);
          let text = null;
          try { text = new TextDecoder("utf-8", { fatal: true }).decode(await f.arrayBuffer()); } catch { /* not UTF-8 */ }
          if (text === null || text.includes("\0")) throw Error("neither an image (PNG, JPEG, GIF, WebP, BMP) nor a UTF-8 text file");
          drafts.push({ kind: "text", name, type: f.type || "text/plain", size: f.size, text });
        }
      } catch (e) { say(`${name}: ${e.message}`, true); }
    }
    showDrafts();
    composer();
  }

  function showDrafts() {
    draftsBox.replaceChildren(...drafts.map((a) => {
      const chip = a.kind === "image" ? el("div", "chat-thumb") : el("div", "chip");
      if (a.kind === "image") {
        const img = el("img");
        img.src = a.data;
        img.alt = a.name;
        chip.append(img);
      } else chip.innerHTML = svg("file");
      if (a.kind !== "image") chip.append(el("span", "", a.name), el("small", "", fmtBytes(a.size)));
      chip.title = `${a.name} · ${fmtBytes(a.size)}`;
      chip.append(iconBtn("close", `Remove ${a.name}`, () => { drafts.splice(drafts.indexOf(a), 1); showDrafts(); composer(); }, "chat-unattach"));
      return chip;
    }));
    const v = st.hello?.vision;
    if (ready() && v === 0 && drafts.some((a) => a.kind === "image"))
      draftsBox.append(el("div", "chat-warn", "This model runs without its vision encoder: turn on Images on the Settings page (Vision) to send images."));
  }

  files.onchange = () => { attach([...files.files]); files.value = ""; };
  input.onpaste = (e) => {
    const list = [...(e.clipboardData?.files || [])];
    if (!list.length) return;
    e.preventDefault();
    attach(list);
  };
  let dragging = 0;
  const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes("Files");
  main.ondragenter = (e) => { if (hasFiles(e)) { dragging++; main.classList.add("drop"); } };
  main.ondragleave = () => { if (--dragging <= 0) { dragging = 0; main.classList.remove("drop"); } };
  main.ondragover = (e) => { if (hasFiles(e)) e.preventDefault(); };
  main.ondrop = (e) => {
    dragging = 0;
    main.classList.remove("drop");
    if (!hasFiles(e)) return;
    e.preventDefault();
    attach([...e.dataTransfer.files]);
  };

  function zoom(a) {
    const hd = el("div", "card-h");
    hd.append(el("h2", "", a.name), el("span", "sub", fmtBytes(a.size)), iconBtn("close", "Close", () => dialog.close(), "right"));
    let body;
    if (a.kind === "image") {
      body = el("img");
      body.src = a.data;
      body.alt = a.name;
    } else body = el("pre", "", a.text);
    dialog.replaceChildren(hd, body);
    dialog.showModal();
  }
  dialog.onclick = (e) => { if (e.target === dialog) dialog.close(); };

  // ---- the conversation
  const atEnd = () => log.scrollHeight - log.scrollTop - log.clientHeight < 60;

  function redraw(end) {
    const top = log.scrollTop, stick = end || atEnd();
    if (!chat.messages.length) {
      const box = el("div", "chat-empty"), line = el("div");
      if (ready()) line.append("Ask something small to see that the model works. Images and text files attach with the paperclip, by pasting or by dropping them here.");
      else line.append(...notReady());
      box.append(el("b", "", ready() ? `Chat with ${engine().label}` : "Nothing to chat with yet"), line);
      log.replaceChildren(box);
    } else log.replaceChildren(...chat.messages.map(view));
    log.scrollTop = stick ? log.scrollHeight : top;
  }

  function view(m) {
    const v = { box: el("div", `cm ${m.role}`), body: el("div", "cm-body"), meta: el("div", "cm-meta") };
    if (m.attachments?.length) v.body.append(attachments(m.attachments));
    if (m.role === "assistant") {
      v.think = el("details", "cm-think");
      v.sum = el("summary");
      v.thought = el("div", "tx");
      v.sum.onclick = () => (v.touched = true);
      v.think.append(v.sum, v.thought);
      v.md = el("div", "md");
      v.err = el("div", "cm-err");
      v.body.append(v.think, v.md, v.err);
    } else {
      v.md = el("div", "cm-text");
      v.body.append(v.md);
    }
    v.box.append(v.body, v.meta);
    views.set(m, v);
    update(m);
    return v.box;
  }

  function update(m) {
    const v = views.get(m), live = busy?.m === m;
    if (!v) return;
    if (m.role === "user") {
      v.md.textContent = m.content;
      v.md.hidden = !m.content;
    } else {
      v.think.hidden = !m.reasoning;
      if (m.reasoning) {
        v.sum.textContent = live && !m.content ? "Thinking…" : m.stats?.thinking ? `Thought for ${m.stats.thinking.toFixed(1)} s` : "Thoughts";
        v.thought.textContent = m.reasoning;
        if (!v.touched) v.think.open = live && !m.content;
        if (live) v.thought.scrollTop = v.thought.scrollHeight;
      }
      v.md.replaceChildren(...markdown(m.content).map(build));
      for (const pre of v.md.querySelectorAll("pre")) {
        const wrap = el("div", "md-pre"), bar = el("div", "md-bar"), code = pre.firstChild;
        bar.append(el("span", "", code.dataset.lang || ""), iconBtn("copy", "Copy the code", (e) => copy(code.textContent, e.currentTarget)));
        pre.replaceWith(wrap);
        wrap.append(bar, pre);
      }
      if (live && !m.content && !m.reasoning) v.md.append(el("span", "cm-wait"));
      v.err.hidden = !m.error;
      v.err.textContent = m.error || "";
    }
    v.meta.replaceChildren(info(m), actions(m));
  }

  let painting = 0;
  function paint(m) {
    if (painting) return;
    painting = setTimeout(() => {
      painting = 0;
      const stick = atEnd();
      update(m);
      meter();
      if (stick) log.scrollTop = log.scrollHeight;
    }, 50);
  }

  function info(m) {
    const span = el("span", "cm-info"), parts = [];
    if (busy?.m === m) parts.push(generated ? `${generated} tokens…` : "waiting for the first token…");
    else if (m.role === "assistant") {
      const u = m.usage, s = m.stats;
      if (m.model) parts.push(m.model);
      if (u) parts.push(`${u.completion} tokens${u.reasoning ? `, ${u.reasoning} thinking` : ""}`);
      if (u && s && u.completion > 1 && s.seconds > 0.05) parts.push(`${((u.completion - 1) / s.seconds).toFixed(1)} tok/s`);
      if (s) parts.push(`first token ${s.first.toFixed(2)} s`);
      if (m.finish === "length") parts.push("cut off at the output limit");
      if (m.finish === "stopped") parts.push("stopped");
      if (u) span.title = `prompt ${u.prompt} tokens, reply ${u.completion}`;
    }
    span.textContent = parts.join(" · ");
    return span;
  }

  function actions(m) {
    const box = el("span", "cm-acts");
    if (busy) return box;
    if (m.content) box.append(iconBtn("copy", "Copy", (e) => copy(m.content, e.currentTarget)));
    if (chat.messages.at(-1) === m && ready()) box.append(iconBtn("redo", m.role === "assistant" ? "Regenerate" : "Reply", () => regenerate(m)));
    box.append(iconBtn("trash", "Delete this message", () => remove(m)));
    return box;
  }

  function attachments(list) {
    const box = el("div", "cm-files");
    for (const a of list) {
      let b;
      if (a.kind === "image") {
        b = el("button", "cm-img");
        const img = el("img");
        img.src = a.data;
        img.alt = a.name;
        b.append(img);
      } else {
        b = el("button", "chip");
        b.innerHTML = svg("file");
        b.append(el("span", "", a.name), el("small", "", fmtBytes(a.size)));
      }
      b.title = `${a.name} · ${fmtBytes(a.size)}`;
      b.onclick = () => zoom(a);
      box.append(b);
    }
    return box;
  }

  async function copy(text, button) {
    try {
      await navigator.clipboard.writeText(text);
      const was = button.innerHTML;
      button.innerHTML = svg("done");
      setTimeout(() => (button.innerHTML = was), 1200);
    } catch { say("The browser did not allow copying", true); }
  }

  changed(false);

  return {
    show() {   // the page opened
      refresh();
      this.render();
      if (window.matchMedia("(min-width: 761px)").matches) input.focus({ preventScroll: true });
    },
    render() {   // 4 times a second while shown: follows the engine
      const e = engine(), key = JSON.stringify([e.status, e.label, st.hello?.ctx, st.hello?.vision]);
      if (key === shownEngine) return;
      shownEngine = key;
      if (!chat.messages.length) redraw();
      else for (const m of chat.messages) if (views.has(m)) views.get(m).meta.replaceChildren(info(m), actions(m));
      showDrafts();
      composer();
      recount();
    },
  };
}
