// A trial of other settings (fe/src/tune.rs), on every page while one is under way: what it changes, why, and Keep and
// Revert; then how it ended, until it is dismissed. An engine that crashed and was started again shows here too. From F_SYS.
import { st } from "./state.js";

const el = (tag, cls, text) => {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
};
const HIDE = "flashbang-trial-seen";   // the trial whose end was dismissed

export function trials(box, say) {
  let drawn = "";

  async function post(what, id) {
    box.querySelectorAll("button").forEach((b) => (b.disabled = true));
    try {
      const r = await fetch(`/tune/${what}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id, wait: 0 }) });
      if (!r.ok) say((await r.json()).error.message);
    } catch { say("The front end does not answer"); }
    drawn = "";
  }

  function button(text, title, go, cls) {
    const b = el("button", cls, text);
    b.title = title;
    b.onclick = go;
    return b;
  }

  function text(t) {
    const parts = Object.entries(t.set).map(([k, v]) => `${k} ${v || "auto"}`);
    if (t.model !== t.was.model) parts.unshift(t.model || "no language model");
    if (t.image !== t.was.image) parts.unshift(t.image || "no image model");
    const what = parts.join(", "), why = t.failure?.reason;
    if (t.crash) {
      if (t.state === "reverting") return `The engine crashed: starting it again…`;
      if (t.restored === "nothing") return "The engine crashed three times in ten minutes, or does not start again: it stays stopped. See the Model page.";
      return `The engine crashed and was started again${t.unsaved ? `, with ${t.restored === "safe" ? "careful settings" : "the last settings that worked"}, which are not saved` : ""}. ${why || ""}`;
    }
    switch (t.state) {
      case "draining": return `Trying ${what}, once the replies on the way are done…`;
      case "starting": return `Trying ${what}: the engine is starting…`;
      case "open": return `On trial: ${what}. Goes back in ${Math.max(1, Math.ceil(t.lease_left / 60))} min unless it is kept.`;
      case "keeping": return `Saving ${what}…`;
      case "reverting": return `Going back from ${what}${why ? `: ${why}` : ""}…`;
      case "kept": return `Changed: ${what}.`;
      case "refused": return `Not tried: ${what}. ${why}`;
      case "reverted": return t.unsaved ? `The saved settings do not start. Running with ${t.restored === "safe" ? "careful ones" : "the last that worked"}, which are not saved.`
        : t.restored === "nothing" ? `Went back from ${what}, but nothing starts: see the Model page.` : `Went back from ${what}${why ? `: ${why}` : ""}`;
      default: return "";
    }
  }

  return () => {
    const t = st.sys?.trial, over = t && !["draining", "starting", "open", "keeping", "reverting"].includes(t.state);
    const key = JSON.stringify([t, localStorage.getItem(HIDE)]);
    if (key === drawn) return;
    drawn = key;
    const line = t ? text(t) : "";
    box.hidden = !line || (over && localStorage.getItem(HIDE) === `${t.id} ${t.state}`);
    if (box.hidden) return;
    const words = el("span", "tune-text", line);
    words.title = t.why;
    if (t.why && !over) words.append(el("span", "sub", ` ${t.why}`));
    const acts = [];
    if (t.state === "open" || t.unsaved) acts.push(button("Keep", "Save these settings", () => post("keep", t.id), "primary"));
    if (t.state === "open") acts.push(button("Revert", "Go back to what ran before", () => post("revert", t.id)));
    if (t.state === "kept") acts.push(button("Undo", "Put the old settings back and start the engine again", () => post("revert", t.id)));
    if (over) acts.push(button("Dismiss", "", () => { localStorage.setItem(HIDE, `${t.id} ${t.state}`); box.hidden = true; }));
    box.replaceChildren(words, ...acts);
  };
}
