// The tuning API (fe/src/tune.rs) as tools of the Chat page's model: with Tuning on in a chat's options the loaded model can
// look at its own engine and try other settings on it. The system prompt is the API's guide.
const NUMBER = { type: "number" }, SET = { type: "object", description: "Values by setting name, e.g. {\"slots\": 4}" };
const MODEL = { type: "string", description: "Another installed package's key, to run that instead" };

const API = {   // description, parameters, required ones, the request
  tune_status: ["The machine, the installed packages, what runs and with which settings.", {}, [], () => ["/tune/status"]],
  tune_observe: ["What the engine did in the last seconds: speed, how busy each GPU was, expert misses, caches, what stands out.",
    { seconds: { ...NUMBER, description: "5 to 300, 60 if left out" } }, [], (a) => [`/tune/observe?seconds=${Number(a.seconds) || 60}`]],
  tune_settings: ["The settings that can be changed: value, default, what each does.", {}, [], () => ["/tune/settings"]],
  tune_plan: ["Whether settings would fit in memory, and what they would displace. Changes nothing.", { set: SET, model: MODEL }, ["set"], (a) => ["/tune/plan", a]],
  tune_trial: ["Start the engine again with other settings, on trial. It goes back by itself if they fail or are not kept.",
    { set: SET, model: MODEL, why: { type: "string", description: "One line for the user" }, replace: { ...NUMBER, description: "The id of the open trial this one replaces" },
      allow_output_changes: { type: "boolean", description: "Only after the user agreed to a setting that changes what the model writes" } }, ["set", "why"], (a) => ["/tune/trial", a]],
  tune_wait: ["Wait for a trial that is still starting.", {}, [], () => ["/tune/trial?wait=100"]],
  tune_measure: ["Measure tokens a second, with one stream and with every slot busy. Takes up to 90 seconds.", {}, [], () => ["/tune/measure", {}]],
  tune_keep: ["Save the open trial's settings.", {}, [], () => ["/tune/keep", {}]],
  tune_revert: ["Take back the open trial, or the last one kept.", {}, [], () => ["/tune/revert", {}]],
  tune_history: ["Earlier trials and crashes.", {}, [], () => ["/tune/history"]],
};

export const TUNE_TOOLS = Object.entries(API).map(([name, [description, properties, required]]) =>
  ({ type: "function", function: { name, description, parameters: { type: "object", properties, required } } }));

let guide = "";
export async function readGuide() {
  if (!guide) guide = await (await fetch("/tune")).text();
}
export const tunePrompt = () => "You run in Flashbang, on the user's own computer, and can tune the engine that runs you. Your tools are the calls of the guide below: " +
  `tune_trial is POST /tune/trial, and so on. Do not guess at numbers: read them with the tools.\n\n${guide}`;

// a call's answer as text for the model, errors too
export async function runTune(name, args, signal) {
  try {
    if (!Object.hasOwn(API, name)) throw Error(`There is no tool ${name}`);
    const a = JSON.parse(args || "{}");
    if (typeof a.set === "string") a.set = JSON.parse(a.set);
    const [url, body] = API[name][3](a);
    const r = await fetch(url, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal } : { signal });
    return await r.text();
  } catch (e) {
    if (e.name === "AbortError") throw e;
    return JSON.stringify({ error: e.message });
  }
}

// a call in a few words, for the chat
export function tuneLine({ name, args, result }) {
  let a = {}, r = {};
  try { a = JSON.parse(args); r = JSON.parse(result); } catch { /* it runs, or its answer is no JSON */ }
  const set = Object.entries(a?.set || {}).map(([k, v]) => `${k} ${v}`).concat(a?.model || []).join(", ");
  const end = r?.error ? `: ${r.error.message || r.error}` : name === "tune_plan" && result ? (r.fits ? ": fits" : ": does not fit") : r?.state ? `: ${r.state}`
    : r?.loaded?.tok_s ? `: ${Math.round(r.single.tok_s)} and ${Math.round(r.loaded.tok_s)} tok/s` : "";
  return `${name.replace("tune_", "").replace(/^./, (c) => c.toUpperCase())}${set ? ` ${set}` : ""}${result ? end : "…"}`;
}
