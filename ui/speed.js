import { st } from "./state.js";

export function speedTest() {
  const box = document.createElement("div"); box.className = "speed-test";
  const button = document.createElement("button"), status = document.createElement("div"), results = document.createElement("div");
  button.id = "speed-test"; status.className = "hint"; status.setAttribute("role", "status"); results.className = "kv-rows";
  box.append(button, status, results);
  let data = null, previous = null, busy = false, polling = false, last = 0;
  function render() {
    const running = data?.status === "running";
    button.textContent = running ? "Cancel speed test" : "Speed test";
    button.disabled = busy || (!running && (!st.sys?.backend || st.seqs.size > 0));
    status.textContent = data?.phase || "Single stream + loaded · about 25–45 seconds";
    results.replaceChildren();
    for (const [key, label] of [["single", "1 stream"], ["loaded", `${data?.load_streams || "Many"} streams`]]) {
      const value = data?.[key]; if (!value) continue;
      const name = document.createElement("span"), rate = document.createElement("span"); name.className = "k"; rate.className = "v";
      name.textContent = label; rate.textContent = `${value.tok_s.toFixed(1)} tok/s`;
      rate.title = `${value.tokens} tokens in ${value.seconds.toFixed(2)}s; halves ${value.first_half_tok_s.toFixed(1)} / ${value.second_half_tok_s.toFixed(1)} tok/s`;
      if (previous?.model === data.model && previous[key]?.streams === value.streams) rate.title += `; previous ${previous[key].tok_s.toFixed(1)} tok/s`;
      results.append(name, rate);
    }
    if (data?.status === "done") status.textContent = `${data.model} · ${new Date(data.started * 1000).toLocaleTimeString()}`;
  }
  async function read() {
    if (polling || document.hidden || performance.now() - last < (data?.status === "running" ? 500 : 5000)) return;
    polling = true; last = performance.now();
    try { const r = await fetch("/speed-test"); if (r.ok) data = await r.json(); }
    catch (_) {} finally { polling = false; render(); }
  }
  button.onclick = async () => {
    if (data?.status === "done") previous = data;
    busy = true; render();
    try {
      const r = await fetch("/speed-test", { method: data?.status === "running" ? "DELETE" : "POST" });
      const result = await r.json();
      if (!r.ok) throw Error(result.error?.message || "Speed test failed");
      data = result.status ? result : { ...data, phase: "Cancelling…" };
    } catch (e) { data = { status: "error", phase: e.message }; }
    finally { busy = false; last = 0; render(); }
  };
  setInterval(read, 500);
  return { element: box, render };
}
