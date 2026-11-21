# Send a prompt to the OpenAI-style endpoint and stream the reply (reasoning dimmed, then the answer).
#   python tool/ask.py "What is the capital of France?" [--port 11434] [--think] [--max-tokens 256] [--temperature 0.7]
import argparse, json, sys, time, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("prompt", nargs="?", default="Explain in two sentences why the sky is blue.")
ap.add_argument("--port", type=int, default=11434)
ap.add_argument("--model", default="qfn")
ap.add_argument("--think", action="store_true", help="let the model reason first (shown dimmed)")
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--temperature", type=float, default=0.7)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

body = {"model": a.model, "messages": [{"role": "user", "content": a.prompt}], "stream": True,
        "max_tokens": a.max_tokens, "temperature": a.temperature, "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": a.think}}
req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
print(f"> {a.prompt}\n")
t0, first, n, usage, finish, in_reasoning = time.time(), None, 0, None, None, False
with urllib.request.urlopen(req) as r:
    for line in r:
        line = line.decode("utf-8").strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        d = json.loads(line[6:])
        usage = d.get("usage") or usage
        for c in d["choices"]:
            finish = c.get("finish_reason") or finish
            rs, ct = c["delta"].get("reasoning_content"), c["delta"].get("content")
            if rs:
                if not in_reasoning:
                    sys.stdout.write("\x1b[2m")
                    in_reasoning = True
                sys.stdout.write(rs)
            if ct:
                if in_reasoning:
                    sys.stdout.write("\x1b[0m\n\n")
                    in_reasoning = False
                sys.stdout.write(ct)
            if rs or ct:
                n += 1
                first = first or time.time()
            sys.stdout.flush()
if in_reasoning:
    sys.stdout.write("\x1b[0m")
dt = time.time() - t0
gen = (usage or {}).get("completion_tokens", n)
rate = f", {gen / (time.time() - first):.1f} tok/s after the first" if first and gen > 1 else ""
print(f"\n\n[{finish}; {usage}; {dt:.1f} s total, first token after {(first or time.time()) - t0:.1f} s{rate}]")
