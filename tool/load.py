# Load test: N concurrent streaming chat requests with different prompts; aggregate and per-stream token rates.
#   python tool/load.py [--n 8] [--max-tokens 300] [--port 11434] [--temperature 0.8]
#   python tool/load.py --n 16 --dump prompts.txt [--model <package>]   the same prompts, tokenized, for flashbang --mode bench --prompts
import argparse, asyncio, json, os, sys, time
from pathlib import Path
import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=8)
ap.add_argument("--max-tokens", type=int, default=300)
ap.add_argument("--port", type=int, default=11434)
ap.add_argument("--temperature", type=float, default=0.8)
ap.add_argument("--dump", help="write the tokenized prompts (one line of ids each) and exit")
MODELS = Path(os.environ.get("FLASHBANG_MODEL_PATH") or Path.home() / ".cache/flashbang/models")   # as the app
ap.add_argument("--model", default=str(MODELS / "Qwen-3.8-Flash-Next-Q3.flashbang.zip"),
                help="--dump: the model package whose tokenizer and template to use")
a = ap.parse_args()
TOPICS = ["a cat who runs a tiny bakery", "a lighthouse keeper's cat", "a cat who learns to sail", "a cat detective in Paris",
          "a cat living on a space station", "a cat and a very old tortoise", "a cat who collects buttons", "a cat orchestra",
          "a cat who is afraid of mice", "a cat mayor of a small town", "a cat who writes letters", "a cat at the opera"]


msgs = lambda i: [{"role": "user", "content": f"Tell me a long, rambling story about {TOPICS[i % len(TOPICS)]}."}]
if a.dump:
    from tok import Tok
    t = Tok(a.model)
    with open(a.dump, "w") as f:
        for i in range(a.n):
            f.write(" ".join(map(str, t.encode(t.render(msgs(i), enable_thinking=False)))) + "\n")
    print(f"wrote {a.n} prompts to {a.dump}")
    sys.exit()


async def one(s, i, t0):
    body = {"model": "qfn", "stream": True, "max_tokens": a.max_tokens, "temperature": a.temperature,
            "messages": msgs(i),
            "chat_template_kwargs": {"enable_thinking": False}}
    first, n = None, 0
    async with s.post(f"http://127.0.0.1:{a.port}/v1/chat/completions", json=body) as r:
        async for line in r.content:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            if any(c["delta"].get("content") for c in d["choices"]):
                first = first or time.time()
                n += 1
    return first - t0 if first else -1, n, time.time() - t0


async def main():
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        res = await asyncio.gather(*(one(s, i, t0) for i in range(a.n)))
    dt = time.time() - t0
    tot = sum(r[1] for r in res)
    for i, (ttft, n, end) in enumerate(res):
        print(f"stream {i}: first token {ttft:5.2f} s, {n} chunks, {n / max(end - ttft, 1e-9):5.1f} tok/s")
    print(f"{a.n} streams: {tot} chunks in {dt:.1f} s = {tot / dt:.1f} tok/s aggregate")


asyncio.run(main())
