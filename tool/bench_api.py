# Throughput through an OpenAI-compatible server (Flashbang's front end or llama-server), the same requests for
# both: N concurrent streamed /v1/completions of a text prompt, greedy, each its own (no shared prefix to reuse).
# Prints each stream's time to first token and decode rate, then one JSON line: aggregate generation rate, median
# first token and decode rate, prompt tokens.
#   python tool/bench_api.py --url http://127.0.0.1:11434 --n 1|8|32 [--max-tokens 256] [--prompt-file f --prompt-chars N]
import argparse, asyncio, json, statistics, time
import aiohttp

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:11434")
ap.add_argument("--n", type=int, default=1, help="concurrent streams")
ap.add_argument("--max-tokens", type=int, default=256)
ap.add_argument("--prompt-file", help="a long text to start each prompt with (prefill), instead of a short request")
ap.add_argument("--prompt-chars", type=int, default=0, help="--prompt-file: its first this many characters (0: all)")
ap.add_argument("--label", default="")
a = ap.parse_args()

TOPICS = ["a cat who runs a tiny bakery", "a lighthouse keeper's cat", "a cat who learns to sail", "a cat detective in Paris",
          "a cat living on a space station", "a cat and a very old tortoise", "a cat who collects buttons", "a cat orchestra",
          "a cat who is afraid of mice", "a cat mayor of a small town", "a cat who writes letters", "a cat at the opera"]
long_text = open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else ""
if a.prompt_chars:
    long_text = long_text[:a.prompt_chars]


def prompt(i):   # distinct from its first token: request i's number leads
    head = f"Request {i}. "
    if long_text:
        return head + long_text + "\n\nSummarize the text above in a few paragraphs.\n\n"
    return head + f"Here is a long, rambling story about {TOPICS[i % len(TOPICS)]}.\n\n"


async def one(s, i, t0):
    body = {"model": "x", "prompt": prompt(i), "max_tokens": a.max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    first, n, usage = None, 0, None
    async with s.post(f"{a.url}/v1/completions", json=body) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {await r.text()}")
        async for line in r.content:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            if any(c.get("text") for c in d.get("choices", [])):
                first = first or time.time()
                n += 1
    end = time.time()
    gen = (usage or {}).get("completion_tokens") or n
    return dict(ttft=first - t0 if first else -1, gen=gen, end=end - t0, prompt=(usage or {}).get("prompt_tokens", 0),
                rate=(gen - 1) / (end - first) if first and end > first and gen > 1 else 0)


async def main():
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6 * 3600)) as s:
        res = await asyncio.gather(*(one(s, i, t0) for i in range(a.n)))
    dt = max(r["end"] for r in res)
    for i, r in enumerate(res):
        print(f"stream {i}: {r['prompt']} prompt tokens, first token {r['ttft']:7.2f} s, {r['gen']} tokens, {r['rate']:6.2f} tok/s")
    out = dict(label=a.label, n=a.n, prompt_tokens=statistics.median(r["prompt"] for r in res),
               ttft_s=round(statistics.median(r["ttft"] for r in res), 2), decode_tok_s=round(statistics.median(r["rate"] for r in res), 2),
               aggregate_tok_s=round(sum(r["gen"] for r in res) / dt, 2), wall_s=round(dt, 1), tokens=sum(r["gen"] for r in res))
    print(json.dumps(out))


asyncio.run(main())
