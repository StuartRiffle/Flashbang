# Throughput through an OpenAI-compatible server (Flashbang's front end, llama-server, or another engine), the same
# requests for all: N concurrent streamed /v1/chat/completions of coding requests (tool/coding_prompts.py: a file
# excerpt and a task, about 1.2K prompt tokens) or with --prose of stories, greedy, thinking off, each its own (a run tag
# leads every prompt, so no prefix is reused across runs). Prints each stream's time to first token and decode rate, then
# one JSON line per stream count and round (--rounds: the next N prompts each): aggregate generation rate (prefill
# included), the rate while every stream decodes and a stream's mean rate then, median first token and decode rate, prompt
# tokens.
#   python tool/bench_api.py --url http://127.0.0.1:11434[,<url>...] --n 1,2,4,8,16,32 [--max-tokens 512] [--prose] [--rounds 1]
#       [--label x --out f.jsonl]
import argparse, asyncio, json, random, statistics, time
import aiohttp
from coding_prompts import coding_prompt, story_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:11434", help="a comma-separated list deals the streams over several servers")
ap.add_argument("--n", default="1", help="concurrent streams, a comma-separated list runs each in turn")
ap.add_argument("--max-tokens", type=int, default=512)
ap.add_argument("--prose", action="store_true", help="stories instead of coding requests")
ap.add_argument("--rounds", type=int, default=1, help="repeat each stream count with the next prompts")
ap.add_argument("--model", default="current")
ap.add_argument("--label", default="")
ap.add_argument("--out", help="append each stream count's JSON line to this file")
a = ap.parse_args()


async def one(s, i, tag, t0):
    body = {"model": a.model, "messages": [{"role": "user", "content": (story_prompt if a.prose else coding_prompt)(i, tag)}],
            "max_tokens": a.max_tokens, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
            "reasoning_effort": "none", "chat_template_kwargs": {"enable_thinking": False}}
    first, n, usage, times = None, 0, None, []
    urls = a.url.split(",")
    async with s.post(f"{urls[i % len(urls)]}/v1/chat/completions", json=body) as r:
        if r.status != 200:
            raise RuntimeError(f"HTTP {r.status}: {await r.text()}")
        async for line in r.content:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:])
            usage = d.get("usage") or usage
            if any(c.get("delta", {}).get(k) for c in d.get("choices", []) for k in ("content", "reasoning_content", "reasoning")):
                first = first or time.time()
                times.append(time.time() - t0)
                n += 1
    end = time.time()
    gen = (usage or {}).get("completion_tokens") or n
    return dict(ttft=first - t0 if first else -1, gen=gen, end=end - t0, prompt=(usage or {}).get("prompt_tokens", 0),
                rate=(gen - 1) / (end - first) if first and end > first and gen > 1 else 0, usage=usage is not None,
                times=times)


def all_decoding(res):   # tokens a second while every stream decodes: from the last first token to the first last one
    res = [r for r in res if r["times"]]   # (of a reply that ran to max_tokens: one that ended early ends no window);
    if not res:                            # and the mean of the streams' rates then, each up to its own end
        return None, None
    full = [r["times"][-1] for r in res if r["gen"] >= a.max_tokens]
    lo, hi = max(r["times"][0] for r in res), min(full or [r["times"][-1] for r in res])
    if hi - lo < 1:
        return None, None
    toks = [sum(lo < t <= hi for t in r["times"]) * r["gen"] / len(r["times"]) for r in res]
    each = [k / (min(hi, r["times"][-1]) - lo) for k, r in zip(toks, res) if r["times"][-1] - lo >= 1]
    return round(sum(toks) / (hi - lo), 2), round(statistics.mean(each), 2)


async def run(n, k):   # the k-th round
    tag = f"{random.getrandbits(48):012x}"
    t0 = time.time()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=6 * 3600)) as s:
        res = await asyncio.gather(*(one(s, i, tag, t0) for i in range(k * n, (k + 1) * n)))
    dt = max(r["end"] for r in res)
    decoding, stream = all_decoding(res)
    for i, r in enumerate(res):
        print(f"stream {i}: {r['prompt']} prompt tokens, first token {r['ttft']:7.2f} s, {r['gen']} tokens, {r['rate']:6.2f} tok/s")
    out = dict(label=a.label, n=n, prompt_tokens=statistics.median(r["prompt"] for r in res),
               ttft_s=round(statistics.median(r["ttft"] for r in res), 2), decode_tok_s=round(statistics.median(r["rate"] for r in res), 2),
               aggregate_tok_s=round(sum(r["gen"] for r in res) / dt, 2), decoding_tok_s=decoding, stream_tok_s=stream, wall_s=round(dt, 1),
               tokens=sum(r["gen"] for r in res), usage=all(r["usage"] for r in res))
    print(json.dumps(out), flush=True)
    if a.out:
        with open(a.out, "a") as f:
            f.write(json.dumps(out) + "\n")


for n in map(int, a.n.split(",")):
    for k in range(a.rounds):
        asyncio.run(run(n, k))
