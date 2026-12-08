# Timing charts on an RTX 4090 and an RTX 3090: how they were measured

The data behind `timing-charts.png`, which joins the four charts named below: decode speed per stream with 1 to 8 concurrent
streams, writing code, and the prompt speed of one stream. Measured with Flashbang 0.8.8 on 2026-12-08. Tokens per second.

## Qwen 4 35B A3B Q4 (`qwen-4-35b-a3b-q4-4090-3090.png`)

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 296.8 | 261.5 | 132.7 |
| 2 | 203.2 | 198.7 | 127.7 |
| 4 | 125.8 | 137.2 | 108.7 |
| 8 | 81.4 | 80.4 | 82.5 |

## Qwen 3.8 Flash Next Q3 (`qwen-3.8-flash-next-q3-4090-3090.png`)

| streams | MTP | no speculation |
|---|---|---|
| 1 | 107.8 | 68.3 |
| 2 | 82.0 | 57.4 |
| 4 | 53.4 | 46.6 |
| 8 | 33.6 | 33.0 |

## Qwen 3.8 27B Q4 (`qwen-3.8-27b-q4-4090-3090.png`)

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 125.9 | 103.8 | 44.4 |
| 2 | 125.6 | 96.3 | 37.1 |
| 4 | 113.0 | 92.2 | 36.3 |
| 8 | 103.4 | 88.5 | 34.9 |

## Prefill (`prefill-4090-3090.png`)

| model | prompt tok/s | first token after |
|---|---|---|
| Qwen 4 35B A3B Q4 | 4193 | 4.80, 4.81, 4.86 s |
| Qwen 3.8 Flash Next Q3 | 1026 | 18.75, 21.28, 19.10 s |
| Qwen 3.8 27B Q4 | 1627 | 12.40, 12.36, 12.51 s |

Three prompts of about 20K tokens (64,000 characters each of `rt/qfn.h` and `rt/main.cpp`), one at a time, in the MTP runs above:
the prompts' tokens over the time from the request to the first token.

## Setup

- **Machine**: RTX 4090 (450 W, about 1.7 GB in use by the desktop), RTX 3090 (power limit 300 W), Ryzen 9 5950X, 128 GB DDR4,
  Windows 10, NVIDIA driver 617.42.
- **Flashbang**: 0.8.8, the engine (`rt/flashbang.exe`) behind the front end (`fe/flashbang-desktop.exe`), as an installed copy
  runs it.
- **Experts** on the GPUs: all of the 35B's 10240; of Flash Next's 24576, 14274 with MTP and 16491 without speculation. The CPU
  computes the others.

## Settings

Every line: `--gpus 0,1 --context 163840 --kv-format e4m3 --slots 8 --vision 0 --kv-dram-mib 0 --kv-disk-days 0 --preload wait` (8-bit KV
cache; no prompt cache) and `--stats` with a scratch file. The 35B and Flash Next also `--ngram-dram-mib 10987` (the whole n-gram
table in RAM), Flash Next `--split 22 --vram-limit-mib 20288,22464 --reserve-mib 1088,640`.

- DFlash2: `--dflash 1`, up to 7 drafts a step. Flash Next's package has no DFlash2 drafter.
- MTP: up to 3 drafts a step, the 27B's default; `--mtp-depth 3` for the 35B and Flash Next.
- No speculation: `--mtp 0 --copy-drafts 0`.

```
flashbang-desktop --no-tray --port 11499 --model <35b-q4 | qfn-q3 | 27b-q4> -- <the settings above>
python tool/bench_api.py --url http://127.0.0.1:11499 --n <streams> --rounds <rounds> --max-tokens 512
```

## Method

1. Start the front end and wait until the model is ready, then warm up with 4 rounds of 2 requests of 256 tokens (Flash Next 6).
   Flash Next starts with the expert statistics of a machine in use, the 35B without any.
2. Send N requests at once and wait for all of them; a round is N requests, the next round takes the next N prompts.
3. The requests are `tool/coding_prompts.py`'s (an excerpt of one of the repository's files and a task), about 1.3K prompt tokens
   each, 512 generated tokens, greedy (`temperature 0`), thinking off, streamed. A random tag leads every round's prompts.
4. A round's rate is the mean of its streams' rates from the last stream's first token to the first full reply's end, a stream that
   ends early counted up to its end; a point is the mean of its rounds. Prompt processing is not in it.

## Every round

Qwen 4 35B A3B Q4:

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 343.0, 271.5, 281.3, 304.5, 273.2, 307.4 | 281.4, 261.4, 255.9, 265.4, 238.1, 267.1 | 132.7, 132.8, 132.8, 132.4, 132.7, 132.7 |
| 2 | 190.1, 203.1, 216.3 | 201.7, 201.4, 193.2 | 127.9, 127.6, 127.6 |
| 4 | 124.5, 127.0 | 139.3, 135.2 | 109.1, 108.2 |
| 8 | 81.6, 81.1 | 80.7, 80.0 | 82.9, 82.0 |

Qwen 3.8 Flash Next Q3:

| streams | MTP | no speculation |
|---|---|---|
| 1 | 123.9, 126.6, 92.8, 110.3, 89.9, 103.4 | 69.0, 71.7, 67.1, 64.8, 67.9, 69.3 |
| 2 | 94.2, 78.3, 73.4 | 59.6, 56.4, 56.2 |
| 4 | 53.5, 53.2 | 47.0, 46.1 |
| 8 | 34.7, 32.4 | 34.2, 31.9 |

Qwen 3.8 27B Q4:

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 124.1, 103.5, 154.6, 136.3, 125.0, 112.3, 129.2, 114.1, 153.9, 105.4, 121.5, 130.6 | 104.4, 91.0, 121.6, 103.0, 101.0, 101.8 | 44.4, 44.4 |
| 2 | 117.9, 147.3, 118.9, 109.1, 144.7, 115.6 | 87.3, 107.0, 94.5 | 37.1 |
| 4 | 113.5, 112.5 | 89.9, 94.4 | 36.3 |
| 8 | 98.0, 108.8 | 85.1, 91.9 | 34.9 |

With drafts the rate varies with the prompt: how often the drafts stand.
