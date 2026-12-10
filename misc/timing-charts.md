# Timing charts on an RTX 4090 and an RTX 3090: how they were measured

The data behind `timing-charts.png`, which joins four of the charts named below, and Inkling 2 Mini's and GLM 5.3 Flash's
charts: decode speed per stream with 1 to 8 concurrent streams (the 27B and Inkling to 32), writing code, and the prompt speed
of one stream. Measured with Flashbang 0.8.8 on 2026-12-08; Flash Next's DFlash2 line with 0.8.9, Inkling and the 27B's 16 and
32 streams with 0.9.0, whose engines run the other lines as 0.8.8's does; GLM with 0.10.0 on 2026-12-09. Tokens per second.

## Qwen 4 35B A3B Q4 (`qwen-4-35b-a3b-q4-4090-3090.png`)

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 300.8 | 275.6 | 122.6 |
| 2 | 198.4 | 180.9 | 101.6 |
| 4 | 140.5 | 140.3 | 88.7 |
| 8 | 73.2 | 81.4 | 69.6 |

## Qwen 3.8 Flash Next Q3 (`qwen-3.8-flash-next-q3-4090-3090.png`)

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 132.1 | 111.6 | 69.2 |
| 2 | 107.2 | 89.6 | 62.3 |
| 4 | 67.0 | 60.4 | 50.4 |
| 8 | 37.7 | 38.8 | 36.7 |

## Qwen 3.8 27B Q4 (`qwen-3.8-27b-q4-4090-3090.png`)

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 125.9 | 103.8 | 44.4 |
| 2 | 125.6 | 96.3 | 37.1 |
| 4 | 113.0 | 92.2 | 36.3 |
| 8 | 103.4 | 88.5 | 34.9 |
| 16 | 63.9 | 52.3 | 32.8 |
| 32 | 28.6 | 44.0 | 28.7 |

16 and 32 streams with 32 slots, where 8 streams ran at 103.4, 86.4 and 34.9. At 32 streams DFlash2 drafts little and runs as
fast as without speculation.

## Inkling 2 Mini Q4 (`inkling-2-mini-q4-4090-3090.png`, not in `timing-charts.png`)

| streams | DSpark | no speculation |
|---|---|---|
| 1 | 160.1 | 98.0 |
| 2 | 130.5 | 82.0 |
| 4 | 87.6 | 63.9 |
| 8 | 47.7 | 45.4 |
| 16 | 30.9 | 29.8 |
| 32 | 17.7 | 17.9 |

From 16 streams on DSpark drafts little.

## GLM 5.3 Flash Q2 (`glm-5.3-flash-q2-4090-3090.png`, not in `timing-charts.png`)

| streams | DFlash2 | no speculation | llama.cpp |
|---|---|---|---|
| 1 | 14.6 | 14.0 | 12.7 |
| 2 | 9.4 | 9.8 | 7.8 |
| 4 | 5.4 | 5.6 | 4.5 |
| 8 | 3.1 | 3.3 | - |

The 3090's SM clock locked (`nvidia-smi -i 1 -lgc 1695,2100`): unlocked, it idled at 210 - 675 MHz between its
kernels, and one stream ran at 12.1 tok/s with DFlash2, 11.0 without and 9.6 with llama.cpp (TUNING.md 2). DFlash2 drafts
for one stream (`mtp_streams` auto). Seconds to the first token, a stream's mean (prompts of about 1.2K tokens):

| streams | DFlash2 | no speculation | llama.cpp |
|---|---|---|---|
| 1 | 16.8 | 16.4 | 17.2 |
| 2 | 29.9 | 28.6 | 33.1 |
| 4 | 60.2 | 60.0 | 72.1 |
| 8 | 99.0 | 94.1 | - |

llama.cpp: b13104's `llama-server` on the same GGUF (ggml-org's `GLM-5.3-Flash-Q2_K_S`), `--jinja -c 32768 -np 8` and its
automatic fit: what fits on the GPUs, the other experts on the CPU. Its 8 streams did not finish with the lock (the run was
stopped twice for low memory); without it they ran at 2.3 tok/s, the first token after 168 s. GLM's template cannot turn
thinking off: Flashbang asks for its lowest effort, llama.cpp's template takes `enable_thinking` false.

## Prefill (`prefill-4090-3090.png`)

| model | prompt tok/s | first token after |
|---|---|---|
| Qwen 4 35B A3B Q4 | 4193 | 4.80, 4.81, 4.86 s |
| Qwen 3.8 Flash Next Q3 | 1026 | 18.75, 21.28, 19.10 s |
| Qwen 3.8 27B Q4 | 1627 | 12.40, 12.36, 12.51 s |

Three prompts of about 20K tokens (64,000 characters each of `rt/qfn.h` and `rt/main.cpp`), one at a time, with MTP and a 160K
context (Settings): the prompts' tokens over the time from the request to the first token.

## Setup

- **Machine**: RTX 4090 (450 W, about 1.7 GB in use by the desktop), RTX 3090 (power limit 300 W), Ryzen 9 5950X, 128 GB DDR4,
  Windows 10, NVIDIA driver 617.42.
- **Flashbang**: 0.8.8 (Flash Next's DFlash2 0.8.9; Inkling and the 27B's 16 and 32 streams 0.9.0), the engine (`rt/flashbang.exe`) behind the front end (`fe/flashbang-desktop.exe`), as an installed copy
  runs it.
- **Experts** on the GPUs: all of the 35B's 10240 and of Inkling's 3072; of Flash Next's 24576, 15184 with DFlash2, 14626 with MTP and 16815 without
  speculation; of GLM's 12960, 3000 with DFlash2 and 3283 without. The CPU computes the others.

## Settings

Every line: `--gpus 0,1 --kv-format e4m3 --slots 8 --vision 0 --kv-dram-mib 0 --kv-disk-days 0 --preload wait` (8-bit KV cache; no
prompt cache) and `--stats` with a scratch file. The 35B and Flash Next also `--ngram-dram-mib 10987` (the whole n-gram table in RAM).

- The 35B: `--context 131072 --kv-pages 1024 --head-gpu 0 --reserve-mib 640,256` and `--split 11` (MTP 14): the first 11 layers on the
  3090, the others, the head and the drafter on the 4090. This favors one stream with drafts. The automatic split (23 layers on the
  4090, the others, the head and the drafter on the 3090) is faster with 8 streams of DFlash2 (81 tok/s each) and without speculation
  (133, 128, 109 and 83 tok/s at 1, 2, 4 and 8 streams; both with a 160K context).
- Flash Next: `--context 131072 --kv-pages 1024 --head-gpu 0 --split 25 --vram-limit-mib 20288,22464 --reserve-mib 1088,640`, with MTP
  also `--mtp-q8 1 --mtp-head-q4 1`.
- The 27B: `--context 163840`, at 16 and 32 streams (and the 8 they are held against) `--slots 32`.
- Inkling: `--context 163840 --slots 32`. Its KV cache is 16-bit whatever `--kv-format` says.
- GLM: `--context 163840`, without `--kv-format` (its KV cache is 16-bit) or n-gram table.
- Prefill: `--context 163840`, the 35B and the 27B with the automatic split, Flash Next with `--split 22` and the limits above.

The drafters:

- DFlash2: `--dflash 1`, up to 7 drafts a step. Flash Next's is incoai's `Qwen3.8-Flash-Next-DFlash2` (revision `a22a1744`),
  converted by `tool/dflash_pack.py --quant q8_0` (its matrices Q8_0, the selector's codebooks bf16; 725 MiB on the GPU).
- MTP: `--dflash 0`, up to 3 drafts a step, the 27B's default; `--mtp-depth 3` for the 35B and Flash Next.
- DSpark: Inkling's drafter in its packages (Unsloth's Q8_0 GGUF of the original), up to 7 drafts a step.
- No speculation: `--mtp 0 --copy-drafts 0`.

```
flashbang-desktop --no-tray --port 11499 --model <35b-q4 | qfn-q3 | 27b-q4 | ink-q4> -- <the settings above>
python tool/bench_api.py --url http://127.0.0.1:11499 --n <streams> --rounds <rounds> --max-tokens 512
```

## Method

1. Start the front end and wait until the model is ready, then warm up with 4 rounds of 2 requests of 256 tokens (Flash Next 6).
   Flash Next starts with the expert statistics of a machine in use, the 35B and GLM without any.
2. Send N requests at once and wait for all of them; a round is N requests, the next round takes the next N prompts.
3. The requests are `tool/coding_prompts.py`'s (an excerpt of one of the repository's files and a task), about 1.3K prompt tokens
   each (1.6K with Inkling's tokenizer), 512 generated tokens, greedy (`temperature 0`), thinking off, streamed. A random tag leads every round's prompts.
4. A round's rate is the mean of its streams' rates from the last stream's first token to the first full reply's end, a stream that
   ends early counted up to its end; a point is the mean of its rounds. Prompt processing is not in it.

## Every round

Qwen 4 35B A3B Q4:

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 300.6, 310.1, 292.1, 287.7, 320.5, 294.0 | 261.1, 285.1, 282.4, 282.4, 266.3, 276.2 | 123.5, 122.0, 123.8, 120.9 |
| 2 | 202.7, 210.4, 182.0 | 179.2, 188.9, 174.5 | 101.7, 101.6 |
| 4 | 147.5, 133.4 | 145.4, 135.3 | 89.1, 88.3 |
| 8 | 73.4, 72.9 | 82.4, 80.3 | 70.9, 68.3 |

Qwen 3.8 Flash Next Q3:

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 151.4, 144.9, 117.4, 135.0, 111.7, 132.1 | 130.2, 127.9, 101.6, 113.7, 91.8, 104.5 | 69.8, 75.4, 67.1, 66.9, 68.6, 67.6 |
| 2 | 121.5, 107.2, 92.7 | 100.1, 87.0, 81.7 | 65.0, 60.2, 61.6 |
| 4 | 72.7, 61.4 | 61.5, 59.4 | 50.7, 50.0 |
| 8 | 38.8, 36.7 | 39.8, 37.7 | 37.3, 36.1 |

Qwen 3.8 27B Q4:

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 124.1, 103.5, 154.6, 136.3, 125.0, 112.3, 129.2, 114.1, 153.9, 105.4, 121.5, 130.6 | 104.4, 91.0, 121.6, 103.0, 101.0, 101.8 | 44.4, 44.4 |
| 2 | 117.9, 147.3, 118.9, 109.1, 144.7, 115.6 | 87.3, 107.0, 94.5 | 37.1 |
| 4 | 113.5, 112.5 | 89.9, 94.4 | 36.3 |
| 8 | 98.0, 108.8 | 85.1, 91.9 | 34.9 |
| 16 | 66.9, 60.8 | 52.2, 52.4 | 32.7, 32.8 |
| 32 | 28.5, 28.6 | 43.6, 44.3 | 28.8, 28.6 |

8 streams with 32 slots: 98.2, 108.6 (DFlash2), 82.2, 90.6 (MTP), 34.8, 35.1 (no speculation).

Inkling 2 Mini Q4:

| streams | DSpark | no speculation |
|---|---|---|
| 1 | 148.6, 156.7, 205.5, 132.4, 149.1, 168.0 | 98.4, 97.3, 98.1, 98.0, 98.3, 97.6 |
| 2 | 124.3, 116.0, 151.1 | 82.9, 79.6, 83.5 |
| 4 | 88.0, 87.2 | 64.0, 63.7 |
| 8 | 47.4, 48.0 | 45.3, 45.5 |
| 16 | 30.5, 31.4 | 30.0, 29.6 |
| 32 | 17.6, 17.7 | 17.8, 17.9 |

With drafts the rate varies with the prompt: how often the drafts stand.

GLM 5.3 Flash Q2:

| streams | DFlash2 | no speculation | llama.cpp |
|---|---|---|---|
| 1 | 15.4, 13.9 | 14.1, 13.9 | 12.7, 12.8 |
| 2 | 9.7, 9.1 | 10.0, 9.5 | 7.8, 7.8 |
| 4 | 5.3, 5.4 | 5.5, 5.6 | 4.5, 4.5 |
| 8 | 3.1 | 3.3 | - |

Three lines ran further rounds, on prompts the 27B's did not have. They are not in the charts:

| | 1 stream | 2 | 4 |
|---|---|---|---|
| 35B, DFlash2 | 354.1, 304.1, 281.9, 243.5, 271.5, 498.8 | 219.8 | 149.2 |
| 35B, MTP | 291.2, 266.3, 273.6, 244.1, 279.4, 475.0 | 182.7 | 138.8 |
| Flash Next, MTP | 121.0, 93.9, 121.9, 111.1, 111.5, 145.3 | 87.3 | 70.0 |
