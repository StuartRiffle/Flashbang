# Qwen 3.8 27B Q4 on one RTX 3090: how the chart was measured

The data behind `qwen-3.8-27b-q4-3090.png`: decode speed per stream of the 27B's Q4 package with 1 to 8 concurrent
streams and a 160K context, on one RTX 3090 at 300 W, with the DFlash2 drafter, with the model's own MTP layer and
without speculation. Measured with Flashbang 0.8.5's engine on 2026-12-06.

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 104.0 | 72.3 | 39.9 |
| 2 | 93.9 | 69.9 | 39.2 |
| 4 | 77.0 | 62.1 | 37.9 |
| 8 | 53.4 | 49.0 | 35.5 |

Tokens per second, per stream, while every stream decodes. DFlash2 wrote code, MTP and no speculation wrote prose, so part
of the distance between the DFlash2 and MTP lines is the text: both drafters on both kinds are below.

## Setup

- **Machine**: RTX 3090 (24 GB, power limit 300 W, no display attached, PCIe 4.0 x8), Ryzen 9 5950X, 128 GB DDR4, Windows 10,
  NVIDIA driver 617.42. The machine's RTX 4090 ran the desktop and nothing else (`gpus 1`).
- **Flashbang**: the engine (`rt/flashbang.exe`) with the code of 0.8.5 before its release, behind 0.8.4's front end
  (`fe/flashbang-desktop.exe`), as an installed copy runs it.
- **Package**: `Qwen-3.8-27B-Q4.flashbang.zip` (lmstudio-community's Q4_K_M) with the DFlash2 drafter: z-lab's
  `Qwen3.8-27B-DFlash2` (revision `50307d4c`), its matrices as in z-lab's Q4_K_M GGUF, 1.25 GiB on the GPU.
- **VRAM** in use, of 24576 MiB: 23334 with DFlash2, 22512 with MTP, 22302 without speculation.

## Settings

Every line: `--gpus 1 --context 163840 --kv-format e4m3 --slots 8 --vision 0 --reserve-mib 300 --kv-dram-mib 0 --kv-disk-days 0`
(8-bit KV cache; no prompt cache, so no run reuses another's). One wave, the default here.

- DFlash2: `--dflash 1`, up to 7 drafts a step.
- MTP: the defaults, up to 3 drafts a step.
- No speculation: `--mtp 0`.

```
flashbang-desktop --no-tray --port 11499 --model 27b-q4 -- <the settings above>
python tool/bench_api.py --url http://127.0.0.1:11499 --n <streams> --rounds <rounds> --max-tokens 512 [--prose]
```

## Method

1. Start the front end and wait until the model is ready, then warm up with 2 requests of 200 tokens.
2. Send N requests at once and wait for all of them; a round is N requests, the next round takes the next N prompts.
3. Code is `tool/coding_prompts.py`'s requests (an excerpt of one of the repository's files and a task: unit tests, a port,
   an explanation, documentation), about 1.3K prompt tokens each; prose its stories, about 60 prompt tokens. 512 generated
   tokens, greedy (`temperature 0`), thinking off, streamed. A random tag leads every round's prompts.
4. A round's rate is the mean of its streams' rates from the last stream's first token to the first full reply's end, a
   stream that ends early counted up to its end; a point is the mean of its rounds. Prompt processing is not in it.

## Every round

| streams | DFlash2 | MTP | no speculation |
|---|---|---|---|
| 1 | 95.5, 95.3, 129.6, 109.5, 100.2, 94.1 | 70.5, 74.7, 71.4, 70.7, 75.3, 71.4 | 39.9, 39.9, 39.8 |
| 2 | 80.0, 109.5, 92.0 | 69.6, 71.5, 68.6 | 39.2, 39.2, 39.2 |
| 4 | 75.5, 77.2, 70.1, 85.1 | 62.1, 63.4, 60.8 | 37.9, 37.9, 37.9 |
| 8 | 51.3, 59.4, 48.6, 54.3 | 49.5, 49.0, 48.6 | 35.6, 35.5, 35.5 |

Code varies with the prompt (how often the drafts stand), prose less, and without drafts nothing does.

## Both drafters on both kinds of text

The same settings, tok/s per stream:

| streams | code, DFlash2 | code, MTP | prose, MTP | prose, DFlash2 |
|---|---|---|---|---|
| 1 | **104.0** | 85.2 | **72.3** | 71.9 |
| 2 | **93.9** | 80.5 | **69.9** | 69.2 |
| 4 | **77.0** | 69.4 | **62.1** | 60.7 |
| 8 | **53.4** | 51.3 | **49.0** | 46.7 |
