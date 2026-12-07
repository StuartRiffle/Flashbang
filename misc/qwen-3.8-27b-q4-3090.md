# Qwen 3.8 27B Q4 on one RTX 3090: how the chart was measured

The data behind `qwen-3.8-27b-q4-3090.png`: decode speed per stream of the 27B's Q4 package with 1 to 8 concurrent
streams and a 160K context, on one RTX 3090 at 300 W, writing code with the DFlash2 drafter and prose with the model's MTP
layer. Measured on 2026-12-06.

| streams | code (DFlash2) | prose (MTP) |
|---|---|---|
| 1 | 73.3 | 54.0 |
| 2 | 60.1 | 39.0 |
| 4 | 50.2 | 32.9 |
| 8 | 35.9 | 30.0 |

Tokens per second, per stream, while every stream decodes.

## Setup

- **Machine**: RTX 3090 (24 GB, power limit 300 W, no display attached, PCIe 4.0 x8), Ryzen 9 5950X, 128 GB DDR4, Windows 10,
  NVIDIA driver 617.42. The machine's RTX 4090 ran the desktop and nothing else (`gpus 1`).
- **Flashbang**: the code of 0.8.4 before its release, the engine (`rt/flashbang.exe`) behind the front end
  (`fe/flashbang-desktop.exe`), as an installed copy runs it.
- **Package**: `Qwen-3.8-27B-Q4.flashbang.zip` (lmstudio-community's Q4_K_M) with the DFlash2 drafter: z-lab's
  `Qwen3.8-27B-DFlash2` (revision `50307d4c`), its matrices as in z-lab's Q4_K_M GGUF, 1.25 GiB on the GPU.
- **VRAM**: 23430 of 24576 MiB in use with DFlash2: weights 14.98 GiB, the KV cache 5.0 GiB, the drafter 1.25 GiB, and for each
  of the 8 slots 77.6 MiB of recurrent state, a 45 MiB context ring and 27 MiB of undo log. A 256K context does not fit.

## Settings

Both lines: `--gpus 1 --context 163840 --kv-format e4m3 --slots 8 --vision 0 --reserve-mib 300 --kv-dram-mib 0 --kv-disk-days 0`
(8-bit KV cache; no prompt cache, so no run reuses another's). One wave, the default here.

- Code: `--dflash 1 --mtp-min-p 0.1`, up to 7 drafts a step.
- Prose: `--mtp-depth 1`, one draft a step (the default).

```
flashbang-desktop --no-tray --port 11499 --model 27b-q4 -- <the settings above>
python tool/bench_api.py --url http://127.0.0.1:11499 --n <streams> --rounds <rounds> --max-tokens 512 [--prose]
```

## Method

1. Start the front end and wait until the model is ready, then warm up with 2 requests of 200 tokens.
2. Send N requests at once and wait for all of them; a round is N requests, the next round takes the next N prompts. 6 rounds at
   1 stream, 3 at 2, 2 at 4 and 2 at 8.
3. Code is `tool/coding_prompts.py`'s requests (an excerpt of one of the repository's files and a task: unit tests, a port,
   an explanation, documentation), about 1.3K prompt tokens each; prose its stories, about 60 prompt tokens. 512 generated
   tokens, greedy (`temperature 0`), thinking off, streamed. A random tag leads every round's prompts.
4. A round's rate is the tokens of all streams from the last stream's first token to the first full reply's end, over that
   time and the streams; a point is the mean of its rounds. Prompt processing is not in it.

## Every round

| streams | code (DFlash2) | prose (MTP) |
|---|---|---|
| 1 | 64.8, 62.6, 89.4, 70.0, 73.9, 78.7 | 54.0, 53.6, 54.9, 53.8, 53.5, 54.0 |
| 2 | 51.1, 70.7, 58.6 | 38.6, 39.7, 38.7 |
| 4 | 49.6, 50.9 | 32.8, 33.1 |
| 8 | 36.7, 35.2 | 30.0, 30.0 |

Code varies with the prompt (how often the drafts stand), prose hardly at all.

## A second run

Code again with more prompts, the same 16 at every stream count, and a stream that ended early counted only up to its end
(the chart's second round of 8 had such replies, and reads low for it):

| streams | the chart | 16 prompts, `mtp_min_p 0.1` | 16 prompts, `mtp_min_p 0.2` | 16 prompts, `mtp_min_p 0.5` |
|---|---|---|---|---|
| 1 | 73.3 | 75.8 | 79.3 | 74.3 |
| 2 | 60.1 | 63.1 | | |
| 4 | 50.2 | 50.5 | 53.8 | 44.4 |
| 8 | 35.9 | 42.4 | | |

The chart's code line is thus a little low, most at 8 streams. 0.2 is the default with DFlash2 from 0.8.4 on.

## The other drafter

The same settings with the drafters swapped, tok/s per stream:

| streams | code, DFlash2 | code, MTP | prose, MTP | prose, DFlash2 |
|---|---|---|---|---|
| 1 | **73.3** | 55.5 | **54.0** | 50.3 |
| 2 | **60.1** | 40.6 | **39.0** | 37.5 |
| 4 | **50.2** | 33.7 | 32.9 | **37.8** |
| 8 | **35.9** | 26.9 | 30.0 | 29.8 |

## Waves

More than one wave is slower on one GPU that holds the whole model: 32 prose streams without drafts ran at 12.4 tok/s each
with 1 wave, 7.7 with 2 (both 28 slots) and 3.7 with 4 (24 slots, what then fits).
