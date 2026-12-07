# Qwen 3.8 Flash Next Q3 on one RTX 3090: how the chart was measured

The data behind `qwen-3.8-flash-next-q3-3090.png`: decode speed per stream of Flash Next's Q3 package with 1 to 8 concurrent
streams and a 160K context, on one RTX 3090 at 300 W, with the model's MTP layer and without speculation. There is no DFlash2
drafter in its package. Measured with Flashbang 0.8.5 on 2026-12-07.

| streams | MTP | no speculation |
|---|---|---|
| 1 | 50.8 | 44.2 |
| 2 | 37.6 | 31.4 |
| 4 | 28.2 | 26.6 |
| 8 | 19.4 | 20.0 |

Tokens per second, per stream, while every stream decodes, writing prose. Code is slower: see below.

## Setup

- **Machine**: RTX 3090 (24 GB, power limit 300 W, no display attached, PCIe 4.0 x8), Ryzen 9 5950X, 128 GB DDR4, Windows 10,
  NVIDIA driver 617.42. The machine's RTX 4090 ran the desktop and nothing else (`gpus 1`).
- **Flashbang**: 0.8.5, the engine (`rt/flashbang.exe`) behind the front end (`fe/flashbang-desktop.exe`), as an installed copy
  runs it.
- **Package**: `Qwen-3.8-Flash-Next-Q3.flashbang.zip` (ISTA-DASLab's GSQ-RCO IQ3_S).
- **VRAM** in use, of 24576 MiB: 23258 with MTP, 23222 without speculation. The KV cache takes 3142.
- **Experts** on the GPU, of 24576: 5492 with MTP, 6925 without speculation. The others stay in RAM (36 GiB with MTP) and the
  CPU computes them, so these timings depend on the CPU and RAM as well as the GPU. Over a run this share of the routings went
  to experts on the GPU: prose 88% with MTP and 93% without, code 76% and 82%.

## Settings

Every line: `--gpus 1 --context 163840 --kv-format e4m3 --slots 8 --vision 0 --kv-dram-mib 0 --kv-disk-days 0 --preload wait`
(8-bit KV cache; no prompt cache, so no run reuses another's) and `--stats` with a scratch file. Two waves, the default here.

- MTP: the defaults, 1 draft a step, or up to 7 copied from the context.
- No speculation: `--mtp 0 --copy-drafts 0`.

```
flashbang-desktop --no-tray --port 11499 --model qfn-q3 -- <the settings above>
python tool/bench_api.py --url http://127.0.0.1:11499 --n <streams> --rounds <rounds> --max-tokens 512 [--prose]
```

## Method

1. Start the front end with the expert statistics of the installer (`installer/expert-stats.bin`), as a new install does, and
   wait until the model is ready, then warm up with 10 rounds of 2 requests of 256 tokens, in which the engine moves the
   experts in use to the GPU.
2. Send N requests at once and wait for all of them; a round is N requests, the next round takes the next N prompts.
3. Code is `tool/coding_prompts.py`'s requests (an excerpt of one of the repository's files and a task: unit tests, a port,
   an explanation, documentation), about 1.3K prompt tokens each; prose its stories, about 60 prompt tokens. 512 generated
   tokens, greedy (`temperature 0`), thinking off, streamed. A random tag leads every round's prompts.
4. A round's rate is the mean of its streams' rates from the last stream's first token to the first full reply's end, a
   stream that ends early counted up to its end; a point is the mean of its rounds. Prompt processing is not in it.

## Every round

| streams | MTP | no speculation |
|---|---|---|
| 1 | 50.1, 50.6, 52.1, 50.7, 49.3, 51.9 | 45.1, 43.6, 44.8, 44.5, 43.6, 43.9 |
| 2 | 37.7, 37.2, 37.2, 38.3 | 30.8, 31.9, 31.3, 31.7 |
| 4 | 28.0, 28.9, 27.8 | 27.0, 26.4, 26.4 |
| 8 | 19.1, 19.4, 19.7 | 20.1, 20.0, 19.9 |

## Both kinds of text

The same settings, tok/s per stream, the chart's in bold:

| streams | prose, MTP | prose, none | code, MTP | code, none |
|---|---|---|---|---|
| 1 | **50.8** | **44.2** | 44.4 | 33.2 |
| 2 | **37.6** | **31.4** | 32.1 | 24.5 |
| 4 | **28.2** | **26.6** | 22.6 | 19.1 |
| 8 | **19.4** | **20.0** | 13.1 | 13.1 |

Fewer of code's routings find their expert on the GPU, so the CPU computes more, and a round's rate varies more with its
prompts (38 to 51 tok/s for one stream with MTP).

## Other settings

More MTP drafts a step and one wave, tok/s per stream:

| streams | prose, `--mtp-depth 2` | prose, `--mtp-depth 3` | code, `--mtp-depth 3` | prose, `--waves 1` |
|---|---|---|---|---|
| 1 | 47.2 | 47.7 | 46.4 | 52.7 |
| 2 | 35.6 | 34.8 | 33.5 | 38.4 |
| 4 | 25.1 | 24.4 | 20.6 | 25.7 |
| 8 | 17.3 | 17.4 | 11.7 | 15.2 |

Deeper drafts cost resident experts (4680 fit) and are slower on prose. One wave is about even with the default two at 1 and
2 streams and slower at 4 and 8, where the second fills the GPU's gaps while the CPU computes experts.
