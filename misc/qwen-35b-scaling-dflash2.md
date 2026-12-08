# Qwen 4 35B A3B with DFlash2 drafts: how the scaling chart was measured

The data behind `qwen-35b-scaling-dflash2.png`: single-stream decode speed of the 35B's Q2, Q3 and Q4 packages at
five VRAM footprints, writing code, with the DFlash2 drafter. Measured with Flashbang 0.8.8 on 2026-12-08.

| VRAM | Q2 | Q3 | Q4 |
|---|---|---|---|
| 8 GB | 117.5 | 78.3 | 66.3 |
| 10 GB | 152.0 | 103.5 | 83.7 |
| 12 GB | 201.3 | 125.3 | 99.2 |
| 16 GB | 264.5 | 170.5 | 127.4 |
| 20 GB | 288.0 | 196.9 | 142.7 |

Tokens per second, one run each. `qwen-35b-scaling.png`, the same sweep with MTP drafts at depth 1, is Flashbang 0.8.0's and is
under "The MTP chart".

## Setup

- **Machine**: RTX 4090 (450 W), Ryzen 9 5950X (16 cores), 128 GB DDR4, Windows 10, NVIDIA driver 617.42. The machine's
  RTX 3090 sat idle (`gpus: [0]`). The 4090 also drives the desktop, about 1.7 GB of it in use before every run; that is
  not counted in the footprints.
- **Flashbang**: 0.8.8, the engine (`rt/flashbang.exe`) behind the front end (`fe/flashbang-desktop.exe`), as an installed copy runs it.
- **Packages**: `Qwen-4-35B-A3B-{Q2,Q3,Q4}.flashbang.zip` (unsloth's UD-IQ2_S, UD-Q3_K_XL and UD-Q4_K_XL), with the
  DFlash2 drafter added: RadixArk's `Qwen4-35B-A3B-Dflash2` (revision `cb9d9b21`) converted by
  `tool/dflash_pack.py --quant q8_0` (its matrices Q8_0, the selector's codebooks bf16; 514 MiB on the GPU).
- **Drafting**: `dflash 1`, `mtp_min_p 0.2`, `mtp_depth 0` (auto: up to 7 drafts a step), the 35B's defaults from 0.8.0.

## Method

Each run is a fresh front end with its own settings file and a fresh copy of the same expert statistics (the routing
counts that pick the resident experts), on a private port:

1. Start the front end with `--model 35b-<quant>`, and wait for the engine to load the package and preload every
   expert into DRAM (`expert_preload_all 1`, `preload wait`).
2. Warm up with 3 coding requests of 256 tokens (prompts 100 - 102), so the expert cache, CUDA graphs and allocator are
   in their steady state.
3. Send 6 coding requests one at a time (prompts 0 - 5 of `tool/coding_prompts.py`: a 4000-character excerpt of one
   of the repository's files and a task: unit tests, a port to Rust or TypeScript, an explanation with examples,
   documentation). About 1.2 - 1.4K prompt tokens and 512 generated tokens each; greedy (`temperature 0`), thinking
   off, streamed (`/v1/chat/completions`).
4. A request's rate is (tokens - 1) / (time from its first streamed token to its last), its decode speed without the
   prompt. A run's rate is the mean of its 6 requests. Each batch of requests leads its prompts with a random tag, so
   no run reuses another's cached prefix.
5. The engine's VRAM after the measured requests (Windows' per-process "GPU Process Memory Dedicated Usage" counter, which leaves
   out the desktop's own use).

The drafter does best on code (its drafts stand more often), so this is the workload the chart shows. Prose is
slower (below).

## Settings per footprint

A footprint's `vram_limit_mib` is its size less 910 MiB: what the engine allocates beyond its limit (the CUDA context,
CUDA graphs). Every run's engine stayed 13 - 67 MiB under its footprint. Smaller footprints give up vision, context
and slots for resident experts; the KV cache's pages (`kv_pages`) follow the context.

| VRAM | `vram_limit_mib` | `context` | `slots` | `vision` | `mtp_chain_streams` | KV cache |
|---|---|---|---|---|---|---|
| 8 GB | 7282 | 16384 | 4 | 0 | 1 | 128 pages (16K tokens), 422 MiB |
| 10 GB | 9330 | 32768 | 4 | 0 | 1 | 256 pages (32K tokens) |
| 12 GB | 11378 | 32768 | 8 | 0 | 1 | 256 pages (32K tokens) |
| 16 GB | 15474 | 65536 | 8 | 1 | 1 | 512 pages (64K tokens) |
| 20 GB | 19570 | 131072 | 16 | 1 | auto (4) | 1024 pages (128K tokens), 3375 MiB |

The rest of the settings file, the same in every run (`vram_limit_mib` and `slots` in the model's `35b:` section):

```yaml
gpus: [0]
residual_format: bf16
kv_format: bf16
expert_preload_all: 1
expert_dram_mib: 65536
ngram_dram_mib: 10987
preload: wait
kv_dram_mib: 16384
dflash: 1
mtp_min_p: 0.2
```

`waves` stayed at the default.

## Every run

| VRAM | quant | tok/s | engine MiB | experts resident |
|---|---|---|---|---|
| 8 GB | Q2 | 117.5 | 8151 | 3004 |
| 8 GB | Q3 | 78.3 | 8177 | 1616 |
| 8 GB | Q4 | 66.3 | 8177 | 1136 |
| 10 GB | Q2 | 152.0 | 10199 | 4520 |
| 10 GB | Q3 | 103.5 | 10225 | 2701 |
| 10 GB | Q4 | 83.7 | 10225 | 1957 |
| 12 GB | Q2 | 201.3 | 12247 | 6141 |
| 12 GB | Q3 | 125.3 | 12275 | 3858 |
| 12 GB | Q4 | 99.2 | 12273 | 2838 |
| 16 GB | Q2 | 264.5 | 16343 | 8248 |
| 16 GB | Q3 | 170.5 | 16371 | 5346 |
| 16 GB | Q4 | 127.4 | 16371 | 3964 |
| 20 GB | Q2 | 288.0 | 20413 | 9666 |
| 20 GB | Q3 | 196.9 | 20467 | 6356 |
| 20 GB | Q4 | 142.7 | 20467 | 4723 |

Experts resident: of the 35B's 10240 (40 layers of 256), those on the GPU; the rest run on the CPU from DRAM.

Everything from here on was measured with Flashbang 0.8.0 on 2026-12-05.

## DFlash2 and MTP, 0.8.0

`vram_limit_mib` was the footprint less 780 MiB. DFlash2 at `mtp_min_p 0.2` twice, once at 0.3, and MTP drafts (the model's nextn layer) at
depth 1 and depth 2 with the same settings (`dflash 0`; depth 2 with `vram_limit_mib` 200 MiB lower, the cost of its
draft vocabulary). Tok/s; MiB: the GPU's memory in use.

| VRAM | quant | DFlash2 run 1 | run 2 | mean | MiB | experts resident | min_p 0.3 | MTP depth 1 | MiB | MTP depth 2 | MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 8 GB | Q2 | 122.3 | 125.4 | **123.8** | 8147 | 3126 | 127.2 | 96.4 | 8197 | 90.8 | 8165 |
| 8 GB | Q3 | 83.5 | 85.2 | **84.3** | 8149 | 1703 | 83.7 | 70.0 | 8194 | 64.4 | 8162 |
| 8 GB | Q4 | 67.5 | 67.9 | **67.7** | 8154 | 1201 | 68.7 | 59.6 | 8198 | 53.8 | 8166 |
| 10 GB | Q2 | 157.1 | 158.6 | **157.8** | 10198 | 4641 | 149.5 | 112.6 | 10246 | 112.7 | 10211 |
| 10 GB | Q3 | 113.4 | 106.4 | **109.9** | 10197 | 2787 | 108.7 | 85.0 | 10249 | 82.6 | 10216 |
| 10 GB | Q4 | 86.5 | 84.2 | **85.3** | 10201 | 2024 | 82.3 | 72.1 | 10238 | 65.3 | 10215 |
| 12 GB | Q2 | 187.1 | 179.3 | **183.2** | 12243 | 6263 | 186.2 | 135.5 | 12311 | 135.1 | 12384 |
| 12 GB | Q3 | 129.5 | 124.0 | **126.8** | 12246 | 3944 | 131.4 | 95.9 | 12495 | 96.6 | 12388 |
| 12 GB | Q4 | 99.0 | 96.6 | **97.8** | 12246 | 2904 | 97.9 | 79.6 | 12313 | 80.7 | 12386 |
| 16 GB | Q2 | 250.2 | 227.8 | **239.0** | 16347 | 8371 | 231.1 | 155.6 | 16408 | 162.4 | 16479 |
| 16 GB | Q3 | 162.7 | 154.9 | **158.8** | 16345 | 5432 | 159.7 | 113.8 | 16410 | 111.5 | 16487 |
| 16 GB | Q4 | 123.7 | 122.2 | **123.0** | 16344 | 4030 | 125.9 | 95.5 | 16409 | 96.4 | 16483 |
| 20 GB | Q2 | 266.2 | 251.4 | **258.8** | 20398 | 9786 | 256.0 | 197.1 | 20074 | 176.0 | 20550 |
| 20 GB | Q3 | 177.7 | 183.2 | **180.4** | 20438 | 6442 | 183.6 | 130.1 | 20504 | 128.8 | 20573 |
| 20 GB | Q4 | 141.5 | 137.3 | **139.4** | 20442 | 4787 | 142.4 | 107.1 | 20503 | 107.0 | 20574 |

Experts resident: of the 35B's 10240 (40 layers of 256), those on the GPU; the rest run on the CPU from DRAM. The
drafter's 514 MiB comes out of the expert cache, so DFlash2 runs hold a few hundred fewer than MTP depth 1 (Q2 at 20 GB:
9786 against all 10240).

- DFlash2 was faster than the better MTP depth in all 15 cells, by 13% (8 GB Q4) to 47% (16 GB Q2).
- Most MTP runs used a little more than their footprint, up to 207 MiB (12 GB Q3 at depth 1), as did every depth-2
  run from 12 GB up (about 100 MiB); with depth 1's limits lowered 50 MiB to fit, they ran within 5% (the MTP chart,
  below).
- Run to run, a cell varied by up to 10% (16 GB Q2: 250.2 and 227.8), about 4% typically. The same prompt's rate
  varies more (up to 15%): each run's tag changes the prompt slightly, so the output and its drafts change too.
- Three second runs (16 GB Q4, 20 GB Q3 and Q4) first ran while the disk was full and their KV snapshots failed to
  save, and one (20 GB Q2) failed to start for the same reason; all four were run again, and the table has the reruns
  (the first three were within 1%, 1% and 9% of them).

## The MTP chart

`qwen-35b-scaling.png` is the same sweep at the defaults, MTP drafts at depth 1 (`dflash 0`), with `vram_limit_mib`
50 MiB lower than the DFlash2 runs' (footprint − 830 MiB) so that every run fits its footprint, twice per cell (the
chart: their mean). MiB: the most either run's engine held (Windows' per-process "GPU Process Memory Dedicated Usage"
counter, which leaves out the desktop's own use).

| VRAM | quant | `vram_limit_mib` | run 1 | run 2 | mean | engine MiB | experts resident | DFlash2 / MTP |
|---|---|---|---|---|---|---|---|---|
| 8 GB | Q2 | 7362 | 91.8 | 92.9 | **92.3** | 8149 | 3233 | 1.34 |
| 8 GB | Q3 | 7362 | 65.8 | 70.7 | **68.2** | 8149 | 1762 | 1.24 |
| 8 GB | Q4 | 7362 | 59.5 | 60.8 | **60.1** | 8149 | 1196 | 1.13 |
| 10 GB | Q2 | 9410 | 114.4 | 109.3 | **111.8** | 10197 | 4718 | 1.41 |
| 10 GB | Q3 | 9410 | 85.4 | 81.4 | **83.4** | 10199 | 2824 | 1.32 |
| 10 GB | Q4 | 9410 | 69.8 | 69.7 | **69.8** | 10199 | 2003 | 1.22 |
| 12 GB | Q2 | 11458 | 132.1 | 130.6 | **131.3** | 12265 | 6383 | 1.40 |
| 12 GB | Q3 | 11458 | 94.6 | 96.3 | **95.4** | 12265 | 4011 | 1.33 |
| 12 GB | Q4 | 11458 | 82.4 | 82.7 | **82.6** | 12265 | 2906 | 1.18 |
| 16 GB | Q2 | 15554 | 157.0 | 157.4 | **157.2** | 16361 | 8430 | 1.52 |
| 16 GB | Q3 | 15554 | 115.5 | 114.2 | **114.8** | 16361 | 5455 | 1.38 |
| 16 GB | Q4 | 15554 | 93.2 | 97.0 | **95.1** | 16361 | 4000 | 1.29 |
| 20 GB | Q2 | 19650 | 196.7 | 195.7 | **196.2** | 20075 | 10240 | 1.32 |
| 20 GB | Q3 | 19650 | 127.0 | 130.8 | **128.9** | 20457 | 6781 | 1.40 |
| 20 GB | Q4 | 19650 | 105.8 | 108.4 | **107.1** | 20457 | 4991 | 1.30 |

These are within 5% of the MTP depth 1 runs above (8 GB Q2 the most: 96.4 there), so the 50 MiB they gave up cost
little. The last column is the DFlash2 mean above over this one: greedy code, where DFlash2 is strongest; with
thinking on and sampling, MTP is the faster (below).

## Other settings tried

| | tok/s | against |
|---|---|---|
| `mtp_min_p 0.1` (10 GB Q2) | 151.7 | 0.2: 157.1, 158.6, 163.9, 164.7 |
| `mtp_min_p 0.5` (10 GB Q2; the engine's default) | 151.5 | |
| `mtp_depth 4` (8 GB Q4) | 70.3 | 7: 67.7 |
| `mtp_depth 4` (12 GB Q3) | 124.3 | 7: 126.8 |
| `mtp_depth 4` (20 GB Q2) | 249.2 | 7: 258.8 |
| `waves 1` (10 GB Q2) | 162.1 | 2: 157.1 - 164.7 |

Depth 4 keeps fewer state buffers (more resident experts: 10154 against 9786 at 20 GB Q2) but drafts less; neither
setting helped beyond the noise.

## Prose

The same engine's `--mode bench` (no front end), Q2 on the 4090 alone with all experts resident, one stream, 6 short
stories of 512 tokens each (greedy), tok/s:

| drafts | tok/s | drafts made | stood |
|---|---|---|---|
| MTP depth 1 | 186.9 | 1946 | 62.0% |
| MTP depth 2 | 180.1 | 2324 | 55.2% |
| DFlash2, `mtp_min_p 0.1` | 173.9 | 2419 | 54.1% |
| DFlash2, `mtp_min_p 0.2` | 174.2 | 2151 | 59.8% |
| DFlash2, `mtp_min_p 0.3` | 163.9 | 1600 | 69.5% |
| DFlash2, `mtp_min_p 0.5` | 154.4 | 1187 | 79.5% |

The drafter costs about 1.1 ms a step (Nsight Systems: its lm head's candidates 0.38 ms, the block attention 26 us a
layer), more than MTP's layer, and on prose its longer blocks don't stand often enough to pay for that.

## Thinking on

The chart's requests are greedy with thinking off. With thinking on (`reasoning_effort high`) and the model card's
sampling for it (temperature 1.0, top-p 0.95, top-k 20), as an agent's requests would run by default, MTP depth 1 was
faster. The same front-end runs as above, 6 coding prompts of up to 4096 tokens (the server's thinking budget left the
last 1000 for the answer, so about three quarters of the tokens are thinking), one run each, tok/s:

| cell | DFlash2: all | thinking | answer | MTP depth 1: all | thinking | answer |
|---|---|---|---|---|---|---|
| 8 GB Q4 | 54.2 | 52.7 | 58.3 | **56.1** | 55.6 | 56.9 |
| 12 GB Q3 | 87.4 | 82.6 | 98.0 | **94.5** | 94.3 | 95.0 |
| 20 GB Q2 | 137.0 | 123.4 | 202.6 | **169.7** | 166.1 | 181.2 |

Under sampling a draft stands only as often as the model would sample it, which costs a block of 7 more than a single
draft: DFlash2 kept its lead only on the answers (code), and a smaller one than greedy (20 GB Q2: 12% against 31%).
These runs shared the 4090 with desktop use, so they are noisier than the overnight table.

## The drafter against a reference

`tool/dflash_ref.py` (a numpy implementation of the drafter) over the engine's dump of one greedy coding request (Q2,
128 blocks): the engine's drafts were the reference's up to the first difference in 99% of blocks for the first draft
and 88% for all seven, with their probabilities 0.008 apart on average. The sequence kept 3.7 of each block's 7 drafts,
both with the packages' Q8_0 weights and with RadixArk's bf16 weights.
