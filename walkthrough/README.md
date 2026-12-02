# Tuning walkthrough: QFN on a 4090 and a 3090

One machine, one model, and a configuration with three things wrong with it, found with the dashboard and fixed
in its settings. [TUNING.md](../TUNING.md) lists the tools; this shows them in use.

- **Machine**: RTX 4090 (it also drives the desktop), RTX 3090 (power-capped at 280 W), Ryzen 9 5950X (16 cores),
  128 GB of DDR4, NVMe.
- **Model**: Qwen3.8 Flash Next Q3. Its 47 GiB of experts don't fit on two 24 GB cards, so part of every step runs
  on the CPU.
- **Measurement**: the dashboard's **Speed test** (the button at the bottom of the status panel): one stream, then
  one stream per slot (32 here), greedy, the same prompts every time. The tables below are the second of two speed
  tests after a start (the first lets the expert cache adapt to the prompts), averaged over two starts, with no
  dashboard open: drawing the timeline costs CPU and GPU time.

## The starting point

```yaml
workers: 24
context: 262144          # the model's native context
residual_format: bf16
ngram_dram_mib: 1024
kv_dram_mib: 16384
qfn:
  split: [20]            # once the fastest for a single stream
  vram_limit_mib: [20288, 22464]
  reserve_mib: [1088, 640]
```

Nothing here is unreasonable on its own: the model's full context, the default 16 GiB DRAM cache for experts, a
layer split that won a single-stream sweep once. The speed test says **83 tok/s** for one stream and **422 tok/s**
for 32.

## 1. Under load

![32 streams with the starting configuration](img/load-before.gif)

32 streams, the timeline at 200 ms. From the top:

- **waves A–D** are at 100%: every wave always has a step in flight, so nothing waits for the scheduler.
- **GPU1 compute** (the 3090) is busy 98% of the window, and the status panel has it at its 280 W limit.
  **GPU0 compute** (the 4090) is busy about half the time. The percentages left of each row are its busy share of
  the visible window.
- **experts misses** and the **CPU** rows (collapsed to thin bars; click a group's name to open it): 3000 misses a
  second at a 98% hit rate, and the CPU workers keep up.
- **KV page table**: 2048 pages reserved, about 100 in use.

A step runs GPU0's layers, then GPU1's, so the GPUs form a pipeline that moves at the pace of its slower stage. With
layers 0–19 on the 4090 and 20–47, the lm head and the MTP layer on the 3090, the slower card has the larger half.
**Snapshot** (top right) writes the last second to `snap\snap-<time>.csv`, and `tool\trace.py` puts numbers on it:

```
python tool\trace.py summary snap\snap-<time>.csv
  gpu0.compute    38%
  gpu1.compute    84%
```

## 2. One stream, one step

The same engine with one stream. Timeline at 50 ms, scrolled in to about 25, **snap to wave** (the left edge
follows the start of a step), **full width**, then pause (space or double-click):

![One decoding step with the starting configuration](img/step-before.png)

A decoding step from left to right: the conductor plans it; IO workers fetch the token's n-gram rows (the orange
ticks at the left of the IO rows); GPU0 runs layers 0–19; the residual crosses to GPU1, which runs 20–47, the lm head
(yellow) and the MTP draft (red); the CPU samples, and the next step begins. About 18 ms for one token and, most of
the time, a kept draft.

Each red mark is a batch of misses: experts a layer routed to that its GPU doesn't hold. The CPU workers compute
them (the orange ticks in the CPU rows) while the layer's combine waits. Most come back within about 0.1 ms. The
pair at +1.9 ms took 1.5 ms. At 10 ms, with the CPU and IO groups opened, another one of those:

![A miss read from disk, 10 ms window](img/closeup-before.png)

Hovering a span shows what it is: `load 9` on IO worker 22 is layer 9's expert being read from the model file,
1.17 ms of it. The experts not on a GPU take 25 GiB here and the DRAM cache holds 16, so some misses go to disk, and
GPU0 waits for the drive.

`trace.py layers --decode` adds up those waits: the GPU's idle time before each layer's combine, averaged per
layer. Over a one-stream snapshot they come to 3.6 ms of an 18.3 ms step, almost all of it on GPU0.

So: under load, the 3090 sets the pace; for one stream, GPU0 waits on CPU experts, some of them coming from disk.

## 3. Changes

### 3.1 Move layers to the 4090

`split` (Settings, GPUs, Layer split; it takes effect when the engine restarts) is the first layer of GPU1. The
automatic split (Auto) would give the 4090 28 layers, from a GEMV benchmark at startup that counts the head as one
and a half layers. Try two more: `split 30` (section 5 sweeps the others).

| | 1 stream | 32 streams |
|---|---|---|
| starting point | 83 | 422 |
| split 30 | 72 | 485 |

15% faster under load, far less than GPU0's idle time promised, and 13% slower for one stream. Under load:

![32 streams after moving the split](img/load-split.png)

The GPUs are no longer the limit. Misses doubled to 6100 a second, the CPU rows are dense, and the waves sit idle a
third of the time waiting for them. One stream:

![One step after moving the split](img/step-split.png)

GPU0's layers now take 18 ms, most of it waiting between layers, and there are more reads from disk. The Memory page
shows why. Before and after the split:

![Memory before](img/memory-before.png)

![Memory after moving the split](img/memory-split.png)

A GPU holds the KV pages of its own attention layers, so the layers that moved to the 4090 brought their share of
the 256K context's pages with them (3.3 GiB became 4.7). What VRAM is left goes to experts: 9.4 GiB for 30 layers,
against 12.0 for 20 before. The bottleneck moved from the 3090 to the 4090's expert cache.

### 3.2 A context the work needs

`context` reserves enough KV pages for one sequence of that length: 2048 pages for 262144 tokens, 8.5 GiB across the
two GPUs, while the 32 streams here use about 130. At 131072 tokens (Memory, Context tokens; restart) the
reservation halves, and the expert caches grow by 4.5 GiB:

| | 1 stream | 32 streams |
|---|---|---|
| split 30 | 72 | 485 |
| + context 131072 | 85 | 577 |

### 3.3 Experts in RAM

The disk reads are left. The System RAM bar in the first Memory picture: a 16 GiB expert DRAM cache with 72 GiB of
RAM free. Memory, Experts in DRAM, **Preload all** (`expert_preload_all`; restart) loads all 47 GiB of experts into
RAM at startup, about 10 s from this drive, so a miss never waits for the drive.

![Memory configuration before and after](img/memory-config.png)

| | 1 stream | 32 streams |
|---|---|---|
| + context 131072 | 85 | 577 |
| + preload all | 89 | 600 |

On a machine without the RAM to preload them all, give `expert_dram_mib` room for at least the experts the GPUs
don't hold (25 GiB at the starting point; TUNING.md 2.1).

## 4. Measure again

The new configuration differs in three lines:

```yaml
context: 131072
expert_preload_all: 1
qfn:
  split: [30]
```

![32 streams after the changes](img/load-after.gif)

![One step after the changes](img/step-after.png)

![Memory after the changes](img/memory-after.png)

![The speed test before and after](img/speed.png)

(The speed test above ran with the dashboard open, on the Memory page; the table's numbers are without it.)

| | 1 stream | 32 streams | GPU0 busy | GPU1 busy | GPU wait for CPU, one stream | expert reads from disk |
|---|---|---|---|---|---|---|
| starting point | 83 | 422 | 38% | 84% | 3.6 of 18.3 ms | 10,024 |
| split 30 | 72 | 485 | 65% | 61% | 6.7 of 23.3 ms | 10,167 |
| + context 131072 | 85 | 577 | 84% | 84% | 4.0 of 18.9 ms | 4,502 |
| + preload all | 89 | 600 | 85% | 88% | 3.0 of 17.5 ms | 0 |

GPU busy: one second of 32 streams (`trace.py summary`). GPU wait: summed over the layers of a one-stream step
(`trace.py layers --decode`). Disk reads: `xreads` in the stats at the end of a run (two speed tests and the
snapshots).

32 streams went from 422 to 600 tok/s (+42%), and one stream from 83 to 89 (+7%). Under load both GPUs now work
most of the time; for one stream the step is shorter, though GPU0 still waits 3.0 ms of it for the CPU.

## 5. Single stream or many

With the memory settled, a sweep of the split (20, 28 and 32 from one start each):

| split | 1 stream | 32 streams | GPU0 busy | GPU1 busy | GPU wait for CPU, one stream |
|---|---|---|---|---|---|
| 20 | 97 | 429 | 38% | 90% | 2.1 of 17.3 ms |
| 24 | 97 | 494 | 52% | 89% | 1.8 of 16.6 ms |
| 28 | 91 | 587 | 75% | 91% | 2.5 of 16.8 ms |
| 30 | 89 | 600 | 85% | 88% | 3.0 of 17.5 ms |
| 32 | 81 | 553 | 83% | 69% | 4.0 of 20.5 ms |

The best split under load is not the best for one stream. Under load the GPUs' speed decides, and 30 evens them out.
For one stream what counts is the share of routings whose experts are resident. Each GPU caches only its own layers'
experts, and the 4090 has less room for them (it drives the display and holds the vision encoder), so the more layers
it takes, the thinner they are spread: the startup line's estimate falls from 88% of routings at split 24 to 75% at
30, and a stream waits longer for the CPU.

Note the first row: at the starting split, the two memory changes alone take one stream from 83 to 97 tok/s. A
machine that mostly serves one chat at a time wants 24 (97 and 494 tok/s, both 17% over the start); one serving
agents or a team, 30; 28 gives up little either way. `split` is saved in the model's own section of the settings, so
the choice doesn't follow you to other models (RUNTIME.md 10).

The KV format is the other lever left. `kv_format e4m3` (FP8 elements without scales; check the goldens before
trusting it, TUNING.md 1) halves the pages again, and the expert caches take the 2 GiB:

| | 1 stream | 32 streams |
|---|---|---|
| split 30 | 89 | 600 |
| split 30, `kv_format e4m3` | 91 | 628 |

## What else the timeline shows

Not every gap is worth chasing:

- **n-gram rows**: QFN's n-gram branch joins at layer 1, so GPU0 can't start layer 1's `engram` job until the IO
  workers have read the token's rows. Zoom in on a step's start (5 ms here) and sometimes it waits:

  ![Layer 1 waiting for its n-gram rows](img/ngram.png)

  In a one-stream snapshot of the final configuration that happened in 7 of 53 steps, for at most 83 µs of a 17.5 ms
  step. More of the 27 GiB table in RAM (`ngram_dram_mib`) would shorten the reads, but not by enough to matter.
- **`direct_io`**: turning it off (reads through the OS file cache) changed nothing measurable here.
- **promotions** (the blue marks under the misses): the expert cache swapping hot experts in while it serves. That's
  why the speed test's second run after a start is faster than its first (83 tok/s for one stream at the starting
  point, against 71), and why measurements need the same warm-up.

## On another machine

1. Under load, compare the GPU rows' busy shares. Move layers away from the busy one (`split`) and sweep a few
   values at one stream and at many.
2. With one stream, snap and pause. Gaps in a GPU row after red marks are layers waiting for the CPU. Gray `load`
   spans in the IO rows inside those gaps are experts coming from disk: more RAM for experts
   (`expert_dram_mib`, or `expert_preload_all`).
3. On the Memory page, VRAM held for something the work doesn't use (KV pages for a context nobody sends,
   slots nobody fills) is VRAM the expert cache could have.
4. Measure with the speed test after a warm-up, with the dashboard closed or on another page, and change one thing
   at a time.
