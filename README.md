# Flashbang

Flashbang is an LLM inference engine for running large models on a workstation: consumer GPUs plus the CPU. It runs
Qwen3.8 Flash Next (a 125B hybrid MoE with 6B active parameters and a 51B n-gram embedding) with its non-resident
experts on the CPU, dense Qwen hybrids (Qwen3.8 27B, Qwen3.5 9B) on the same machinery, DeepSeek V4.1 Flash 1017
(a 552B MoE with 197B of Engram n-gram tables, larger than RAM and VRAM together: its experts stream through a DRAM
cache), and Inkling 2 Mini (a 26B MoE whose middle 12 layers run three times a token, entirely on the GPUs). It serves an OpenAI-compatible API with images and code completion, and a live dashboard that shows every job
of every step.

- `rt/`: the engine, C++20 and CUDA
- `fe/`: the front end, Rust: HTTP API, tokenizer and chat template, tray app
- `ui/`: the dashboard, plain JS
- `src/`: **fbop**, the CPU GEMM kernels over GGUF quantization formats, per x86 ISA (see `src/README.md`)
- `cuda/`: **fbcu**, the CUDA GEMM kernels over the same formats (see `cuda/README.md`)
- `model/`: one header per supported model

This is research code: simple, measured, and changing.

## Features

- **Engine**: pipeline stages by layer range over 1-4 GPUs, several steps in flight, continuous batching of decode
  tokens and prompt chunks, CUDA graphs, speculative decoding (QFN's MTP layer, DeepSeek's and Inkling's DSpark block
  drafters with verify lengths that follow the measured cost of a row), NUMA-aware CPU expert workers (SSE4.2 through
  AVX-512 VNNI), optional demand upload of experts.
- **Memory**: paged KV cache with timeslicing under load (streams park in host memory at page boundaries), whole-
  state prefix snapshots in DRAM and on disk that share their KV pages (free pages keep theirs in VRAM, so a tool
  loop's next turn copies only the recurrent state), context up to 1M tokens (static YaRN), sparse indexer attention
  for QFN past 2K tokens.
- **API**: `/v1/chat/completions` (streaming, reasoning, images, tool calls), `/v1/completions` (with `suffix` for
  fill-in-the-middle), llama.cpp's `/infill`, `/v1/models`, `/health`.
- **Dashboard**: a timeline of every lane, load, KV page table, live stream consoles, memory budgets, tensor viewer,
  settings, speed test.

Not supported: grammar-constrained output, `logprobs`, `n > 1`, embeddings, video, the Responses and Anthropic
APIs, serving beyond localhost, authentication.

## Models

Three quants of each model (Inkling: four), which the app's Model page (or its status window) downloads from the
Hugging Face Hub:

| model (id) | Q2 | Q3 | Q4 |
|---|---|---|---|
| Qwen3.8 Flash Next (`qfn`) | ISTA-DASLab GSQ-RCO Q2_0, 69 GB | ISTA-DASLab GSQ-RCO IQ3_S, 86 GB | Unsloth UD-Q4_K_XL, 114 GB |
| Qwen3.8 27B (`27b`) | ISTA-DASLab GSQ-RCO IQ2_S, 11 GB | ISTA-DASLab GSQ-RCO IQ3_S, 13 GB | LM Studio Q4_K_M, 18 GB |
| Qwen3.5 9B (`9b`) | Unsloth UD-Q2_K_XL, 5.4 GB | Unsloth Q3_K_M, 5.8 GB | Unsloth Q4_K_M, 6.8 GB |
| DeepSeek V4.1 Flash 1017 (`dsf`) | ISTA-DASLab GSQ-RCO IQ2_XXS, 258 GB | Unsloth UD-IQ3_S, 433 GB | Unsloth UD-Q4_K_XL, 468 GB |
| Inkling 2 Mini (`ink`) | Unsloth UD-Q2_K_XL, 10.3 GB | Unsloth UD-Q3_K_XL, 14.8 GB | Unsloth UD-Q4_K_XL, 18.8 GB |

Inkling's Q8 (Unsloth UD-Q8_K_XL, 24.0 GB: bf16 beside the NVFP4 experts) is its fourth. Its Q4 and Q8 keep the
model's NVFP4 experts as they are (the GPU kernels decode NVFP4 on Ampere and Ada too); Q3 and Q2 requantize part or
most of them. Requantizing Q4's experts to Q4_K would double its KL divergence from Q8 (0.0075 to 0.015 over 8K
tokens; Q8_0 experts: 0.0079, but 58% more bytes) for 3% more decode speed on a 3090 (12% at eight streams). Its
packages carry Unsloth's Q8_0 DSpark drafter (0.5 GB) and the vision encoder.

DeepSeek's packages hold the backbone, an Engram table (Q2: ISTA-DASLab's IQ4_NL; Q3 and Q4: Unsloth's Q6_K, the
UD-IQ3_S one, as the engine does not read UD-Q4_K_XL's own), the vision encoder, sirfyyn's Q2_K DSpark drafter
(5.2 GB), and DeepSeek's own tokenizer and chat template (DSML tool calls).

They are on the Hub at [StuartRiffle/Qwen3.8-Flash-Next-Flashbang](https://huggingface.co/StuartRiffle/Qwen3.8-Flash-Next-Flashbang),
[StuartRiffle/Qwen3.8-27B-Flashbang](https://huggingface.co/StuartRiffle/Qwen3.8-27B-Flashbang),
[StuartRiffle/Qwen3.5-9B-Flashbang](https://huggingface.co/StuartRiffle/Qwen3.5-9B-Flashbang),
[StuartRiffle/DeepSeek-V4.1-Flash-1017-Flashbang](https://huggingface.co/StuartRiffle/DeepSeek-V4.1-Flash-1017-Flashbang) and
[StuartRiffle/Inkling-2-Mini-Flashbang](https://huggingface.co/StuartRiffle/Inkling-2-Mini-Flashbang),
each package with a `.torrent`
whose web seed is the Hub. QFN's Q2 and Q4 are the GGUFs Strata runs, for comparisons. A package is `<stem>-<quant>.flashbang.zip`
(`Qwen-3.8-Flash-Next-Q3.flashbang.zip`), one uncompressed ZIP with the GGUF's tensor bytes as they are, the MTP layer,
the vision encoder, tokenizer, chat template and the base model's license; the engine reads it in place. Select one
with `--model qfn-q3`, or `--model qfn` for an installed quant (Q3, else Q4, else Q2). Build them with (after
building the engine, which draws each tensor's histogram into the package):

```
python -m pip install gguf==0.19.0 PyYAML numpy==2.5.2 Pillow
python tool/model_zip.py qfn-q3 | qfn | all          a recipe, a model's quants, or all; writes models/<package>
python tool/model_publish.py <recipe|model|all> --dir <packages> [--upload]     fe/catalog.json, and the Hub
```

`tool/model_sources.json` pins every source by revision and SHA-256. `aria2c` on PATH speeds up downloads.
Downloads go to `models/.downloads/` and are deleted after the package verifies (`--keep-gguf` keeps them;
`--gguf-dir` reuses local files; `--out` changes the destination). Allow room for the GGUFs and the package.

QFN keeps its non-resident experts and n-gram rows in DRAM caches in front of the package (`expert_dram_mib`,
16 GiB, and `ngram_dram_mib`, 4 GiB, by default); a fast NVMe drive and more RAM both help. The dense models and
Inkling must fit in VRAM (Inkling Q2 - Q4 on one 24 GB GPU, Q8 on two). DeepSeek's defaults (`model/deepseek-v4.1-flash.h`) size its expert cache to the machine
(`expert_dram_mib -1`: what the RAM available at the start allows beside the other caches, keeping an eighth of RAM
and at least 16 GiB free) with an 8 GiB Engram row cache; a full preload falls back to the cache when the experts do
not fit. Developed on a 4090 + 3090 with 128 GB of RAM and the package on NVMe.

## Performance

Four RTX 5090s (32 GB, PCIe 4.0) of a rented machine used by nothing else: two EPYC 7R13 (96 cores), 504 GB of
DDR4, the packages and GGUFs on one NVMe drive. Flashbang 0.2.0 against llama.cpp v1.0.0 on the same GGUFs and vLLM
0.34.0 on the closest checkpoint it runs, the same requests through each server's API (`tool/bench_api.py`: streamed
completions, greedy, 256 tokens each, every prompt its own). One stream: its decode rate; 8 and 32 streams: the
aggregate rate. Tokens per second:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/perf-qfn-dark.svg">
  <img alt="Qwen3.8 Flash Next on four RTX 5090s: Flashbang, llama.cpp and vLLM at 1, 8 and 32 streams" src="img/perf-qfn-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/perf-dsf-dark.svg">
  <img alt="DeepSeek V4.1 Flash 1017 on four RTX 5090s: Flashbang and llama.cpp at 1, 8 and 32 streams" src="img/perf-dsf-light.svg">
</picture>

What each stream gets as more share the machine:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/scaling-qfn-dark.svg">
  <img alt="Qwen3.8 Flash Next on four RTX 5090s: tokens per second per stream at 1, 8 and 32 streams, by engine" src="img/scaling-qfn-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="img/scaling-dsf-dark.svg">
  <img alt="DeepSeek V4.1 Flash 1017 on four RTX 5090s: tokens per second per stream at 1, 8 and 32 streams, by engine" src="img/scaling-dsf-light.svg">
</picture>

| model | quant | engine | 1 stream | 8 streams | 32 streams |
|---|---|---|---:|---:|---:|
| Qwen3.8 Flash Next | Q3 (GSQ-RCO IQ3_S) | Flashbang | 178.0 | 887 | 1551 |
| | | llama.cpp | 99.7 | 284 | 435 |
| | Q4 (UD-Q4_K_XL) | Flashbang | 145.1 | 713 | 1225 |
| | | llama.cpp | 108.9 | 303 | 410 |
| | Q4 (AWQ INT4) | vLLM | 109.5 | 479 | 926 |
| DeepSeek V4.1 Flash 1017 | Q2 (GSQ-RCO IQ2_XXS) | Flashbang | 52.0 | 175 | 335 |
| | | llama.cpp | 37.9 | 101 | 61 |
| | Q3 (UD-IQ3_S) | Flashbang | 29.8 | 99 | 148 |
| | | llama.cpp | 19.5 | 30 | 31 |

- Flashbang ran its defaults, with `--mtp_depth 3` (chained MTP drafts) for one stream of Qwen; DeepSeek with DSpark
  drafting on and the routing statistics of the runs before in place, as an installed app starts from its seed.
  llama.cpp ran `--fit on -c 32768 -np 32 -t 96 --numa distribute` (DeepSeek Q3 with `--load-mode none`), vLLM
  `-tp 4` with its n-gram tables on the CPU; neither drafts.
- vLLM does not load these GGUFs and has nothing between 2 and 4 bits, so it ran Qwen Q4 only, from cyankiwi's AWQ
  INT4 checkpoint. DeepSeek V4.1 does not run on vLLM or SGLang on these GPUs: their sparse attention has no sm_120
  kernel for its shapes ([vllm#56837](https://github.com/vllm-project/vllm/issues/56837)), and the smallest
  checkpoint they load (510 GB) is four times the VRAM.
- Qwen's experts all fit on the GPUs. DeepSeek's Q2 keeps two thirds of its experts on the GPUs (95% of routings)
  and the rest in a 42 GiB DRAM cache; Q3 43% (83% of routings) and 138 GiB. Its layers 20 - 39 read layer 20's
  latents and so share one GPU, which leaves two of the four about 10 GB short of full.
- Agreement of greedy tokens with llama.cpp's (short goldens in test, `--incr 1` and `--batch 5` modes; long, with
  2,300 - 3,900-token prompts): DeepSeek Q2 98.0 / 99.0 / 99.0 %, long 97.4 % (4090 + 3090); Q3 97.5 / 96.5 /
  97.0 %, long 96.4 %; Q4 96.0 / 97.5 / 98.5 %, long 95.3 % (four 4090s). The misses are near-ties of differently
  rounded activations.

## Build

Windows: CUDA 11.2 (nvcc with the VS 2019 host compiler), VS 2022 for the C++20 host code (any edition with the C++
tools; the scripts find them through vswhere), Rust 1.95 (MSVC). Linux: CUDA 12 and g++. Kernels are built for sm_86
with compute_86 PTX (JIT on newer GPUs), so the GPUs must be RTX 30 series or newer.

```
rt\build.bat           the engine: rt\flashbang.exe ("rt\build.bat all" also rebuilds fbcu and the fbop objects)
fe\build.bat           the front end: fe\flashbang-desktop.exe
tool\checks.bat        unit checks, after rt\build.bat; cd fe && cargo test --release for the front end
rt/build.sh            Linux engine; cd fe && cargo build --release for the front end
src\build.bat          fbop.exe, the CPU kernels' standalone verifier and benchmark (src/README.md; Linux: src/build.sh)
```

## Install

`dist\Flashbang-Setup-<version>.exe` (built by `installer\build.bat`, which needs Inno Setup 6) installs Flashbang
for the current user in `%LOCALAPPDATA%\Programs\Flashbang`, without administrator rights, with a Start menu entry
and optionally a start at sign-in. Settings, logs and models live in `%LOCALAPPDATA%\Flashbang` (models anywhere:
Model page, Storage), and updates and uninstalls leave them alone. On its first start the status window suggests the
Qwen3.8 Flash Next quant for the PC, whose expert cache starts from routing statistics the installer ships
(`installer/expert-stats.bin`; DeepSeek's: `installer/expert-stats-dsf.bin`). The app updates itself from the
GitHub repository's releases (`update_repo` in `desktop.json`, `StuartRiffle/Flashbang` by default). To release: raise `version` in `fe/Cargo.toml`, run
`installer\build.bat`, then `gh release create v<version> dist\Flashbang-Setup-<version>.exe`.

## Run

```
start.bat                              the tray app; right-click its icon to load a model
start.bat --model qfn-q3               load a model at startup
fe\flashbang-desktop.exe --no-tray --model 9b -- --context 65536     headless; engine settings after --
```

The UI and API are at `http://127.0.0.1:11434/`: the port is a setting (Settings, Server), which `--port` overrides
for a run. Double-click the tray icon for a status window (throughput, expert cache hits and MTP drafts over the last
10 s; right-click it to keep it on top); its Model button loads or downloads a package, its Dashboard button brings
an open dashboard tab forward or opens one. Logs go to `local/flashbang/` in the data folder (the repository itself
for a checkout, else `%LOCALAPPDATA%\Flashbang`).

Standalone engine modes (unload the tray's model first; `--model <package>` picks the model, TUNING.md has the
details):

```
rt\flashbang.exe --mode test --golden <goldens>                          argmax agreement with reference goldens
rt\flashbang.exe --mode bench --streams 16 --gen 128 --prompts <file>    throughput without the front end
rt\flashbang.exe --mode kbench --op list                                 GPU ops one at a time
```

## Settings

Every engine setting, with its help text, is in `rt/config.h`. They are read from `flashbang.yaml` in the data
folder (written with every default commented out on the first run), overridden by `--<setting> <value>`,
and changed live from the dashboard's Memory and Settings pages, which save back to the file. A model's own values
(its layer split, KV pages, VRAM budgets and the like) go in its section at the end of the file:

```
27b:
  split: [45]
  mtp_streams: 12
```

The front end's own settings are in `desktop.json` in the data folder: the models and KV cache folders (Model page,
Storage), and the port and model alias (Settings, Server).

## Coding clients

Use `http://127.0.0.1:11434/v1` (or the port set in Settings, Server) as an OpenAI-compatible endpoint, any API key,
and a model id from `/v1/models`: the loaded package's name (`Qwen-3.8-Flash-Next-Q3`), or the alias `current`,
which names whichever model is loaded, so a client set up with it keeps working when the model changes (Settings,
Server: another alias, or none). A request's `model` does not select a model: every request goes to the loaded one.
Set the client's context window to the engine's `context` setting and leave room for output. Context overflow is
reported as `context_length_exceeded`. `reasoning_effort` is none, minimal, low, medium, high or xhigh. Qwen and
DeepSeek get their templates' low for none and minimal and xhigh for high, and none disables thinking. Inkling's
template takes them as they are, max too, or a number 0 - 0.99 (0.9 by default); none is effort 0, at which it still
thinks briefly, and so is `enable_thinking: false`. Reasoning shares the output budget, and past the reasoning budget
(Settings, or a request's `reasoning_budget_tokens` as in llama.cpp; Qwen and DeepSeek) the thinking is closed so the
reply still answers. Without `max_tokens` a reply may run to the end of the context, as in llama.cpp.
Clients that only speak the Responses API are not supported.

For long contexts, `--context 262144` uses native positions; beyond that add `--yarn-factor 4 --yarn-original
262144`. Static YaRN also changes short-prompt behavior, so leave it off for ordinary use. Longer contexts reserve
KV memory that would otherwise hold experts or streams.

## Documentation

- `RUNTIME.md`: how the engine works (models, jobs and steps, scheduling, memory, snapshots, kernels, front end)
- `TUNING.md`: measuring, profiling and changing kernels
- `AGENTS.md`: notes for coding agents working on this repository
- `src/README.md`, `cuda/README.md`: the fbop and fbcu kernel libraries

## License

MIT (`LICENSE`). The model packages are not part of this repository: each carries its base model's license.
