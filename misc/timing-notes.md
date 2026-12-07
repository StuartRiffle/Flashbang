# Timing notes: four RTX 5090s, every engine drafting (November 2026)

Flashbang 0.3.0, llama.cpp and vLLM were each run on the same machine: four RTX 5090s, a 128-core EPYC 9754 and
503 GB of DDR5. Every engine had speculative decoding turned on with its model's draft model. Each engine got the same
requests through its OpenAI-compatible API, at 1, 8 and 32 concurrent streams. On one stream of Qwen3.8 Flash Next,
vLLM was fastest at 224 tok/s against Flashbang's 152, because tensor parallelism puts all four GPUs to work on every
token. From 8 streams up Flashbang had the highest throughput. vLLM can't run DeepSeek V4.1 Flash on these GPUs.

Tokens per second. For one stream this is its decode rate; for 8 and 32 streams it is the aggregate rate across all
of them:

| model | quant | engine (drafter) | 1 stream | 8 streams | 32 streams |
|---|---|---|---:|---:|---:|
| Qwen3.8 Flash Next | UD-Q4_K_XL (GGUF) | Flashbang 0.3.0 (the model's MTP layer) | 151.7 | 739 | 1418 |
| | | llama.cpp e8906e6 (ggml-org's MTP GGUF) | 131.2 | 295 | 484 |
| | AWQ INT4 (safetensors) | vLLM 0.34.0 (the checkpoint's MTP layer) | **224.4** | 552 | 893 |
| DeepSeek V4.1 Flash 1017 | UD-IQ3_S (GGUF) | Flashbang 0.3.0 (sirfyyn's DSpark) | 43.4 | 102 | 153 |
| | | llama.cpp e8906e6 (the same DSpark GGUF) | 39.3 | 34 | 57 |

## Software

| engine | version | build |
|---|---|---|
| Flashbang | 0.3.0 (commit `ca5ed96`) | `ARCH="-gencode arch=compute_120,code=sm_120" sh rt/build.sh all`, then `cargo build --release` in `fe/` |
| llama.cpp | master at `e8906e6` | `cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_TESTS=OFF`, then `cmake --build build --target llama-server` |
| vLLM | 0.34.0 | in its own venv: `pip install -U uv`, then `uv pip install vllm --torch-backend=auto` (installed 0.34.0 that day; pin `vllm==0.34.0` to repeat it) |

llama.cpp's web UI was not built (its asset folder was filled with empty placeholder files). It played no part in the
runs.

## Models and files

**Qwen3.8 Flash Next, Q4**

- **llama.cpp's weights:** `unsloth/Qwen3.8-Flash-Next-GGUF`, revision `f5d175de2cf7f720d45d6064019a81fcf056e986`,
  folder `UD-Q4_K_XL`. Four files, `Qwen3.8-Flash-Next-UD-Q4_K_XL-0000{1..4}-of-00004.gguf`.
- **Flashbang's package:** `StuartRiffle/Qwen3.8-Flash-Next-Flashbang`, revision
  `ab4d0bc3363d4569a54fb60649863aaf04ace741`, file `Qwen-3.8-Flash-Next-Q4.flashbang.zip` (113.9 GB). It was built
  from the same Unsloth GGUFs with every weight type kept, so it holds the same weights llama.cpp ran.
- **Flashbang's drafter:** inside the package, `mtp-iq4_nl.gguf`. `tool/mtp_pack.py` made it from the original BF16
  checkpoint's `mtp.*` tensors, with the routed experts in IQ4_NL and everything else in BF16.
- **llama.cpp's drafter:** `ggml-org/Qwen3.8-Flash-Next-GGUF`, revision `a3e717e66206086bffa2be26abbbf22e84e93f36`,
  file `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`.
- **vLLM's weights and drafter:** `cyankiwi/Qwen3.8-Flash-Next-AWQ-INT4`, revision
  `5d89a6dd0c7d081c99424de02b2dcf0262426a59`. vLLM can't load the GGUFs and has no 3-bit format, so this was the
  nearest 4-bit checkpoint it runs. Its MTP layer drafted.

**DeepSeek V4.1 Flash 1017, Q3**

- **llama.cpp's weights:** `unsloth/DeepSeek-V4.1-Flash-1017-GGUF`, revision
  `dfcee0ec8d6b874c6663eca0fc55d90ab32534c8`, folder `UD-IQ3_S`. Eight files,
  `DeepSeek-V4.1-Flash-1017-UD-IQ3_S-0000{1..8}-of-00008.gguf`.
- **Flashbang's package:** `StuartRiffle/DeepSeek-V4.1-Flash-1017-Flashbang`, revision
  `be935f2e1c5e8a9af626647f7104d1eb6688d5b4`, file `DeepSeek-V4.1-Flash-1017-Q3.flashbang.zip` (429.8 GB). It was
  built from the same GGUFs.
- **Drafter for both engines:** `sirfyyn/DeepSeek-V4.1-Flash-1017-DSpark-FLE-GGUF`, revision
  `5f2655ec052aaeafd43b7fd7066133c751fc2586`, file `FLE-DSpark-V4.1-1017-Q2K-Q8.gguf`. Flashbang's package carries
  this same file.
- **vLLM:** not run. DeepSeek V4.1 doesn't run on vLLM on these GPUs: their sparse attention has no sm_120
  kernel for its shapes.

## Command lines

All servers ran with `CUDA_VISIBLE_DEVICES=0,1,2,3`.

**llama.cpp, Qwen Q4**

```
llama-server -m /w/gguf/qfn-q4/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
    --fit on -c 32768 -np 32 -t 96 --numa distribute --port 8090 \
    -md /w/gguf/mtp/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 -ngld 99
```

**llama.cpp, DeepSeek Q3**

```
llama-server -m /w/gguf/dsf-q3/DeepSeek-V4.1-Flash-1017-UD-IQ3_S-00001-of-00008.gguf \
    --fit on -c 32768 -np 32 -t 96 --numa distribute --port 8090 \
    --load-mode none -md /w/gguf/dspark/FLE-DSpark-V4.1-1017-Q2K-Q8.gguf --spec-type draft-dspark -ngld 99 \
    --fit-target 3584
```

With the default fit margin, `--fit` placed the model without measuring the drafter, and the drafter then didn't fit,
so the server failed to start. `--fit-target 3584` leaves 3.5 GB per GPU and lets it load.

With `-c 32768 -np 32` each slot has 1,024 tokens of context, which is plenty for these requests.

**vLLM, Qwen Q4**

```
vllm serve /w/hf/qfn-awq --served-model-name x --tensor-parallel-size 4 --max-num-seqs 32 --max-model-len 8192 \
    --port 8100 --speculative-config '{"method":"mtp","num_speculative_tokens":3}'
```

Everything else was left at vLLM's defaults:

- **GPU memory:** the default utilization, which left 5.24 GiB of KV cache per GPU.
- **Embeddings:** the model's n-gram embedding tables in pinned CPU memory (the log shows `EngramConfig(cpu_offload=True)`).
- **CUDA graphs:** piecewise.

**Flashbang**

These go through the front end. `--model` takes a catalog key, the arguments after `--` go to the engine, and the
packages were in `FLASHBANG_MODEL_PATH=/w/models`.

```
# Qwen Q4, one stream
flashbang-desktop --no-tray --model qfn-q4 -- --gpus 0,1,2,3 --mtp_depth 3
# Qwen Q4, 8 and 32 streams (defaults)
flashbang-desktop --no-tray --model qfn-q4 -- --gpus 0,1,2,3
# DeepSeek Q3, one stream
flashbang-desktop --no-tray --model dsf-q3 -- --gpus 0,1,2,3 --mtp_expert_mib -1
# DeepSeek Q3, 8 and 32 streams (defaults)
flashbang-desktop --no-tray --model dsf-q3 -- --gpus 0,1,2,3
```

- `--mtp_depth 3` chains three MTP drafts a step (the default is 1). Depth 4 gave 131-133 tok/s.
- `--mtp_expert_mib -1` puts all 384 of the drafter's experts on a GPU (4.15 GiB). With the default 1024 MiB, most of
  them run on the CPU and the draft pass costs more than it saves.
- Everything else was at Flashbang's defaults: 32K context, 4 waves, and an automatic DRAM expert cache (138 GiB for
  DeepSeek).
- **Qwen's placement:** layers 0-11, 12-24, 25-36 and 37-47 on the four GPUs, with every expert on them.
- **DeepSeek's placement:** layers 0-7, 8-19, 20-27 and 28-39. 42% of its experts were on the GPUs, covering 82% of
  routings; the rest were in the DRAM cache.

## Benchmark client

`tool/bench_api.py` as of commit `05fe74e` (the current version sends coding requests through chat completions).

```
python tool/bench_api.py --url http://127.0.0.1:<port> --n 8 --max-tokens 64 --label warmup      # once after each server start
python tool/bench_api.py --url http://127.0.0.1:<port> --n <1|8|32> --max-tokens 256 --label <engine>-<model>-n<N>
```

- **Requests:** it sends N concurrent streamed `/v1/completions` requests with `temperature: 0` and `max_tokens`
  256.
- **Prompts:** each one is `Request <i>. Here is a long, rambling story about <topic>.` followed by a blank line,
  using one of 12 topics. That's about 20 prompt tokens.
- **No shared prefix:** the request number leads, so no engine can reuse another request's prompt.
- **Location:** the client ran on the same machine as the servers, over localhost.
- **Scope:** with prompts this short, the test measures decoding, not prompt processing.

