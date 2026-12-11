# GLM 5.3 Flash at 4 bits on RTX PRO 6000s: Flashbang, vLLM, SGLang and llama.cpp (December 2026)

Four inference engines on the same rented machine with four RTX PRO 6000 Blackwell cards, 128K context and the model's
routed experts in NVFP4. Each got the same coding requests through its OpenAI-compatible API at 1 to 64 concurrent
streams, once with the DFlash2 drafter in every engine and once with no speculative decoding. vLLM and SGLang are the
fastest at every stream count: they use tensor parallelism, so all four GPUs work on every token. Flashbang and llama.cpp
split the layers over the GPUs instead. Of those two Flashbang is the faster: by 9-11% at one stream, 2.1 to 2.5 times
at 8 and 3.0 to 3.4 times at 64. At 64 streams it reaches 71-80% of vLLM's speed.

On two of the cards, vLLM is ahead up to 16 streams. It can hold about 23 at once, where Flashbang goes on to 128: 919 tok/s
without drafts.

![DFlash2](glm-5.3-flash-q4-4x-rtx-pro-6000-dflash2.png)

![No drafts](glm-5.3-flash-q4-4x-rtx-pro-6000-no-draft.png)

## Results on four GPUs

Tokens a second over all streams, while every stream decodes.

With DFlash2, up to 7 drafts a step:

| streams | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flashbang | 114 | 204 | 366 | 523 | 723 | 997 | 1,498 |
| vLLM | **224** | 320 | **452** | 738 | 1,085 | 1,481 | 1,883 |
| SGLang | 212 | **327** | 434 | **758** | **1,099** | **1,554** | **2,071** |
| llama.cpp | 102 | 123 | 160 | 207 | 268 | 399 | 438 |

With no speculative decoding:

| streams | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flashbang | 59 | 118 | 218 | 364 | 554 | 758 | 1,026 |
| vLLM | 98 | 164 | 279 | 448 | 650 | 911 | 1,445 |
| SGLang | **105** | **185** | **324** | **489** | **704** | **959** | **1,529** |
| llama.cpp | 54 | 87 | 126 | 170 | 224 | 288 | 347 |

vLLM with the model's own MTP layer, 2 drafts a step (the drafting in its recipe). At 64 streams this beats DFlash2:

| streams | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| vLLM, MTP | 165 | 282 | 433 | 631 | 886 | 1,444 | 2,116 |

One prompt of source code at a time, tokens a second to its first token:

| engine | 8K prompt | 32K prompt |
|---|---:|---:|
| Flashbang, DFlash2 | 4,834 | 5,692 |
| vLLM, DFlash2 | **7,248** | 7,985 |
| SGLang, DFlash2 | 6,821 | 7,579 |
| llama.cpp, DFlash2 | 1,922 | 1,905 |
| Flashbang, no drafts | 5,061 | 5,824 |
| vLLM, no drafts | 7,120 | **8,002** |
| SGLang, no drafts | 6,940 | 7,646 |
| llama.cpp, no drafts | 2,119 | 2,034 |

Flashbang can be tuned further for prompts: with `--prefill_overlap 8 --waves 8` it read them at 5,170 (8K) and 6,670 tok/s
(32K), but eight waves cost decoding speed, so the tables and the charts don't use that.

## Results on two GPUs

The same requests on two of the four cards, while the other two ran another engine. vLLM ran NVIDIA's recipe for two of these
cards, with the checkpoint made for it. SGLang was not run, as the checkpoint it loads (190 GiB) leaves no room.

![Two GPUs, no drafts](glm-5.3-flash-q4-2x-rtx-pro-6000-no-draft.png)

With no speculative decoding:

| streams | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Flashbang | 60 | 114 | 189 | 282 | 394 | **513** | **667** | **919** |
| vLLM | **111** | **158** | **259** | **356** | **473** | - | - | - |
| llama.cpp | 52 | 84 | 120 | 165 | - | - | - | - |

With drafts: DFlash2 in Flashbang and llama.cpp, the model's MTP layer in vLLM, as in its recipe:

| streams | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Flashbang, DFlash2 | 116 | 210 | 287 | 405 | 535 | **684** | - |
| vLLM, MTP | **167** | **256** | **368** | **495** | **661** | - | - |
| llama.cpp, DFlash2 | 79 | 112 | 153 | 205 | - | - | - |

One prompt of source code at a time, tokens a second to its first token:

| engine | 8K prompt | 32K prompt |
|---|---:|---:|
| Flashbang, DFlash2 | 2,667 | 2,733 |
| vLLM, MTP | **7,506** | 7,920 |
| llama.cpp, DFlash2 | 2,095 | 2,036 |
| Flashbang, no drafts | 2,776 | 2,784 |
| vLLM, no drafts | 7,211 | **8,216** |
| llama.cpp, no drafts | 2,291 | 2,202 |

- **What fits:** the model leaves little room on two cards. Flashbang runs 128 streams of this length with every expert on the
  GPUs. vLLM ran 23 at once at most (21 with drafts) and kept the others waiting, so it has no number from 32 on; llama.cpp
  fits 8 slots. Only Flashbang was tried at 128.
- **All requests at once, start to finish**, their prompts included: at 64, Flashbang had 533 tok/s and vLLM 451, both without
  drafts. At 32, Flashbang had 525 with drafts and vLLM 543 with its MTP. Flashbang's 128 took 201 s, 647 tok/s.
- **Flashbang's settings change with the load.** Without drafts, 1 to 8 streams are from a server with 64 slots and four
  waves (groups of streams that take turns on the GPUs), 16 to 128 from one with 128 slots and two waves. Four waves gave 384, 513 and
  660 tok/s at 16, 32 and 64 streams, about the same, but 683 at 128.
- **Flashbang's drafts need VRAM too**, about 80 MB for each stream and draft. 7 drafts a step fit up to 16 streams; at 32 it
  is 3 drafts, with 56 of the 12,096 experts on the CPU.
- **vLLM:** `nvidia/GLM-5.3-Flash-FP4-Local`, revision `76348ddb2be2e35e39ecfc00e75dc07703f4f3d5`, in the model card's
  image (`ghcr.io/local-inference-lab/vllm:release-10152026`) with the card's environment and command line: 8 slots, MTP with
  3 drafts. The 16-stream number with drafts is from `--max-num-seqs 32`, the ones without drafts from
  `--max-num-seqs 64` and no `--speculative-config`, both with CUDA graph sizes to match. The image needs a driver for
  CUDA 13.4; on this machine's it ran with the compatibility libraries it contains. Its copies between the GPUs are the
  recipe's, without `NCCL_P2P_DISABLE`.
- **llama.cpp:** the command below with `-c 131072 -np 8`.
- **Flashbang:**

```
flashbang-desktop --no-tray --model glm-q4 -- --gpus 2,3 --context 131072 --prefill_overlap 4 --fp4-parts 1 --split 24 <one of>

no drafts, 1-8 streams:    --reserve_mib 128,128 --workers 64 --slots 64 --step_tokens 1024 --kv_pages 1280 --dflash 0 --mtp 0
no drafts, 16-64 streams:  --workers 48 --dflash 0 --mtp 0 --vision 0 --waves 2 --step_tokens 256 --slots 128 --kv_pages 2816 --reserve_mib -1400,-1400
no drafts, 128 streams:    --workers 48 --dflash 0 --mtp 0 --vision 0 --waves 2 --step_tokens 256 --slots 128 --kv_pages 3200 --reserve_mib -1500,-1750
DFlash2, 1-8 streams:      --reserve_mib 128,128 --workers 64 --slots 8 --step_tokens 1024 --kv_pages 1024 --mtp_streams 8 --mtp_chain_streams 8
DFlash2, 16 streams:       --workers 48 --vision 0 --step_tokens 512 --reserve_mib -1400,-1400 --waves 2 --slots 16 --kv_pages 1024 --mtp_streams 16 --mtp_chain_streams 16
DFlash2, 32 streams:       --workers 48 --vision 0 --step_tokens 512 --reserve_mib -1400,-1400 --waves 2 --slots 32 --kv_pages 1024 --mtp_streams 32 --mtp_chain_streams 32 --mtp_depth 3
```

  A negative `--reserve_mib` lets the experts use VRAM that the engine's plan holds back; on these cards 0.2-2.4 GiB were
  still free with it.

## What to keep in mind

- **The weights are not identical.** Every engine runs the routed experts in NVFP4: NVIDIA's in SGLang, Flashbang and
  llama.cpp, Red Hat's own quantization in vLLM. Outside the experts, the official checkpoints that vLLM and SGLang load
  keep 16 bits (BF16), while Flashbang and llama.cpp have 8 bits (Q8_0); the dense MLPs of layers 0-2 are 4-bit in
  NVIDIA's checkpoint. One stream's step reads roughly 12-13 GiB of weights with 8 bits there and 20 GiB with 16, which
  favors Flashbang and llama.cpp, mostly at few streams.
- **Copies between the GPUs were slow on this machine**, about 0.5 GB/s directly from GPU to GPU. vLLM and SGLang
  therefore ran with `NCCL_P2P_DISABLE=1`, and SGLang without its PCIe IPC all-reduce. That helped them a lot (SGLang at 16
  streams: 1,099 tok/s instead of 349). A machine with working peer-to-peer copies may do better still.
- **Flashbang was tuned for this benchmark**, the other engines follow their recipes. Its GPU kernels for NVFP4 and for this
  model's attention and small matrices were written while these numbers were taken.
- **Few rounds.** The numbers from 16 streams up are the mean of one or two rounds. Two runs of one configuration
  were up to 9% apart with DFlash2, about 1% without drafts.

## Machine

Rented on vast.ai:

- Four RTX PRO 6000 Blackwell Server Edition, 96 GB each, 600 W limit (stock), driver 580.95.05
- Two Xeon 6767P (256 threads), 1 TB of RAM
- Ubuntu 24.04, kernel 6.8, CUDA 13.0

## Software

| engine | version | build |
|---|---|---|
| Flashbang | 0.10.1 (`fcb6a76`) plus the kernels and scheduling written for this benchmark | `sh rt/build.sh all`, then `cargo build --release` in `fe/` |
| vLLM | 0.34.0 | `uv pip install vllm==0.34.0 --torch-backend=auto` |
| SGLang | ormandj's community image v0.5.0 | the image that the GLM 5.3 Flash recipe for four of these GPUs uses |
| llama.cpp | `b13146` | `cmake -B build -G Ninja -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF`, with [PR 33554](https://github.com/ggml-org/llama.cpp/pull/33554) for DFlash2 on this model |

Without drafts vLLM crashed at startup in cuBLAS 13.4.0.1
([issue 70328](https://github.com/vllm-project/vllm/issues/70328)). `uv pip install nvidia-cublas==13.6.3.23` fixed it;
the DFlash2 and MTP runs came before that, on 13.4.0.1.

## Models and files

| engine | weights | revision | size |
|---|---|---|---|
| vLLM | `RedHatAI/GLM-5.3-Flash-NVFP4` | `6550832d4233ac6159a42a851768349096d8f1ff` | 184.2 GiB |
| SGLang | `nvidia/GLM-5.3-Flash-NVFP4` | `09b04e5e74bca08ca8549fc736d4cdd8624bfde3` | 190.4 GiB |
| llama.cpp | a GGUF converted from NVIDIA's checkpoint, Q8_0 outside the experts | the same | 168.4 GiB |
| Flashbang | a package with that GGUF's experts, everything else from ggml-org's Q4_K GGUF (Q8_0) | see below | 175.4 GiB |

- **Drafter:** `incoai/GLM-5.3-Flash-DFlash2`, revision `6cc6c481eee930a5139619ed919f78726371adbc`, in every engine.
  Flashbang and llama.cpp run it in Q8_0, llama.cpp from `Anbeeld/GLM-5.3-Flash-DFlash2-GGUF`, revision
  `f3569acb7f9cee95e66d24442d75536eb00ab842`.
- **The GGUF:** `python convert_hf_to_gguf.py nvidia --outtype q8_0 --no-mtp --outfile GLM-5.3-Flash-NVFP4.gguf`, with
  llama.cpp's converter at `b13146`.
- **Flashbang's package** was put together for this benchmark: its weights outside the experts come from
  `ggml-org/GLM-5.3-Flash-GGUF`, revision `93ae818df1f051c6ae901ca798baf5e13be654b3`, `GLM-5.3-Flash-Q4_K`. It also holds
  the vision tower, the MTP layer and the drafter, hence its size. The Q4 package on Hugging Face
  (`StuartRiffle/GLM-5.3-Flash-Flashbang`) is not this one: it is ggml-org's Q4_K GGUF, its experts in Q4_K too.

## Command lines

**vLLM**, with DFlash2, with MTP or with neither:

```
export NCCL_P2P_DISABLE=1
vllm serve RedHatAI/GLM-5.3-Flash-NVFP4 --tokenizer-mode glm5_next --tensor-parallel-size 4 --kv-cache-dtype fp8 \
    --enable-expert-parallel --max-num-seqs 256 --max-model-len 131072 --enable-prefix-caching \
    --tool-call-parser glm47 --enable-auto-tool-choice --reasoning-parser glm47 <one of>

--speculative-config '{"method":"dflash","model":"incoai/GLM-5.3-Flash-DFlash2","num_speculative_tokens":7,"kv_cache_dtype":"auto"}'
--speculative-config '{"method":"mtp","num_speculative_tokens":2}' --no-enable-flashinfer-autotune
--no-enable-flashinfer-autotune
```

**SGLang.** The image's `examples/serve-glm53-flash-tp4.sh`, with these differences: up to 72 streams instead of 32 (and
the cache and graph sizes to match), DFlash2 or no drafts instead of its adaptive MTP, and the two settings for slow
copies between GPUs. With 64 slots it ran 63 streams at once, so DFlash2's 64-stream number is from 72 slots and its
other ones are from 64.

```
export NCCL_P2P_DISABLE=1 SGLANG_ENABLE_PCIE_IPC_ALLREDUCE=0
sglang serve --model-path nvidia/GLM-5.3-Flash-NVFP4 --tp 4 --enable-multimodal --warmups serving_coverage \
    --image-processor-backend torchvision --mm-preprocessing-device cpu --quantization modelopt_fp4 \
    --moe-runner-backend flashinfer_cutlass --disable-shared-experts-fusion --disable-custom-all-reduce \
    --attention-backend dsa --linear-attn-backend triton --context-length 131072 --max-total-tokens 1310720 \
    --kv-cache-dtype fp8_e4m3 --mem-fraction-static 0.99 --chunked-prefill-size 8192 --max-prefill-tokens 8192 \
    --max-running-requests 72 --max-mamba-cache-size 448 --mamba-ssm-dtype bfloat16 \
    --enable-hierarchical-cache --hicache-size 40 --cuda-graph-backend-prefill breakable --cuda-graph-bs-prefill 64 128 \
    --cuda-graph-backend-decode full --cuda-graph-bs-decode 1 2 3 4 8 16 32 48 64 \
    --dsa-prefill-backend flashinfer_sparse_mla --dsa-decode-backend flashinfer_sparse_mla \
    --reasoning-parser glm45 --tool-call-parser glm47 --enable-metrics --enable-cache-report <one of>

--speculative-algorithm DFLASH --speculative-draft-model-path incoai/GLM-5.3-Flash-DFlash2 \
    --speculative-draft-model-quantization unquant --speculative-draft-attention-backend fa4
--json-model-override-args '{"text_config":{"quantization_config":{"ignore":["model.layers.45.*"]}}}'
```

**llama.cpp.** 64 slots that share 256K tokens of context, so one stream can use 128K and more. The second line is
DFlash2's:

```
llama-server -m GLM-5.3-Flash-NVFP4.gguf -ngl 99 -c 262144 -kvu -np 64 -b 4096 -ub 512 --jinja \
    -md GLM-5.3-Flash-DFlash2-Q8_0.gguf --spec-type draft-dflash2 --spec-draft-n-max 7 -ngld 99
```

**Flashbang.** 64 slots, every expert on the GPUs, with DFlash2 and without drafts:

```
flashbang-desktop --no-tray --model glm-q4 -- --gpus 0,1,2,3 --context 131072 --slots 64 --prefill_overlap 4 --fp4-parts 1 <one of>

--split 13,24,35 --mtp_streams 64 --mtp_chain_streams 64
--split 12,23,34 --dflash 0 --mtp 0
```

- `--split` gives the GPUs 13, 11, 11 and 10 layers with drafts, 12, 11, 11 and 11 without. The first three layers have no
  experts, so GPU 0 can take more of them, and the last GPU also runs the head and the drafts. Counting every layer the
  same gives 11, 12, 11 and 11, which at 64 streams ran at 1,256 and 1,367 tok/s with drafts (two sweeps) and at 985 and
  987 without. The default now counts the first three as 0.6 of a layer, which on four equal GPUs is the split without
  drafts.
- `--mtp_streams 64 --mtp_chain_streams 64` keeps drafting at every load. With the whole model on the GPUs that is faster
  up to 64 streams; by default this model drafts for one stream only.
- `--prefill_overlap 4` keeps four chunks of a prompt in flight, one a GPU.
- `--fp4-parts 1` makes the FP4 kernel round the experts' inputs to 4 bits, as the other GPU engines do with NVFP4. It is
  faster on long prompts; the default, 2, is more exact. Steps of fewer than 64 tokens use 8-bit inputs either way.

## Benchmark client

`tool/bench_api.py`, on the same machine over localhost:

```
python tool/bench_api.py --url http://127.0.0.1:8100 --effort low --n <streams> --rounds <r> --max-tokens 1024
python tool/bench_api.py --url http://127.0.0.1:8100 --effort low --prefill 8192,32768 --rounds 3
```

- **Requests:** N concurrent streamed chat completions, greedy (`temperature: 0`), 1024 tokens each, with
  `reasoning_effort` low in every engine (GLM 5.3 always thinks).
- **Prompts:** coding tasks of about 1150 tokens, a different one per stream and round, so nothing can be reused from
  another request.
- **The rate** is the tokens that arrive while all N streams decode, over that time. The prompts' processing is not in it.
  Each server was warmed up first.
- **Prompt speed** is the prompt's tokens over the time to the first token, the median of three.

## The dashboard during these runs

One stream, one whole step and the start of the next:

![One stream, DFlash2](glm-5.3-one-stream-dflash2.png)

![One stream, no drafts](glm-5.3-one-stream-no-draft.png)

64 streams:

![64 streams, DFlash2](glm-5.3-64-streams-dflash2.png)

![64 streams, no drafts](glm-5.3-64-streams-no-draft.png)
