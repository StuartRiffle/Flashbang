# Changelog

All notable changes to Flashbang are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html): before 1.0, a minor version may change
settings, packages or the engine protocol.

## [Unreleased]

### Added

- **DSpark** speculative decoding for DeepSeek V4.1 Flash (the drafter in its packages): blocks of up to 5 drafts,
  each step verifying the drafts whose chance to stand (the drafter's confidence head) pays for the measured cost of
  a row, and the draft pass only while it pays; the drafter's experts in a cache of their own (`mtp_expert_mib` of
  them on the last GPU, the rest on the CPU).
- `tool/dspark_ref.py`: a numpy reference of the drafter that measures its acceptance offline over the engine's
  target rows (`FB_DSPARK_DUMP`).

### Changed

- DeepSeek V4.1 Flash: a stream's few CPU-side experts each split over up to 16 workers, as QFN's: one stream of Q2
  decodes at 12.0 tok/s instead of 8.2 on a 4090 + 3090.
- DeepSeek V4.1 Flash snapshots keep the compressor state of a few groups (and DSpark's window): older ones are
  ignored.

## [0.1.0] - 2026-11-24

The first release.

### Added

- **Models**: Qwen3.8 Flash Next (`qfn`), Qwen3.8 27B (`27b`), Qwen3.5 9B (`9b`) and DeepSeek V4.1 Flash 1017
  (`dsf`), each in Q2, Q3 and Q4 packages on the Hugging Face Hub: one uncompressed ZIP per quant with the GGUF's
  tensors as they are, the MTP layer, the vision encoder, the tokenizer and the chat template.
- **DeepSeek V4.1 Flash 1017**: hyper-connections, compressed and indexed latent attention with attention sinks, the
  decoder skipped far from a long prompt's end, Engram n-gram tables through a DRAM row cache, experts streamed
  through a DRAM cache sized to the machine, DeepSeek-ViT vision, DSML tool calls with streamed arguments.
- **Engine**: pipeline stages over 1-4 GPUs, several steps in flight, continuous batching of decode tokens and prompt
  chunks, CUDA graphs, MTP speculative decoding (the Qwen models), NUMA-aware CPU experts (SSE4.2 through AVX-512
  VNNI), demand upload of experts.
- **Memory**: paged KV cache with timeslicing under load, prefix snapshots in DRAM and on disk that share their KV
  pages, contexts up to 1M tokens (static YaRN), sparse indexer attention.
- **API**: OpenAI-compatible `/v1/chat/completions` (streaming, reasoning, images, tool calls), `/v1/completions`
  (fill-in-the-middle), llama.cpp's `/infill`, `/v1/models`, `/health`.
- **Dashboard**: timeline of every lane, load, KV page table, live stream consoles, memory budgets, tensor viewer,
  settings, speed test.
- **Desktop app**: tray app and status window, package downloads (with torrents seeded by the Hub), automatic
  updates from GitHub releases, a per-user installer.
- **Tools**: GGUF packaging and publishing (`tool/model_zip.py`, `tool/model_publish.py`), reference goldens from
  llama-server (`tool/oracle.py`), a numpy reference of DeepSeek's forward pass (`tool/dsf_ref.py`), the same API
  benchmark against Flashbang or llama-server (`tool/bench_api.py`), the fbop and fbcu kernel libraries with their
  verifiers.

[Unreleased]: https://github.com/StuartRiffle/Flashbang/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/StuartRiffle/Flashbang/releases/tag/v0.1.0
