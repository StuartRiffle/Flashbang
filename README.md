# Flashbang

Flashbang is a local AI model server with built-in profiling tools. It's optimized for throughput with lots of concurrent agents.

![Inference timeline](./misc/timeline-busy2.gif)

Flashbang runs large language models on your own PC and serves them to other programs through an OpenAI-compatible
API. It is built for a workstation with one or more NVIDIA GPUs: models that fit go entirely on the GPUs, and
mixture-of-experts models that don't can keep part of their weights in system RAM and run them on the CPU.

It comes as a Windows tray app. You pick a model, it downloads it, and from then on any tool that can talk to an
OpenAI endpoint (a chat client, a coding assistant, your own scripts) can use it at `http://127.0.0.1:11434/v1`. A
dashboard in the browser shows what the engine is doing while it works.

## Models

The following models are supported. Weights are on Hugging Face, with a range of sizes for each model. 

- **Qwen3.8 Flash Next**, a 125B mixture-of-experts model. The experts the GPUs can't hold run on the CPU.
- **DeepSeek V4.1 Flash 1017**, a 552B mixture-of-experts model. Its experts are streamed read from disk through a cache in DRAM.
- **Qwen3.8 27B** and **Qwen3.5 9B** are dense models that run on GPU only.
- **Inkling 2 Mini**, a 26B looping mixture-of-experts model, also runs on GPU only.

## Performance

Flashbang on a 128GB workstation with a 4090 and a 3090 (at 280W) runs:
- Qwen 27B Q4 at **84 tok/s**
- Qwen 3.8 Flash Next Q3 at **119 tok/s**
- Inkling 2 Mini Q4 at **164 tok/s**

![Model timings](./misc/timing-charts.png)

## Window into VRAM

![Inference timeline](./misc/memory-view.png)

## One step of Qwen 3.8 Flash Next

This is a timeline for one forward pass of QFN 3.8, all 48 layers.

![Inference timeline](./misc/annotated-step.png)



## Getting started

You need Windows 10 or 11 and a CUDA-compatible GPU.

1. Download `Flashbang-Setup-<version>.exe` from the [releases page](https://github.com/StuartRiffle/Flashbang/releases)
   and run it. It installs for your user account only and doesn't need administrator rights.
2. Flashbang starts in the system tray. Double-click the icon to open the status window, then use **Model** to open
   the dashboard's Model page, where you choose, download and load a model. Models that have loaded once are offered
   in the tray's menu and under **Model** from then on.
3. Once the model is loaded, point your client at `http://127.0.0.1:11434/v1`. Any API key works. Use `current` as the
   model name, and it will keep working when you switch models.

Settings, logs and downloaded models live in `%LOCALAPPDATA%\Flashbang`. Models can be kept on another drive (Model
page, Storage). The app updates itself when a new release comes out.

## Using the API

These endpoints are available:

- `/v1/chat/completions` 
- `/v1/responses`
- `/v1/completions` for plain completion, including fill-in-the-middle for code (`suffix`). llama.cpp's `/infill`
  works too.
- `/v1/models`
- `/health`

## What it does

- Splits a model's layers across several GPUs when one isn't enough, and keeps mixture-of-experts weights that don't
  fit in RAM, computing them on the CPU. It learns which experts get used most and keeps those on the GPUs.
- Serves many requests at once, adding new ones to the batch as others finish.
- Speculative decoding: each model's small draft head guesses a few tokens ahead and the full model checks them in
  one pass, which speeds up a single conversation without changing its output.
- Saves the model's state for prompts it has seen, in RAM and on disk. A long chat or an agent loop that resends its
  history doesn't have to process it again.
- Long contexts, up to a million tokens on models that support it.
- A dashboard with a live timeline of every GPU and CPU thread, memory use, the KV cache, live views of each
  conversation, a speed test, and every engine setting.

## The code

| Folder | Contents |
|---|---|
| `rt/` | The engine, in C++20 and CUDA: model loading, scheduling across GPUs and CPU threads, memory management, the GPU kernels for each model architecture, and the standalone test and benchmark modes. |
| `fe/` | The front end, in Rust: the HTTP API, tokenizers and chat templates, image decoding, the tray app and status window. It starts the engine and talks to it over shared memory. |
| `ui/` | The dashboard, plain HTML and JavaScript, served by the front end. |
| `cuda/` | fbcu, the GPU matrix-multiply kernels that work directly on quantized weights. |
| `src/` | fbop, the CPU matrix-multiply kernels for the same formats, with code paths from SSE4.2 up to AVX-512 and AMX. |
| `model/` | One header per supported model with its shape and defaults. |
| `tool/` | Scripts for building model packages, generating reference outputs, profiling, and the unit checks. |
| `installer/` | The Windows installer script. |

## Building

On Windows you need CUDA 11.2 with the Visual Studio 2019 compiler, Visual Studio 2022 for the C++ code, and Rust.

```
rt\build.bat          the engine (rt\flashbang.exe)
fe\build.bat          the front end and tray app (fe\flashbang-desktop.exe)
installer\build.bat   both of the above, then dist\Flashbang-Setup-<version>.exe (needs Inno Setup 6)
tool\checks.bat       unit checks
```

The engine also builds on Linux with CUDA 12 (`rt/build.sh`), and the front end with `cargo build --release` in
`fe/`; the tray app is Windows-only.

## More documentation

- [RUNTIME.md](RUNTIME.md) describes how the engine works: the models' forward passes, jobs and scheduling, memory,
  snapshots, kernels and the front end.
- [TUNING.md](TUNING.md) covers measuring and profiling, and changing kernels safely.
- [CHANGELOG.md](CHANGELOG.md) lists what changed in each release.
- [cuda/README.md](cuda/README.md) and [src/README.md](src/README.md) document the two kernel libraries.
- [AGENTS.md](AGENTS.md) has notes for coding agents working on this repository.

## License

MIT, see [LICENSE](LICENSE). The model packages are not part of this repository; each one carries its own model's
license.
