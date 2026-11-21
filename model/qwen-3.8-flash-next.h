#pragma once
// Qwen3.8 Flash Next (QFN): 125B MoE hybrid, 6B active, with a 51B n-gram embedding table.
// Its shape is compile time: rt/qfn.h and rt/experts.h size their buffers and kernels from it.
#include "info.h"

namespace qfn {

constexpr int D = 2560;            // width of one residual branch
constexpr int NB = 4;              // residual branches (hyper-connections)
constexpr int DR = D * NB;         // the residual, floats per token
constexpr int NL = 48;             // layers: GDN, and attention every 4th (l % 4 == 3)
constexpr int NGDN = 36;           // GDN layers
constexpr int NATT = 12;           // attention layers
constexpr int NE = 512;            // routed experts
constexpr int TOPK = 10;           // experts per token
constexpr int FF = 640;            // FFN width of an expert (and of the shared expert)
constexpr int QKV = 10240;         // GDN q | k | v row
constexpr int GV = 48, GD = 128;   // GDN v heads, head size
constexpr int AH = 24;             // attention q heads
constexpr int AKV = 2, AD = 256;   // attention kv heads, head size
constexpr int NV = 248320;         // vocabulary
constexpr int NG = 16;             // n-gram hash heads
constexpr int ED = 160;            // n-gram embedding floats per head

}   // namespace qfn

inline constexpr ModelInfo qwen38_flash_next = {
    .id = "qfn",
    .name = "Qwen3.8 Flash Next",
    .stem = "Qwen-3.8-Flash-Next",
    .arch = Arch::QFN,
    .shape = { qfn::D, qfn::NL, qfn::FF, qfn::GV, qfn::AH, qfn::AKV, qfn::NV },
    .image_pad = 248056,
};
