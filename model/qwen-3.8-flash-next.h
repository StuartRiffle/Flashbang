#pragma once
// Qwen3.8 Flash Next (QFN): 125B MoE hybrid, 6B active, with a 51B n-gram embedding table.
// Its shape is compile time: rt/qfn.h (ModelT<qfn::Flash>), rt/experts.h and rt/ops.cu size their buffers and kernels from it.
#include "info.h"

namespace qfn {

struct Flash {
    static constexpr int D = 2560;            // width of one residual branch
    static constexpr int NB = 4;              // residual branches (hyper-connections)
    static constexpr int DR = D * NB;         // the residual, floats per token
    static constexpr int HR = 320;            // the hyper-connections' bottleneck rank
    static constexpr int NL = 48;             // layers: GDN, and attention every 4th (l % 4 == 3)
    static constexpr int NGDN = 36;           // GDN layers
    static constexpr int NATT = 12;           // attention layers
    static constexpr int NE = 512;            // routed experts
    static constexpr int TOPK = 10;           // experts per token
    static constexpr int FF = 640;            // FFN width of an expert (and of the shared expert)
    static constexpr int QKV = 10240;         // GDN q | k | v row
    static constexpr int GV = 48, GD = 128;   // GDN v heads, head size
    static constexpr int AH = 24;             // attention q heads
    static constexpr int AKV = 2, AD = 256;   // attention kv heads, head size
    static constexpr int NV = 248320;         // vocabulary
    static constexpr int NG = 16;             // n-gram hash heads
    static constexpr int ED = 160;            // n-gram embedding floats per head
};

}   // namespace qfn

#ifndef __CUDACC__   // (rt/ops.cu's nvcc is C++17: the shape only)
inline constexpr ModelInfo qwen38_flash_next = {
    .id = "qfn",
    .name = "Qwen3.8 Flash Next",
    .stem = "Qwen-3.8-Flash-Next",
    .arch = Arch::QFN,
    .shape = { qfn::Flash::D, qfn::Flash::NL, qfn::Flash::FF, qfn::Flash::GV, qfn::Flash::AH, qfn::Flash::AKV, qfn::Flash::NV },
    .image_pad = 248056,
};
#endif
