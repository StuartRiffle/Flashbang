#pragma once
// Qwen4 35B A3B: QFN's architecture (llama.cpp's qwen4exp) at 35B, 3B active, with a 20B n-gram embedding table; its MTP
// layer is the nextn layer blk.40 of the text manifest. Its shape is compile time: rt/qfn.h (ModelT<qfn::A3B>),
// rt/experts.h and rt/ops.cu size their buffers and kernels from it.
#include "info.h"

namespace qfn {

struct A3B {
    static constexpr int D = 2048;            // width of one residual branch
    static constexpr int NB = 4;              // residual branches (hyper-connections)
    static constexpr int DR = D * NB;         // the residual, floats per token
    static constexpr int HR = 256;            // the hyper-connections' bottleneck rank
    static constexpr int NL = 40;             // layers: GDN, and attention every 4th (l % 4 == 3)
    static constexpr int NGDN = 30;           // GDN layers
    static constexpr int NATT = 10;           // attention layers
    static constexpr int NE = 256;            // routed experts
    static constexpr int TOPK = 8;            // experts per token
    static constexpr int FF = 512;            // FFN width of an expert (and of the shared expert)
    static constexpr int QKV = 8192;          // GDN q | k | v row
    static constexpr int GV = 32, GD = 128;   // GDN v heads, head size
    static constexpr int AH = 16;             // attention q heads
    static constexpr int AKV = 2, AD = 256;   // attention kv heads, head size
    static constexpr int NV = 248320;         // vocabulary
    static constexpr int NG = 16;             // n-gram hash heads
    static constexpr int ED = 128;            // n-gram embedding floats per head
};

}   // namespace qfn

#ifndef __CUDACC__   // (rt/ops.cu's nvcc is C++17: the shape only)
inline constexpr ModelInfo qwen4_35b = {
    .id = "35b",
    .name = "Qwen4 35B A3B",
    .stem = "Qwen-4-35B-A3B",
    .arch = Arch::QFN,
    .shape = { qfn::A3B::D, qfn::A3B::NL, qfn::A3B::FF, qfn::A3B::GV, qfn::A3B::AH, qfn::A3B::AKV, qfn::A3B::NV },
    .image_pad = 248056,
};
#endif
