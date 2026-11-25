#pragma once
// Inkling 2 Mini (INK): a looped MoE of 24 layers, 26B parameters with 3B active a token. Layers 6 - 17 run three times
// a token with their weights shared, so a token makes 48 layer visits, each with its own KV and convolution state. Its
// shape is compile time: rt/ink.h sizes its buffers and kernels from it.
#include "info.h"

namespace ink {

constexpr int D = 2304;                 // residual width
constexpr int NL = 24;                  // layers
constexpr int CS = 6, CE = 18, NP = 3;  // the loop: layers CS .. CE - 1 run NP passes
constexpr int NVIS = CS + NP * (CE - CS) + NL - CE;   // layer visits a token (48)
constexpr int NE = 128;                 // routed experts
constexpr int TOPK = 8;                 // experts per token
constexpr int FF = 1152;                // FFN width of an expert
constexpr int AH = 24, AKV = 8;         // attention query heads, key / value heads
constexpr int HD = 128;                 // head size
constexpr int KVD = AKV * HD;           // a token's K (and V) of one visit
constexpr int NREL = 16;                // relative-position query a head
constexpr int EXT = 1024;               // relative-position distances with a bias (farther ones: none)
constexpr int WIN = 1024;               // sliding window of the local layers (the token and the 1023 before it)
constexpr int NC = 4;                   // short convolutions' taps
constexpr int BLK = 6;                  // layers a residual block (the depth mix's states)
constexpr int RANK = 64;                // the loop's message gates
constexpr int NCH = 2 * KVD + 2 * D;    // convolution channels a visit: K, V, the attention's and the FFN's output
constexpr int NV = 201024;              // vocabulary rows (the embedding and the lm head, padded)
constexpr int NVU = 200058;             // the tokenizer's vocabulary

// DSpark, the package's drafter (mtp.*, llama.cpp's dflash with a Markov head): SNB dense layers (a window of SWIN
// positions on the first and last, every position on the middle one) over a block of SBS rows; its context K and V
// from a mix of SFT target features: the stream at the inputs of visits SFV and the head's normed rows
constexpr int SNB = 3, SBS = 8, SFF = 9216, SMR = 256, SWIN = 1025, SFT = 4;
constexpr int SFV[SFT - 1] = { 5, 23, 41 };
constexpr float SROPE = 1e6f;           // its rotary base (NeoX, every dim)

// the physical layer of visit v, its pass (0 outside the loop)
constexpr int layer_of(int v) { return v < CS ? v : v < CS + NP * (CE - CS) ? CS + (v - CS) % (CE - CS) : v - (NP - 1) * (CE - CS); }
constexpr int pass_of(int v) { return v < CS || v >= CS + NP * (CE - CS) ? 0 : (v - CS) / (CE - CS); }
constexpr bool global_layer(int l) { return l % BLK == BLK - 1; }   // 5, 11, 17, 23: full attention; the others a window

}   // namespace ink

#ifndef __CUDACC__   // (rt/ink.cu's nvcc is C++17: the constants only)
inline constexpr ModelInfo inkling2_mini = {
    .id = "ink",
    .name = "Inkling 2 Mini",
    .stem = "Inkling-2-Mini",
    .arch = Arch::INK,
    .shape = { ink::D, ink::NL, ink::FF, 0, ink::AH, ink::AKV, ink::NV },
    .image_pad = 200054,   // <|unused_200054|>
    .defaults = "mtp_min_p 0.3",   // (its drafts' chances: Model::Calib)
};
#endif
