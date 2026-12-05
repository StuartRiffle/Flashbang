#pragma once
// GPU ops of the DFlash2 drafter (rt/dflash.cu; rt/qfn.h's ModelT::df_*), beside rt/ops.h's. f32 activations,
// row-major [rows][n]; the step's varying sizes come from its Meta, so a captured graph serves every later step with
// the same row count. Its draft blocks are segments of BS rows (s0, sn, sslot, pos).
#include "ops.h"

namespace dfl {
// RadixArk's drafter for Qwen4 35B A3B: 5 layers of 2048, 16 q heads over 2 KV heads of 128, a SwiGLU of 6144, the
// 2-tap dynamic convolutions in groups of 16 channels, a block of 8 rows, a window of 2048 positions; the selector's
// top 16 candidates and its rank of 256; the taps of 5 target layers
constexpr int D = 2048, NH = 16, NKV = 2, HD = 128, G = NH / NKV, FF = 6144, NL = 5, BS = 8, WIN = 2048, NT = 5;
constexpr int CG = 16, TOPK = 16, RANK = 256;
constexpr int QKV = (NH + 2 * NKV) * HD;   // a block row's q | k | v
constexpr int KVW = NKV * HD;              // K (or V) a position
constexpr int RING = WIN + MT;             // context positions a slot keeps per layer: the window and a step's rows
constexpr int NDM = MS / BS;               // draft blocks a step
constexpr int SPLIT = 16;                  // the attention's key splits over the step's blocks
constexpr int DYN = 2 * 2 * (D / CG);      // a row's convolution coefficients: [side][tap][group]
}

// x (T rows of D) into the taps' slot k: taps[t][k] (rows of NT D)
void df_tap(const float* x, float* taps, int k, int T, cudaStream_t st);
// each layer's k_norm (HD floats)
struct DfNorms {
    const float* w[dfl::NL];
};
// the context K and V of the step's rows into the ring of their slot (slots below nring; bf16 [slot][layer][RING]
// [K | V][KVW], position p at p % RING): kv [layer][T2 rows][K | V] (row stride 2 KVW, layers lstride floats apart), K
// RMS-normed per head with kn and rotated (NeoX, base theta) at the position
void df_ctx(const float* kv, size_t lstride, DfNorms kn, float eps, float theta, void* ring, int nring, int T, const Meta* m, cudaStream_t st);
// the block rows' convolution of side s around a sublayer: y[t] = (base[s][0] + dyn[t][s][0]) x[t] + (base[s][1] +
// dyn[t][s][1]) x[t - 1] (not before the block's first row), the coefficients per group of CG channels; add: y += that
void df_conv(const float* x, const float* dyn, const float* base, int s, float* y, bool add, int n, cudaStream_t st);
// q (NH heads) and k (NKV) of each row of qkv (rows of QKV) RMS-normed per head with qn, kn and rotated at its position
void df_qk(float* qkv, const float* qn, const float* kn, float eps, float theta, int n, const Meta* m, cudaStream_t st);
// each block's attention: row i over the context positions before the block within the window (p_q - p_k < WIN) and
// the block's rows 0 .. i (causal); the ring's layer `layer`; o rows of NH HD. part: NDM 2 NKV SPLIT 32 (HD + 2) floats
void df_attn(const float* qkv, const void* ring, int layer, float* o, int nd, const Meta* m, float* part, cudaStream_t st);
// h[t][j] = silu(gu[t][j]) gu[t][FF + j]
void df_swiglu(const float* gu, float* h, int n, cudaStream_t st);
// the selector's walk over each block's positions 1 .. BS - 1: the best TOPK of row r = g (BS - 1) + i - 1's candidates
// (op_sample_cand's cval / cidx / ccnt, ccap a row), scored by logit + sum_r prev[pred][r] gate[r] next[cand][r] (pred:
// the token before; gate: rows of RANK; the codebooks bf16 rows of RANK); the best is did[i NDM + g], its softmax
// probability over the TOPK conf[i NDM + g]. did[g]: each block's first token
void df_walk(const float* cval, const int* cidx, const int* ccnt, int ccap, const float* gate, const void* prev, const void* next, int* did,
             float* conf, int nd, cudaStream_t st);
