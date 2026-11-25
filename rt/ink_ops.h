#pragma once
// GPU ops of Inkling 2 Mini (rt/ink.cu), beside rt/ops.h's. f32 activations, row-major [rows][n]; every op reads the
// step's varying sizes from its Meta, so a captured graph serves every later step with the same token count.
// Inkling uses Meta's pos, slots, segments and page tables.
#include "ops.h"

// rows of the convolution ring a slot keeps per visit: a token reads the 3 inputs before it, a step writes its last
// INK_NCR at their positions (mod INK_NCR), so a rejected draft's rows are overwritten before they are read
constexpr int INK_NCR = 16;

// attention over the depth: out[q][t] = sum_s softmax_s(n_s . query_q / sqrt(D)) n_s, n_s the RMS-normed states
// (blocks[b][t] for b < nb, bstride elements apart, then cur[t]); out's nq outputs are ostride elements apart
void ink_mix(const float* blocks, int nb, size_t bstride, const float* cur, const float* query, int nq, float* out, size_t ostride, int T,
             cudaStream_t st);
// a loop gate's input cat[t] = [rms(x[t]) | rms(msg[t])], then x[t] = x - tanh(f) x + tanh(g) msg (g, f rows of D)
void ink_gate_in(const float* x, const float* msg, float* cat, int T, cudaStream_t st);
void ink_gate_out(float* x, const float* msg, const float* g, const float* f, int T, cudaStream_t st);
// causal short convolution of C channels: out[t][c] = (x[t][c] + sum_k w[c][k] in(t - 3 + k) + sum_lag
// taps[t][h][lag] in(t - lag)) scale, h = c / (C / heads) (taps may be null). in(t - j) is x[t - j] inside the
// token's segment, else the slot's ring row of position pos - j (ring + slot * rstride + (p % INK_NCR) * INK_NCH)
void ink_conv(const float* x, int C, const float* ring, size_t rstride, const float* w, const float* taps, int heads, float scale, float* out,
              int T, const Meta* m, cudaStream_t st);
// each segment's last INK_NCR inputs into its slot's ring rows (after ink_conv read them)
void ink_conv_keep(const float* x, int C, float* ring, size_t rstride, int T, const Meta* m, cudaStream_t st);
// per token: q heads clip(q qc, thr) (times tau), k heads clip(k, thr), v heads RMS-normed, r heads clip(r rc, rthr)
// (times tau); clip(x, t) = x min(1, t / |x|); global layers' tau = 1 + alpha ln(max(1, (pos + 1) / floor))
void ink_qkvr(float* q, float* k, float* v, float* r, const float* qc, const float* rc, float thr, float rthr, float eps, bool global,
              float alpha, float floor_, int T, const Meta* m, cudaStream_t st);
// a window visit's K and V rows: a ring a slot of INK_RING positions (the window and a step's tokens), each row K then V
constexpr int INK_RING = 1024 + MT;
// where a visit's K and V rows are, format kvt: a window visit's (rstride > 0) at kv + slot * rstride + (pos % INK_RING)
// * 2 * KVD; a global visit's in the pages, page p at kv + p * npv * 2 * KP * KVD, its K rows then V rows at index vi
struct InkKV {
    void* kv;
    size_t rstride;
    int npv, vi, kvt;
};
void ink_kv_put(const float* k, const float* v, InkKV kv, int T, const Meta* m, cudaStream_t st);
// attention of each query over its window (1024 positions) or, a global visit, every position before it: 24 heads
// over 8 KV heads of 128, logit = q . k / sqrt(128) + r_h . rel[d] - sink_h for a distance d < 1024, else - sink_h;
// a virtual sink logit 0. rel: [1024][16]; out rows of 24 x 128
void ink_attn(const float* q, const float* r, const float* sink, const float* rel, InkKV kv, bool global, float* out, int T, const Meta* m,
              cudaStream_t st);
// routing: sigmoid scores, the best 8 of 128 by score + bias, their scores over the sum times scale times the expert's
// down scale ds (may be null); then the resident experts' plan (as op_moe_plan)
void ink_route(const float* lg, const float* b, float scale, const float* ds, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot,
               int* off, int* rows, int* pos, int* nmiss, cudaStream_t st);
// SiTU of each assignment's gate|up row (times its expert's scale gs, may be null): beta tanh(g / beta) sigmoid(g)
// lbeta tanh(u / lbeta), into h rows of FF
void ink_situ(const float* gu, float* h, const int* ids, const int* pos, const float* gs, float beta, float lbeta, int T, cudaStream_t st);
// y[t] = sum over the token's resident experts k of wts * yd[pos]
void ink_moe_gather(const float* yd, const int* pos, const float* wts, float* y, int T, cudaStream_t st);
// logits = cap tanh(x / cap) for the first nvu of each row of nv, -inf after (the padding)
void ink_softcap(float* lg, int rows, int nv, int nvu, float cap, cudaStream_t st);
