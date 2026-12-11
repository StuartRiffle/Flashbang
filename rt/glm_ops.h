#pragma once
// GPU ops of GLM 5.3 Flash (rt/glm.cu), beside rt/ops.h's. f32 activations, row-major [rows][n]; every op reads the
// step's varying sizes from its Meta, so a captured graph serves every later step with the same token count.
#include "ops.h"

// ---- hyper-connections, as DSF's (rt/dsf_ops.h dsf_hc_*), copies of 4096
// a sublayer's coefficients from raw = fn . R (before the RMS of R's 4 x 4096): per token mix = [pre 4 | post 4 | comb 16] =
// sigmoid(raw s0 / rms + b) + heps, 2 sigmoid(raw s1 / rms + b), Sinkhorn(raw s2 / rms + b); and the sublayer's input
// out[t] = RMSNorm(sum_c pre[t][c] R[t][c]; w)
void glm_hc_in(const float* raw, const float* R, const float* scale, const float* base, const float* w, float eps, float heps, int iters,
               float* mix, float* out, int T, cudaStream_t st);
// out[t] = RMSNorm(the mean of the copies R[t]; w)
void glm_hc_mean(const float* R, const float* w, float* out, float eps, int T, cudaStream_t st);
// R[t][k] = post[t][k] y[t] + sum_j comb[t][j][k] R[t][j]
void glm_hc_post(float* R, const float* y, const float* mix, int T, cudaStream_t st);
// the FFN's sum y = ys + yg (resident experts, if yg) + yr (the CPU's, mapped host memory, if *nmiss), then glm_hc_post
void glm_combine(float* R, const float* mix, const float* yg, const float* yr, const int* nmiss, const float* ys, int T, cudaStream_t st);

// ---- KDA: the gated delta rule with a decay per channel, over each segment's tokens with its slot's state (rt/ops.h
// Meta: its buffers and checkpoints, as op_gdn's). q, k, v: rows of 64 heads of 128 (q and k L2-normed); f: the decay
// gate's rows, channel c decaying by exp(lb sigmoid((f + dtb[c]) (-A[head]))); b: beta's logits (64 a row). State
// [head][k 128][v 128] in format sfmt (0 f32, 1 f16, 2 bf16) at S + its buffer * sstride; y = S^T q / sqrt(128)
void glm_kda(const float* q, const float* k, const float* v, const float* f, const float* b, const float* A, const float* dtb, float lb,
             void* S, int sfmt, size_t sstride, float* y, int T, const Meta* m, cudaStream_t st);

// ---- sparse latent attention (MLA without rotary dims) and its pooled indexer
// y[t][h] = W[h] x[t][h] for the H heads: W bf16 [H][N][K], x rows ldx floats apart (heads K apart), y rows of H N
void glm_headmm(const void* W, const float* x, size_t ldx, float* y, int H, int N, int K, int T, cudaStream_t st);
// a layer's page: [KP][512] latents, [KP][128] index keys, [KP][128] pool gates, [KP / 4][128] pooled keys, format kvt
constexpr size_t GLM_PAGE = (size_t)KP * (512 + 2 * 128) + KP / 4 * 128;
// the step's latents, index keys and pool gates into their pages
void glm_kv_put(const float* lat, const float* ik, const float* ig, void* pages, int kvt, int T, const Meta* m, cudaStream_t st);
// the pooled key of each pool a token completes (position % 4 == 3): per dim, the softmax over the pool's 4 positions of
// gate + ape[i] weighs their index keys (all read from the pages)
void glm_pool(void* pages, int kvt, const float* ape, int T, const Meta* m, cudaStream_t st);
// the indexer's scores of queries t0 .. t0 + nq - 1 with more than 512 visible pools (j < (pos + 1) / 4): sum over the
// 32 heads of relu(q_h . pooled_j) w_h, into sc[q][j] (rows of cap)
void glm_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0, int nq, const Meta* m,
                   cudaStream_t st);
// each such query's best 512 pools, ascending, into sel[t][512]
void glm_idx_top(const float* sc, int cap, int* sel, int t0, int nq, const Meta* m, cudaStream_t st);
// attention of 64 heads (q rows of 64 x 512) over one shared K = V (the latents), scores / 16: a query with up to 512
// visible pools sees positions 0 .. pos, else its selected pools' positions and its tail (4 vis .. pos); out rows of
// 64 x 512. part: GLM_PART floats (the split keys' partial sums of decode-sized steps)
constexpr size_t GLM_PART = (size_t)16 * 64 * 16 * 514;
void glm_attn(const float* q, const void* pages, const int* sel, int kvt, float* out, float* part, int T, const Meta* m, cudaStream_t st);

// ---- FFN
// routing: per token sigmoid of the 288 router logits, the 8 best with bias b, weights their scores over their sum times
// scale; then the resident experts' plan (as op_moe_plan)
void glm_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
               int* rows, int* pos, int* nmiss, cudaStream_t st);
// SwiGLU with the clamps: silu(min(g, c)) clamp(u, -c, c); rows of [gate 2048 | up 2048] into h rows of 2048, or (two
// buffers) g *= .. in place. xs (or null): the experts' scales of gate, up and, on h, down; assignment i (ids) is row pos[i]
void glm_swiglu_rows(const float* gu, float* h, int rows, float c, const float* xs, const int* ids, const int* pos, cudaStream_t st);
void glm_swiglu(float* g, const float* u, size_t n, float c, cudaStream_t st);
// yg[t] = sum over the token's resident experts k of wts * yd[pos]
void glm_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st);
// y = (x - mean) / sqrt(var + eps) * w + b, rows of n (n <= 1024)
void glm_layernorm(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps, cudaStream_t st);
