#pragma once
// GPU ops of DeepSeek V4.1 Flash (rt/dsf.cu), beside rt/ops.h's. f32 activations, row-major [rows][n]; every op reads
// the step's varying sizes from its Meta, so a captured graph serves every later step with the same token count.
// DSF uses Meta's pos (rotary positions are plain positions) and rp[t][1]: 1 for an image token (the vision routing bias).
#include "ops.h"

// the residual's hyper-connection coefficients of a sublayer from raw = fn . R (before the RMS of R's 4 x 5120):
// per token [pre 4 | post 4 | comb 16] = sigmoid(raw s0 / rms + b) + heps, 2 sigmoid(raw s1 / rms + b), Sinkhorn(raw s2 / rms + b)
void dsf_hc_mix(const float* raw, const float* R, const float* scale, const float* base, float eps, float heps, int iters, float* mix,
                int T, cudaStream_t st);
// out[t] = RMSNorm(sum_c pre[t][c] R[t][c]; w) (w null: no norm), pre at mix + t * ldm
void dsf_hc_pre(const float* R, const float* mix, int ldm, const float* w, float* out, float eps, int T, cudaStream_t st);
// R[t][k] = post[t][k] y[t] + sum_j comb[t][j][k] R[t][j] (mix rows of 24: pre, post, comb); with P: P[t] = pre (the
// next sublayer's collapse, carried down the layers)
void dsf_hc_post(float* R, const float* y, const float* mix, float* P, int T, cudaStream_t st);
// the FFN's sum y = yg (resident experts, if yg) + yr (the CPU's, mapped host memory, if *nmiss) + ys (shared expert),
// then dsf_hc_post with the FFN's mix into R and its pre into P
void dsf_combine(float* R, float* P, const float* mix, const float* yg, const float* yr, const int* nmiss, const float* ys, int T,
                 cudaStream_t st);

// rotary embedding on the last 64 dims (interleaved pairs, frequencies fr[32]) of each head of hd: rows of `heads`
// heads, token t at position m->pos[t] - shift (inv: the inverse rotation). gmaj: rows of 8-head groups, group-major
// ([group][T][8 * hd], the attention output's layout)
void dsf_rope(float* x, int T, int heads, int hd, size_t ld, const float* fr, const Meta* m, int shift, bool inv, bool gmaj,
              cudaStream_t st);
// window KV rows (512) into the layer's ring of the token's slot: ring + slot * sstride + (pos % RING) * 512
constexpr int DSF_RING = 512;
void dsf_ring_put(const float* kv, void* ring, size_t sstride, int kvt, int T, const Meta* m, cudaStream_t st);
// the compressor: ratio 2, for each token that completes a group (odd position), the softmax over the group's two scores
// per dim of its kv rows (the earlier from the row before, or at a segment's start the slot's tail of the group: tail +
// slot * tstride + (group % DSF_TG) * 1024, kv then score), RMS-normed with w into out; ratio 1: RMSNorm of every row
constexpr int DSF_TG = 4;   // tails a slot: a step's drafts may be rejected, so the next may start in any of its groups
void dsf_compress(const float* kv, const float* sc, int ratio, const float* tail, size_t tstride, const float* w, float eps, float* out,
                  int T, const Meta* m, cudaStream_t st);
// ratio 2: the kv and score rows of each token at an even position among a segment's last 2 DSF_TG into its group's tail
void dsf_tail(const float* kv, const float* sc, float* tail, size_t tstride, int T, const Meta* m, cudaStream_t st);
// the latents (512) and index keys (128) of the tokens that complete a group into their pages: latent j = pos / ratio
// at page table[j * ratio / KP], row j % (KP / ratio); a page of one source: [KP / ratio][512] then [KP / ratio][128]
void dsf_latent_put(const float* lat, const float* ik, void* pages, int kvt, int ratio, int T, const Meta* m, cudaStream_t st);

// the indexer's scores of queries t0 .. t0 + nq - 1 over their visible latents (j < (pos + 1) / ratio): sum over the 32
// heads of relu(q_h . key_j) w_h / sqrt(32 x 128), into sc[q][j] (rows of cap); with cmask (rows of cap / 8 bytes, the candidate blocks
// kept) positions outside kept blocks are -inf
void dsf_idx_score(const float* q, const float* w, const void* pages, int kvt, int ratio, float* sc, int cap, const uint8_t* cmask, int t0,
                   int nq, const Meta* m, cudaStream_t st);
// each query's best 512 visible latents (all of them when they are fewer) in ascending order into sel[t][512], -1 after
void dsf_idx_top(const float* sc, int cap, int ratio, int* sel, int t0, int nq, const Meta* m, cudaStream_t st);
// the candidate blocks (8 latents) of the queries: their best 2048 by best score, the newest block always, into cmask
// rows of cap / 8 (1 kept); queries with at most 2048 blocks keep every block
void dsf_cand(const float* sc, int cap, int ratio, uint8_t* cmask, int t0, int nq, const Meta* m, cudaStream_t st);
// sparse latent attention, 64 heads of 512 over one shared K = V: each query's window (its position and the 127 before,
// from the layer's ring) and its selected latents (sel rows of 512, -1 unused; null: window only) from the source's
// pages; softmax with a learned sink per head; out group-major [8][T][8 x 512]; part: DSF_PART floats
constexpr size_t DSF_PART = (size_t)16 * 64 * 16 * 514;
void dsf_attn(const float* q, const void* ring, size_t sstride, const void* pages, int ratio, const int* sel, int kvt, const float* sink,
              float* out, float* part, int T, const Meta* m, cudaStream_t st);
// out[t][g * n + i] = x[g][t][i]: the grouped output projection's 8 groups side by side
void dsf_group_cat(const float* x, float* out, int T, int n, cudaStream_t st);

// routing: per token sqrt(softplus(l)) of the 384 router logits, the 6 best with bias b (bv for image tokens), weights
// their scores over the sum times scale; then the resident experts' plan (as op_moe_plan)
void dsf_route(const float* lg, const float* b, const float* bv, float scale, int T, int* ids, float* wts, const int* slot, int* ng,
               int* gslot, int* off, int* rows, int* pos, int* nmiss, const Meta* m, cudaStream_t st);
// the same for the DSpark drafter's blocks: the 3 best of 128, no image bias
constexpr int DSF_SNE = 128, DSF_SMK = 3;
void dsf_spark_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
                     int* rows, int* pos, int* nmiss, const Meta* m, cudaStream_t st);
// SwiGLU with the clamps: silu(min(g, c)) clamp(u, -c, c); rows of [gate 2304 | up 2304] into h rows of 2304, or (two
// buffers) g *= .. in place
void dsf_swiglu_rows(const float* gu, float* h, int rows, float c, cudaStream_t st);
void dsf_swiglu(float* g, const float* u, size_t n, float c, cudaStream_t st);
// a long step's: the routing alone; a lot's output rows yd added to the sums z of its nu tokens tok, token u's (assignment, row)
// pairs ent[start[u]] .. ent[start[u + 1]]; n rows of 5120 in host memory added to the rows idx of z
void dsf_topk(const float* lg, const float* b, const float* bv, float scale, int T, int* ids, float* wts, const Meta* m, cudaStream_t st);
void dsf_lot_sum(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* z, int nu, cudaStream_t st);
void dsf_add_rows(float* z, const float* y, const int* idx, int n, cudaStream_t st);
// yg[t] = sum over the token's resident experts k of wts * yd[pos]
void dsf_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st);
void dsf_spark_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st);   // 3 a token

// ---- DSpark, the drafter (rt/dsf.h Model::spark_*)
constexpr int DSF_SBS = 5, DSF_SMR = 256;   // a draft block's rows, the Markov head's rank
// out[t * ldo ..] = the mean of R[t]'s 4 copies (its target rows: the input of layers 37 .. 39)
void dsf_hc_mean(const float* R, float* out, int ldo, int T, cudaStream_t st);
// the block attention: row t (its segment m->tseg[t]'s block, rows m->s0 .. + DSF_SBS at positions s + 1 .., s = the
// position before the block's first row), 64 heads of 512 over one K = V: the segment's window of target latents
// (positions max(0, s - 127) .. s, of the slot's ring: ring + slot * sstride + (pos % RING) * 512) and the block's own
// rows kb; softmax with a learned sink per head; out group-major as dsf_attn's
void dsf_spark_attn(const float* q, const void* ring, size_t sstride, int kvt, const float* kb, const float* sink, float* out, int T,
                    const Meta* m, cudaStream_t st);
// the Markov head's step i over n drafting segments (ids rows of DSF_SBS + 1: the token after the block's position, then
// the drafts): e[g] = m1 row (bf16, or f16 if f16; 256) of ids[g][i]; then with bias[g] = m2 . e[g]: ids[g][i + 1] = argmax of logits
// row g * DSF_SBS + i plus bias[g] (the first on ties), cf[g][i] = sigmoid(conf . [xc row | e[g]])
void dsf_spark_embed(const void* m1, int f16, const int* ids, int i, float* e, int n, cudaStream_t st);
void dsf_spark_pick(const float* logits, const float* bias, const float* xc, const float* e, const float* conf, int i, int* ids, float* cf,
                    int nv, int n, cudaStream_t st);
// Engram: kv rows of [key 4 x 5120 | value 5120]; per copy c a gate sigmoid(signed sqrt(RMSNorm(R_c) . RMSNorm(key_c) .
// g_c / sqrt(5120))), 0 for image tokens; R_c += gate value
void dsf_engram(float* R, const float* kv, const float* g, float eps, int T, const Meta* m, cudaStream_t st);

// ---- DeepSeek's vision encoder (rt/dsf_vision.h): f16 activations, f32 sums and residual; 16 heads of 64, width 1024
// an RGB image (h x w, multiples of 14) as f16 rows of 14 x 14 patches in raster order, (v / 255 - 0.5) / 0.5 rounded to
// bf16, [3][14][14] padded to 608, each twice (1216 wide: for split weights)
void dsf_vis_patches(const uint8_t* img, int h, int w, void* out, cudaStream_t st);
// y (f16) = RMSNorm(x; w), rows of 1024
void dsf_vis_rms(const float* x, const float* w, void* y, int rows, float eps, cudaStream_t st);
// the 2-D rotary embedding on q and k of f16 rows [q | k | v] of 3 x 1024: pairs (i, i + 32) of a head, turned by the
// patch's row (i < 16) or column (px a row), base 10000 over 32
void dsf_vis_rope(void* qkv, int n, int px, cudaStream_t st);
// h = silu(g) u of f16 rows [gate 2816 | up 2816] into rows of 2816
void dsf_vis_swiglu(const void* gu, void* h, int n, cudaStream_t st);
// the aligner's 3 x 3 merge of the zero-padded py x px grid of f16 rows of 1024: a row of [channel][ky][kx] per block, raster
void dsf_vis_unfold(const void* x, int px, int py, void* out, cudaStream_t st);
// y (f16) = GELU(x), the erf form
void dsf_gelu_h(const float* x, void* y, size_t n, cudaStream_t st);
