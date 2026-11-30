#pragma once
// GPU ops of Inkling 2 Mini (rt/ink.cu), beside rt/ops.h's. f32 activations, row-major [rows][n]; every op reads the
// step's varying sizes from its Meta, so a captured graph serves every later step with the same token count.
// Inkling uses Meta's pos, slots, segments and page tables.
#include "ops.h"
#include "../cuda/fbcu.h"

// rows of the convolution ring a slot keeps per visit: a token reads the 3 inputs before it, a step writes its last
// INK_NCR at their positions (mod INK_NCR), so a rejected draft's rows are overwritten before they are read
constexpr int INK_NCR = 16;

// RMSNorm weights of a mix's outputs (w[0] null: none), with their epsilon
struct InkNorm {
    const float* w[3];
    float eps;
};
// a window visit's K and V rows: a ring a slot of INK_RING positions (the window and a step's tokens), each row K then V
constexpr int INK_RING = 1024 + MT;
// where a visit's K and V rows are, format kvt: a window visit's (rstride > 0) at kv + slot * rstride + (pos % INK_RING)
// * 2 * KVD; a global visit's in the pages, page p at kv + p * npv * 2 * KP * KVD, its K rows then V rows at index vi
struct InkKV {
    void* kv;
    size_t rstride;
    int npv, vi, kvt;
};

// attention over the depth: out[q][t] = sum_s softmax_s(n_s . query_q / sqrt(D)) n_s, n_s the RMS-normed states
// (blocks[b][t] for b < nb, bstride elements apart, then cur[t]); out's nq outputs are ostride elements apart, each
// RMS-normed with nw.w[q] if nw.w[0]
void ink_mix(const float* blocks, int nb, size_t bstride, const float* cur, const float* query, int nq, float* out, size_t ostride, InkNorm nw,
             int T, cudaStream_t st);
// a loop gate's input cat[t] = [rms(x[t]) | rms(msg[t])]; its output x[t] = x - tanh(f) x + tanh(g) msg (gf rows of
// gain then forget), RMS-normed with nw if given
void ink_gate_in(const float* x, const float* msg, float* cat, int T, cudaStream_t st);
void ink_gate_out(float* x, const float* msg, const float* gf, const float* nw, float eps, int T, cudaStream_t st);
// the same for decode rows (T <= INK_GTM), nc gates at once in three kernels: y[c] = gate(x[c], m[c]) with bf16
// weights (wd [RANK][2 D] down rows, wg [2 D][RANK] gain then forget rows), RMS-normed with nw[c]; only y[0] may be
// x[0]. dn: 3 T RANK floats, gss: 3 T 4 D / INK_GU
constexpr int INK_GTM = 32, INK_GU = 64;   // rows at most; the up kernel's threads a block
struct InkGates {
    const float* x[3];
    float* y[3];
    const float* m[3];
    const void* wd[3];
    const void* wg[3];
    const float* nw[3];
};
void ink_gates(const InkGates& gt, int nc, float* dn, float* gss, float eps, int T, cudaStream_t st);
// n elements from f32 (st 0) or bf16 (st 2) to f16 (dt 1) or bf16 (dt 2)
void ink_to16(const void* src, int st, void* dst, int dt, size_t n, cudaStream_t s);
// The causal short convolutions of C channels: (x[t][c] + sum_k w[c][k] in(t - 3 + k) + sum_lag taps[t][h][lag]
// in(t - lag)) scale, in(t - j) = x[t - j] inside the token's segment, else the slot's ring row of position pos - j
// (ring + slot * rstride + (p % INK_NCR) * NCH + the channel's offset: k, v, the attention's output, the FFN's).
// k and v (global layers: with the input taps kt, vt) into the KV, k clipped (clip(x, t) = x min(1, t / |x|)) and v
// RMS-normed per head; q heads clip(q qc, thr), r heads clip(r rc, rthr), both times tau on a global layer
// (1 + alpha ln(max(1, (pos + 1) / floor)))
void ink_kvq(const float* kr, const float* vr, const float* ring, size_t rstride, const float* kw, const float* vw, const float* kt, const float* vt,
             float scale, float* q, float* r, const float* qc, const float* rc, float thr, float rthr, float eps, bool global, float alpha, float floor_,
             InkKV kv, int T, const Meta* m, cudaStream_t st);
// attention of each query over its window (1024 positions) or, a global visit, every position before it: 24 heads
// over 8 KV heads of 128, logit = q . k / sqrt(128) + r_h . rel[d] - sink_h for a distance d < 1024, else - sink_h;
// a virtual sink logit 0. rel: [1024][16]; out rows of 24 x 128, times sigmoid(gate). With qa.q (a 32-span format
// without mins, decode rows) out is also quantized into qa as cu_quant would; true if it was
bool ink_attn(const float* q, const float* r, const float* sink, const float* rel, InkKV kv, bool global, const float* gate, float* out,
              int T, const Meta* m, CuAct qa, cudaStream_t st);
// the attention's output ao through its convolution into the stream: cur += y, or (a block's first layer) push = cur
// and cur = y
void ink_ores(const float* ao, const float* ring, size_t rstride, const float* w, float scale, float* cur, float* push, int T, const Meta* m,
              cudaStream_t st);
// routing: sigmoid scores, the best 8 of 128 by score + bias, their scores over the sum times scale times the expert's
// down scale ds (may be null); then the resident experts' plan (as op_moe_plan)
void ink_route(const float* lg, const float* b, float scale, const float* ds, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot,
               int* off, int* rows, int* pos, int* nmiss, cudaStream_t st);
// SiTU of each assignment's gate|up row (times its expert's scale gs, may be null): beta tanh(g / beta) sigmoid(g)
// lbeta tanh(u / lbeta), into h rows of FF
// and, with an activation format code (cu_act: span << 8 | min group; 0 none, span <= 128), the rows quantized into qa
// as cu_quant would
void ink_situ(const float* gu, float* h, const int* ids, const int* pos, const float* gs, float beta, float lbeta, int T, CuAct qa,
              int code, cudaStream_t st);
// yg[t] = sum over the token's resident experts k of wts * yd[pos], then through its convolution added to cur
void ink_fres(const float* yd, const int* pos, const float* wts, float* yg, const float* ring, size_t rstride, const float* w, float scale,
              float* cur, int T, const Meta* m, cudaStream_t st);
// each segment's last INK_NCR rows of the raw k, v, the attention's output and the FFN's into its slot's ring rows
// (ring at the visit's rows), after the visit read them
void ink_keep(const float* k, const float* v, const float* ao, const float* yg, float* ring, size_t rstride, int T, const Meta* m, cudaStream_t st);
// logits = cap tanh(x / cap) for the first nvu of each row of nv, -inf after (the padding)
void ink_softcap(float* lg, int rows, int nv, int nvu, float cap, cudaStream_t st);
// Y[M][N] = X[M][K] W[N][K]^T with f32 weights, tiled for many rows (K % 16 == 0)
void ink_sgemm(const float* W, const float* X, float* Y, int M, int N, int K, cudaStream_t st);
// the same for few outputs and rows (the router, the sinks), weights wt 0 f32, 1 f16, 2 bf16 (K % 8 == 0)
void ink_gemv_n(const void* W, int wt, const float* X, float* Y, int M, int N, int K, cudaStream_t st);
// ---- DSpark (rt/ink.h, Model::spark_*). Its draft steps: nseg segments of SBS rows (s0, sn, sslot, pos, the page
// tables); its Markov drafts and their probabilities position-major, did[i * INK_NDM + segment]
constexpr int INK_NDM = MS / 8;   // drafting segments a step (blocks of 8)
// the feature mixes out[j][t] = RMSNorm(sum_f w[j][f] feat[f][t]) n[j] for j < nj (features fstride, outputs ostride
// elements apart)
struct InkMix {
    const float* w[4];
    const float* n[4];
};
void ink_smix(const float* feat, size_t fstride, InkMix mx, int nj, float* out, size_t ostride, float eps, int T, cudaStream_t st);
// the step's rows' context K (RMS-normed per head with kn, rotated at the position) and V into the drafter's KV
void ink_skv(const float* k, const float* v, const float* kn, float eps, InkKV kv, int T, const Meta* m, cudaStream_t st);
// each segment's last INK_NCR rows of f (D wide) into its slot's ring at their positions (mod INK_NCR)
void ink_skeep(const float* f, float* ring, int T, const Meta* m, cudaStream_t st);
// the draft rows' q (24 heads) and k (8): RMS-normed per head with qn, kn, rotated at their positions
void ink_sqk(float* q, float* k, const float* qn, const float* kn, float eps, int n, const Meta* m, cudaStream_t st);
// each draft block's attention: its rows over the context before it (window: the last SWIN - 1 positions, else every
// one) and over all of the block's own rows; o rows of 24 x 128
// (its keys split over up to INK_SSPLIT / nd blocks a draft block and KV head; part: INK_SSPLIT AKV SBS 24 130 floats)
constexpr int INK_SSPLIT = 16;
void ink_sattn(const float* q, const float* k, const float* v, InkKV kv, bool window, float* o, int nd, const Meta* m, float* part,
               cudaStream_t st);
// the Markov head's input at block position i: [state | W1[the draft before] | the block's hidden row i | f_rnn of
// the position before the block] (state zero at i = 1); then its gates: state = c + sigmoid(g) (state - c), c =
// tanh(.), mk = tanh(.); then col = cap tanh((logits of row i + bias + b2) / cap) over the first NVU
void ink_sjoint(const float* state, const void* w1, const int* did, int i, const float* hidden, const float* fring, float* joint, int nd,
                const Meta* m, cudaStream_t st);
void ink_sgate(const float* jo, const float* jb, float* state, float* mk, int i, int nd, cudaStream_t st);
void ink_scol(const float* logits, float* bias, const float* b2, float cap, int i, int nd, cudaStream_t st);
// the same over each block's candidates: the draft rows' logits + b2 (ink_sbias: -inf past NVU, n rows of NV), their
// candidates (op_sample_cand: cval, cidx, ccnt, ccap a row), then a step's col for those only (W_2 bf16 [NVU][SMR],
// mk [nd][SMR]) and its best, did[i INK_NDM + g], with its probability over the candidates, conf[i INK_NDM + g]
void ink_sbias(float* logits, const float* b2, int n, cudaStream_t st);
void ink_spick(const float* cval, const int* cidx, const int* ccnt, int ccap, const void* w2, const float* mk, float cap, int i, int* did,
               float* conf, int nd, cudaStream_t st);
// cu_gemv_grouped for bf16 experts (fbcu has no kernel for them), on f32 activation rows X
void ink_gemv_bf16_grouped(const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows, int gmax,
                           const float* X, float* Y, int N, int K, cudaStream_t st);
