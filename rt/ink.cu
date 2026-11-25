// GPU ops of Inkling 2 Mini (rt/ink_ops.h). A visit is about twenty launches: the fused kernels below and the GEMVs.
#include "ink_ops.h"
#include "../model/inkling-2-mini.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {

using namespace ink;
constexpr int G = AH / AKV;   // query heads a KV head
constexpr int AW = 8;         // attention warps a block
constexpr int ATT_T = 32;     // tokens a step from which attention runs in query tiles

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// the sums over the block of n values a thread (n <= N), in every thread's v
template <int N> __device__ void block_sums(float* v, int n) {
    __shared__ float s[32][N];
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    for (int i = 0; i < n; i++)
        v[i] = warp_sum(v[i]);
    __syncthreads();
    if (!l)
        for (int i = 0; i < n; i++)
            s[w][i] = v[i];
    __syncthreads();
    for (int i = 0; i < n; i++) {
        float a = 0;
        for (int k = 0; k < nw; k++)
            a += s[k][i];
        v[i] = a;
    }
    __syncthreads();
}

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

__device__ __forceinline__ float ldk(const void* p, size_t i, int t) {
    if (t == KV_F16)
        return __half2float(((const __half*)p)[i]);
    if (t == KV_BF16)
        return __bfloat162float(((const __nv_bfloat16*)p)[i]);
    return ((const float*)p)[i];
}

__device__ __forceinline__ void stk(void* p, size_t i, int t, float v) {
    if (t == KV_F16)
        ((__half*)p)[i] = __float2half(v);
    else if (t == KV_BF16)
        ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else
        ((float*)p)[i] = v;
}

// ---- depth mix, loop gates

constexpr int MO = (3 * D + 511) / 512;   // the mix's outputs a thread (512 threads, up to 3 normed outputs)

// one block of 512 a token: each warp a state's sum of squares or a state . query dot (over D, lanes striding), then
// the softmax weights and the mix; an output with a norm weight is RMS-normed with it
__global__ void k_mix(const float* blocks, int nb, size_t bstride, const float* cur, const float* query, int nq, float* out, size_t ostride,
                      InkNorm nw, int T) {
    __shared__ float red[6 * 5], p[4][6];
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31, ns = nb + 1, np = ns * (1 + nq);
    if (t >= T)
        return;

    auto state = [&](int s) { return (s < nb ? blocks + s * bstride : cur) + (size_t)t * D; };
    for (int k = w; k < np; k += blockDim.x >> 5) {
        const int st = k % ns, q = k / ns;   // q 0: the sum of squares, else query q - 1
        const float* x = state(st);
        const float* y = q ? query + (q - 1) * D : x;
        float a = 0;
        for (int i = l; i < D; i += 32)
            a += x[i] * y[i];
        a = warp_sum(a);
        if (!l)
            red[k] = a;
    }
    __syncthreads();

    if (threadIdx.x < nq) {
        const int q = threadIdx.x;
        float mx = -INFINITY, sum = 0, e[6];
        for (int st = 0; st < ns; st++) {
            e[st] = red[(1 + q) * ns + st] * rsqrtf(red[st] / D + 1e-6f) * rsqrtf((float)D);
            mx = fmaxf(mx, e[st]);
        }
        for (int st = 0; st < ns; st++)
            sum += e[st] = expf(e[st] - mx);
        for (int st = 0; st < ns; st++)
            p[q][st] = e[st] / sum * rsqrtf(red[st] / D + 1e-6f);
    }
    __syncthreads();

    if (!nw.w[0]) {
        for (int i = threadIdx.x; i < nq * D; i += blockDim.x) {
            const int q = i / D, d = i % D;
            float a = 0;
            for (int st = 0; st < ns; st++)
                a += p[q][st] * state(st)[d];
            out[q * ostride + (size_t)t * D + d] = a;
        }
        return;
    }

    float o[MO], ss[3] = { 0, 0, 0 };
    for (int k = 0; k < MO; k++) {
        const int i = threadIdx.x + k * 512, q = i / D, d = i % D;
        o[k] = 0;
        if (q < nq) {
            for (int st = 0; st < ns; st++)
                o[k] += p[q][st] * state(st)[d];
            ss[q] += o[k] * o[k];
        }
    }
    block_sums<3>(ss, 3);
    for (int k = 0; k < MO; k++) {
        const int i = threadIdx.x + k * 512, q = i / D, d = i % D;
        if (q < nq)
            out[q * ostride + (size_t)t * D + d] = o[k] * rsqrtf(ss[q] / D + nw.eps) * nw.w[q][d];
    }
}

__global__ void k_gate_in(const float* x, const float* msg, float* cat, int T) {
    const int t = blockIdx.x;
    if (t >= T)
        return;

    const float *a = x + (size_t)t * D, *b = msg + (size_t)t * D;
    float v[2] = { 0, 0 };
    for (int i = threadIdx.x; i < D; i += 256) {
        v[0] += a[i] * a[i];
        v[1] += b[i] * b[i];
    }
    block_sums<2>(v, 2);
    const float sa = rsqrtf(v[0] / D + 1e-6f), sb = rsqrtf(v[1] / D + 1e-6f);
    float* c = cat + (size_t)t * 2 * D;
    for (int i = threadIdx.x; i < D; i += 256) {
        c[i] = a[i] * sa;
        c[D + i] = b[i] * sb;
    }
}

// x = x - tanh(f) x + tanh(g) msg (gf rows: gain, then forget), then RMS-normed with nw (if given)
__global__ void k_gate_out(float* x, const float* msg, const float* gf, const float* nw, float eps, int T) {
    const int t = blockIdx.x;
    if (t >= T)
        return;

    float* r = x + (size_t)t * D;
    const float* m = msg + (size_t)t * D;
    const float* g = gf + (size_t)t * 2 * D;
    float o[D / 256], ss[1] = { 0 };
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        o[k] = r[i] - tanhf(g[D + i]) * r[i] + tanhf(g[i]) * m[i];
        ss[0] += o[k] * o[k];
    }
    if (nw)
        block_sums<1>(ss, 1);
    const float s = nw ? rsqrtf(ss[0] / D + eps) : 1.f;
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        r[i] = nw ? o[k] * s * nw[i] : o[k];
    }
}

// ---- short convolutions (the ring holds raw inputs, NCH floats a row)

// the input j tokens before token t (j > 0): its row of x inside the segment, else the slot's ring row of that position
__device__ __forceinline__ float conv_in(const float* x, int ld, const float* ring, size_t rstride, int t, int j, const Meta* m, int c) {
    const int g = m->tseg[t];
    if (t - j >= m->s0[g])
        return x[(size_t)(t - j) * ld + c];
    const int p = m->pos[t] - j;
    return p < 0 ? 0.f : ring[m->sslot[g] * rstride + (size_t)(p % INK_NCR) * NCH + c];
}

// (x + sum_k w[k] in(t - 3 + k) + sum_lag tap[lag] in(t - lag)) scale, in(0) = x
__device__ __forceinline__ float conv(const float* x, int ld, const float* ring, size_t rstride, int t, const Meta* m, int c, const float* w,
                                      const float* tap, float scale) {
    float in[NC];
    in[0] = x[(size_t)t * ld + c];
    for (int j = 1; j < NC; j++)
        in[j] = conv_in(x, ld, ring, rstride, t, j, m, c);
    float s = in[0];
    for (int k = 0; k < NC; k++)
        s += w[c * NC + k] * in[NC - 1 - k];
    if (tap)
        for (int lag = 0; lag < NC; lag++)
            s += tap[lag] * in[lag];
    return s * scale;
}

// every segment's last INK_NCR rows of k, v, the attention's output and the FFN's into the slot's ring (after the visit
// read them)
__global__ void k_keep(const float* k, const float* v, const float* ao, const float* yg, float* ring, size_t rstride, int T, const Meta* m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * NCH)
        return;

    const int t = (int)(i / NCH), c = (int)(i % NCH), g = m->tseg[t];
    if (t < m->s0[g] + m->sn[g] - INK_NCR)
        return;
    const float x = c < KVD ? k[(size_t)t * KVD + c] : c < 2 * KVD ? v[(size_t)t * KVD + c - KVD]
                  : c < 2 * KVD + D ? ao[(size_t)t * D + c - 2 * KVD] : yg[(size_t)t * D + c - 2 * KVD - D];
    ring[m->sslot[g] * rstride + (size_t)(m->pos[t] % INK_NCR) * NCH + c] = x;
}

// ---- attention inputs, KV, attention

__device__ __forceinline__ size_t kv_at(const Meta* m, int g, int p, const InkKV& c, int which) {
    if (c.rstride)
        return m->sslot[g] * c.rstride + ((size_t)(p % INK_RING) * 2 + which) * KVD;
    const int pg = m->page[m->poff[g] + p / KP];
    return (((size_t)pg * c.npv + c.vi) * 2 + which) * KP * KVD + (size_t)(p % KP) * KVD;
}

// a block of 256 a token, a warp a head: k and v through their convolutions (with input taps on a global layer), k
// clipped, v RMS-normed, both into the KV; then q clipped (times tau) and r clipped (times tau)
__global__ void k_kvq(const float* kr, const float* vr, const float* ring, size_t rstride, const float* kw, const float* vw, const float* kt,
                      const float* vt, float scale, float* q, float* r, const float* qc, const float* rc, float thr, float rthr, float eps,
                      bool global, float alpha, float floor_, InkKV c, int T, const Meta* m) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (t >= T)
        return;

    const int g = m->tseg[t];
    {
        float kk[4], vv[4], sk = 0, sv = 0;
        for (int i = 0; i < 4; i++) {
            const int ch = w * HD + l + 32 * i;
            kk[i] = conv(kr, KVD, ring, rstride, t, m, ch, kw, kt ? kt + ((size_t)t * AKV + w) * NC : nullptr, scale);
            vv[i] = conv(vr, KVD, ring + KVD, rstride, t, m, ch, vw, vt ? vt + ((size_t)t * AKV + w) * NC : nullptr, scale);
            sk += kk[i] * kk[i];
            sv += vv[i] * vv[i];
        }
        const float fk = thr / fmaxf(sqrtf(warp_sum(sk)), thr), fv = rsqrtf(warp_sum(sv) / HD + eps);
        const size_t ko = kv_at(m, g, m->pos[t], c, 0) + w * HD, vo = kv_at(m, g, m->pos[t], c, 1) + w * HD;
        for (int i = 0; i < 4; i++) {
            stk(c.kv, ko + l + 32 * i, c.kvt, kk[i] * fk);
            stk(c.kv, vo + l + 32 * i, c.kvt, vv[i] * fv);
        }
    }

    const float tau = global ? 1.f + alpha * logf(fmaxf(1.f, (m->pos[t] + 1) / floor_)) : 1.f;
    for (int h = w; h < AH; h += 8) {
        float* x = q + ((size_t)t * AH + h) * HD;
        float a[4], ss = 0;
        for (int i = 0; i < 4; i++) {
            a[i] = x[l + 32 * i] * qc[h * HD + l + 32 * i];
            ss += a[i] * a[i];
        }
        const float f = thr / fmaxf(sqrtf(warp_sum(ss)), thr) * tau;
        for (int i = 0; i < 4; i++)
            x[l + 32 * i] = a[i] * f;

        float* y = r + ((size_t)t * AH + h) * NREL;
        const float b = l < NREL ? y[l] * rc[h * NREL + l] : 0.f;
        const float fr = rthr / fmaxf(sqrtf(warp_sum(b * b)), rthr) * tau;
        if (l < NREL)
            y[l] = b * fr;
    }
}

// a block (AW warps) a token and KV head: its G query heads; the keys spread over the warps, an online softmax each,
// merged at the end with the virtual sink; out times sigmoid(gate)
__global__ void k_attn(const float* q, const float* r, const float* sink, const float* rel, InkKV c, bool global, const float* gate, float* out,
                       int T, const Meta* m) {
    __shared__ float tab[G][EXT];
    __shared__ float wm[AW][G], wl[AW][G], wacc[AW][G][HD];
    const int t = blockIdx.x, kh = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (t >= T)
        return;

    const int p = m->pos[t], g = m->tseg[t];
    const int j0 = global ? 0 : max(0, p - WIN + 1), nd = min(EXT, p + 1);
    for (int i = threadIdx.x; i < G * nd; i += blockDim.x) {   // the bias by distance, less the sink
        const int h = kh * G + i / nd, d = i % nd;
        const float* rr = r + ((size_t)t * AH + h) * NREL;
        float s = 0;
        for (int k = 0; k < NREL; k++)
            s += rr[k] * rel[d * NREL + k];
        tab[i / nd][d] = s - sink[(size_t)t * AH + h];
    }
    __syncthreads();

    float qv[G][4];
    for (int h = 0; h < G; h++)
        for (int i = 0; i < 4; i++)
            qv[h][i] = q[((size_t)t * AH + kh * G + h) * HD + l + 32 * i] * rsqrtf((float)HD);
    float mx[G], ls[G], acc[G][4];
    for (int h = 0; h < G; h++) {
        mx[h] = -INFINITY;
        ls[h] = 0;
        for (int i = 0; i < 4; i++)
            acc[h][i] = 0;
    }

    for (int j = j0 + w; j <= p; j += AW) {
        const size_t ko = kv_at(m, g, j, c, 0) + kh * HD, vo = kv_at(m, g, j, c, 1) + kh * HD;
        float kk[4], vv[4];
        for (int i = 0; i < 4; i++) {
            kk[i] = ldk(c.kv, ko + l + 32 * i, c.kvt);
            vv[i] = ldk(c.kv, vo + l + 32 * i, c.kvt);
        }
        const int d = p - j;
        for (int h = 0; h < G; h++) {
            float s = 0;
            for (int i = 0; i < 4; i++)
                s += qv[h][i] * kk[i];
            s = warp_sum(s) + (d < EXT ? tab[h][d] : -sink[(size_t)t * AH + kh * G + h]);
            const float nm = fmaxf(mx[h], s), a = expf(mx[h] - nm), b = expf(s - nm);
            ls[h] = ls[h] * a + b;
            for (int i = 0; i < 4; i++)
                acc[h][i] = acc[h][i] * a + b * vv[i];
            mx[h] = nm;
        }
    }

    for (int h = 0; h < G; h++) {
        if (!l) {
            wm[w][h] = mx[h];
            wl[w][h] = ls[h];
        }
        for (int i = 0; i < 4; i++)
            wacc[w][h][l + 32 * i] = acc[h][i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) {
        const int h = i / HD, e = i % HD;
        float M = 0;   // the virtual sink's logit
        for (int k = 0; k < AW; k++)
            M = fmaxf(M, wm[k][h]);
        float L = expf(-M), A = 0;
        for (int k = 0; k < AW; k++) {
            if (wm[k][h] == -INFINITY)
                continue;
            const float f = expf(wm[k][h] - M);
            L += wl[k][h] * f;
            A += wacc[k][h][e] * f;
        }
        const size_t o = ((size_t)t * AH + kh * G + h) * HD + e;
        out[o] = A / L * sigm(gate[o]);
    }
}

// prompt chunks: a block of 256 a tile of QT consecutive queries of one segment and one KV head (QR = QT x G rows of
// a query and head), the keys in tiles of KT staged in shared memory (K and V in f16), per row an online softmax that
// starts from the virtual sink (max 0, sum 1). Scores: each thread 6 rows x 2 keys; the output: 6 rows x 4 dims
constexpr int QT = 16, KT = 64, QR = QT * G, KLD = HD + 2, SQ = HD + 4;
constexpr size_t ATT_SMEM = (size_t)QR * SQ * 4 + 2 * KT * KLD * 2 + (size_t)QR * (KT + 1) * 4 + QR * NREL * 4 + 3 * QR * 4;

// the block's tile: its segment and first row (false past the last tile)
__device__ bool attn_tile(const Meta* m, int b, int& g, int& r0) {
    for (g = 0; g < m->nseg; g++) {
        const int n = (m->sn[g] + QT - 1) / QT;
        if (b < n) {
            r0 = m->s0[g] + b * QT;
            return true;
        }
        b -= n;
    }
    return false;
}

__global__ void __launch_bounds__(256) k_attn_pf(const float* q, const float* r, const float* sink, const float* rel, InkKV c, bool global,
                                                const float* gate, float* out, const Meta* m) {
    extern __shared__ __align__(16) uint8_t smem[];
    float(*sq)[SQ] = (float(*)[SQ])smem;
    __half(*sk)[KLD] = (__half(*)[KLD])(smem + (size_t)QR * SQ * 4);
    __half(*sv)[KLD] = sk + KT;
    float(*ss)[KT + 1] = (float(*)[KT + 1])(sv + KT);
    float(*sr)[NREL] = (float(*)[NREL])(ss + QR);
    float *sm = (float*)(sr + QR), *sl = sm + QR, *sa = sl + QR;
    int g, r0;
    if (!attn_tile(m, blockIdx.x, g, r0))
        return;
    const int kh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nq = min(QT, m->s0[g] + m->sn[g] - r0), P0 = m->pos[r0];

    for (int i = tid; i < QR * HD; i += 256) {   // rows: query i / (G HD), head i / HD % G
        const int qi = i / (G * HD), h = i / HD % G, d = i % HD;
        sq[qi * G + h][d] = qi < nq ? q[((size_t)(r0 + qi) * AH + kh * G + h) * HD + d] * rsqrtf((float)HD) : 0.f;
    }
    for (int i = tid; i < QR * NREL; i += 256) {
        const int qi = i / (G * NREL), h = i / NREL % G, k = i % NREL;
        sr[qi * G + h][k] = qi < nq ? r[((size_t)(r0 + qi) * AH + kh * G + h) * NREL + k] : 0.f;
    }
    for (int i = tid; i < QR; i += 256) {
        sm[i] = 0;   // the sink's logit and its exp
        sl[i] = 1;
    }

    const int rg = tid >> 5, kp = tid & 31;     // scores: rows 6 rg .. + 5, keys 2 kp, 2 kp + 1
    const int dg = tid & 31, og = tid >> 5;     // output: dims 4 dg .. + 3, rows 6 og .. + 5
    float acc[6][4] = {};
    const int j0 = global ? 0 : max(0, P0 - WIN + 1), j1 = P0 + nq - 1;
    for (int k0 = j0; k0 <= j1; k0 += KT) {
        __syncthreads();
        for (int kk = w; kk < KT; kk += 8) {   // a warp a key row: one address, 4 elements a lane
            const int j = k0 + kk;
            const size_t ko = j <= j1 ? kv_at(m, g, j, c, 0) + kh * HD : 0, vo = j <= j1 ? kv_at(m, g, j, c, 1) + kh * HD : 0;
            for (int i = 0; i < 4; i++) {
                const int e = lane + 32 * i;
                sk[kk][e] = __float2half(j <= j1 ? ldk(c.kv, ko + e, c.kvt) : 0.f);
                sv[kk][e] = __float2half(j <= j1 ? ldk(c.kv, vo + e, c.kvt) : 0.f);
            }
        }
        __syncthreads();

        {
            float sc[6][2] = {};
            for (int e = 0; e < HD; e += 2) {
                const float2 k0v = __half22float2(*(const __half2*)&sk[2 * kp][e]), k1v = __half22float2(*(const __half2*)&sk[2 * kp + 1][e]);
                for (int i = 0; i < 6; i++) {
                    const float2 qv = *(const float2*)&sq[6 * rg + i][e];
                    sc[i][0] += qv.x * k0v.x + qv.y * k0v.y;
                    sc[i][1] += qv.x * k1v.x + qv.y * k1v.y;
                }
            }
            for (int i = 0; i < 6; i++)
                for (int u = 0; u < 2; u++) {
                    const int row = 6 * rg + i, kk = 2 * kp + u, qi = row / G, j = k0 + kk, pq = P0 + qi, dist = pq - j;
                    float v = -INFINITY;
                    if (qi < nq && j <= pq && (global || dist < WIN)) {
                        v = sc[i][u] - sink[(size_t)(r0 + qi) * AH + kh * G + row % G];
                        if (dist < EXT) {
                            const float* rb = rel + (size_t)dist * NREL;
                            for (int x = 0; x < NREL; x++)
                                v += sr[row][x] * rb[x];
                        }
                    }
                    ss[row][kk] = v;
                }
        }
        __syncthreads();

        for (int row = w; row < QR; row += 8) {   // the online softmax: a warp a row, 2 keys a lane
            const float v0 = ss[row][lane], v1 = ss[row][lane + 32];
            float tm = fmaxf(v0, v1);
            for (int o = 16; o; o >>= 1)
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            const float m2 = fmaxf(sm[row], tm);
            const float p0 = v0 == -INFINITY ? 0.f : expf(v0 - m2), p1 = v1 == -INFINITY ? 0.f : expf(v1 - m2);
            const float ps = warp_sum(p0 + p1);
            ss[row][lane] = p0;
            ss[row][lane + 32] = p1;
            if (!lane) {
                sa[row] = expf(sm[row] - m2);
                sl[row] = sl[row] * sa[row] + ps;
                sm[row] = m2;
            }
        }
        __syncthreads();

        for (int i = 0; i < 6; i++)
            for (int u = 0; u < 4; u++)
                acc[i][u] *= sa[6 * og + i];
        const int kn = min(KT, j1 - k0 + 1);
        for (int kk = 0; kk < kn; kk++) {
            const float2 va = __half22float2(*(const __half2*)&sv[kk][4 * dg]), vb = __half22float2(*(const __half2*)&sv[kk][4 * dg + 2]);
            for (int i = 0; i < 6; i++) {
                const float pv = ss[6 * og + i][kk];
                acc[i][0] += pv * va.x;
                acc[i][1] += pv * va.y;
                acc[i][2] += pv * vb.x;
                acc[i][3] += pv * vb.y;
            }
        }
    }

    __syncthreads();
    for (int i = 0; i < 6; i++) {
        const int row = 6 * og + i, qi = row / G, h = row % G;
        if (qi < nq)
            for (int u = 0; u < 4; u++) {
                const size_t o = ((size_t)(r0 + qi) * AH + kh * G + h) * HD + 4 * dg + u;
                out[o] = acc[i][u] / sl[row] * sigm(gate[o]);
            }
    }
}

// the attention's output through its convolution into the stream: a block's first layer pushes the stream as a block
// input (push, may be null) and restarts it from the result; the others add it
__global__ void k_ores(const float* ao, const float* ring, size_t rstride, const float* w, float scale, float* cur, float* push, int T,
                       const Meta* m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const int t = (int)(i / D), c = (int)(i % D);
    const float y = conv(ao, D, ring, rstride, t, m, c, w, nullptr, scale);
    if (push) {
        push[i] = cur[i];
        cur[i] = y;
    } else {
        cur[i] += y;
    }
}

// ---- MoE

// one block of up to RT threads: each warp the best TOPK of a token's sigmoid scores (by score + bias), their scores over
// the sum times scale times the expert's down scale; then the resident experts' plan (as rt/dsf.cu's: groups in
// ascending id, their rows, pos per assignment), the first NE threads an expert
constexpr int RT = 1024;

__global__ void __launch_bounds__(RT) k_route(const float* lg, const float* b, float scale, const float* ds, int T, int* ids, float* wts,
                                             const int* slot, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss) {
    __shared__ int cnt[NE], sc[NE], base[NE], miss;
    const int lane = threadIdx.x & 31, e = threadIdx.x;
    for (int t = threadIdx.x >> 5; t < T; t += blockDim.x >> 5) {
        float s[NE / 32], v[NE / 32];
        for (int j = 0; j < NE / 32; j++) {
            const int x = j * 32 + lane;
            s[j] = sigm(lg[(size_t)t * NE + x]);
            v[j] = s[j] + b[x];
        }

        float top[TOPK];
        int ix[TOPK];
        for (int k = 0; k < TOPK; k++) {
            float bvv = -INFINITY, bs = 0;
            int bi = 1 << 30;
            for (int j = 0; j < NE / 32; j++)
                if (v[j] > bvv) {
                    bvv = v[j];
                    bs = s[j];
                    bi = j * 32 + lane;
                }
            for (int o = 16; o; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bvv, o), os = __shfl_xor_sync(0xffffffffu, bs, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bvv || (ov == bvv && oi < bi)) {
                    bvv = ov;
                    bs = os;
                    bi = oi;
                }
            }

            top[k] = bs;
            ix[k] = bi;
            if ((bi & 31) == lane)
                v[bi >> 5] = -INFINITY;
        }

        if (!lane) {
            float sum = 0;
            for (int k = 0; k < TOPK; k++)
                sum += top[k];
            for (int k = 0; k < TOPK; k++) {
                ids[t * TOPK + k] = ix[k];
                wts[t * TOPK + k] = top[k] / fmaxf(sum, 1e-20f) * scale * (ds ? ds[ix[k]] : 1.f);
            }
        }
    }

    const int n = T * TOPK;
    if (e < NE)
        cnt[e] = 0;
    if (!e)
        miss = 0;
    __syncthreads();
    for (int i = e; i < n; i += blockDim.x) {
        if (slot[ids[i]] >= 0)
            atomicAdd(&cnt[ids[i]], 1);
        else
            atomicAdd(&miss, 1);
    }

    __syncthreads();
    if (!e)
        *nmiss = miss;
    if (e < NE)
        sc[e] = cnt[e] * 1024 + (cnt[e] > 0);   // inclusive scan of (rows, groups) packed
    __syncthreads();
    for (int o = 1; o < NE; o <<= 1) {
        const int v = e < NE && e >= o ? sc[e - o] : 0;
        __syncthreads();
        if (e < NE)
            sc[e] += v;
        __syncthreads();
    }

    if (e < NE) {
        const int ex = sc[e] - cnt[e] * 1024 - (cnt[e] > 0), g = ex & 1023, o = ex >> 10;
        base[e] = o;
        if (cnt[e]) {
            gslot[g] = slot[e];
            off[g] = o;
        }
        if (e == NE - 1) {
            *ng = sc[e] & 1023;
            off[sc[e] & 1023] = sc[e] >> 10;
        }
    }

    __syncthreads();
    for (int i = e; i < n; i += blockDim.x) {
        const int x = ids[i];
        if (slot[x] >= 0) {
            const int p = atomicAdd(&base[x], 1);
            rows[p] = i / TOPK;
            pos[i] = p;
        } else {
            pos[i] = -1;
        }
    }
}

__global__ void k_situ(const float* gu, float* h, const int* ids, const int* pos, const float* gs, float beta, float lbeta, int T) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * TOPK * FF)
        return;

    const int a = (int)(i / FF), c = (int)(i % FF), p = pos[a];
    if (p < 0)
        return;
    const float s = gs ? gs[ids[a]] : 1.f;
    const float gv = gu[(size_t)p * 2 * FF + c] * s, uv = gu[(size_t)p * 2 * FF + FF + c] * s;
    h[(size_t)p * FF + c] = beta * tanhf(gv / beta) * sigm(gv) * lbeta * tanhf(uv / lbeta);
}

__global__ void k_gather(const float* yd, const int* pos, const float* wts, float* y, int T) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const int t = (int)(i / D), d = (int)(i % D);
    float s = 0;
    for (int k = 0; k < TOPK; k++) {
        const int p = pos[t * TOPK + k];
        if (p >= 0)
            s += wts[t * TOPK + k] * yd[(size_t)p * D + d];
    }
    y[i] = s;
}

// the FFN's output through its convolution, added to the stream
__global__ void k_fres(const float* yg, const float* ring, size_t rstride, const float* w, float scale, float* cur, int T, const Meta* m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const int t = (int)(i / D), c = (int)(i % D);
    cur[i] += conv(yg, D, ring, rstride, t, m, c, w, nullptr, scale);
}

// Y[M][N] = X[M][K] W[N][K]^T, f32 weights, for many rows (M > 8): 64 x 64 tiles, K steps of 16, each thread 4 x 4
// outputs (K % 16 == 0)
__global__ void __launch_bounds__(256) k_sgemm(const float* W, const float* X, float* Y, int M, int N, int K) {
    __shared__ float sx[16][65], sw[16][65];
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64, tm = threadIdx.x / 16 * 4, tn = threadIdx.x % 16 * 4;
    float acc[4][4] = {};
    for (int k0 = 0; k0 < K; k0 += 16) {
        for (int i = threadIdx.x; i < 64 * 16; i += 256) {
            const int r = i / 16, k = i % 16;
            sx[k][r] = m0 + r < M ? X[(size_t)(m0 + r) * K + k0 + k] : 0.f;
            sw[k][r] = n0 + r < N ? W[(size_t)(n0 + r) * K + k0 + k] : 0.f;
        }
        __syncthreads();
        for (int k = 0; k < 16; k++) {
            float a[4], b[4];
            for (int i = 0; i < 4; i++) {
                a[i] = sx[k][tm + i];
                b[i] = sw[k][tn + i];
            }
            for (int i = 0; i < 4; i++)
                for (int j = 0; j < 4; j++)
                    acc[i][j] += a[i] * b[j];
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            if (m0 + tm + i < M && n0 + tn + j < N)
                Y[(size_t)(m0 + tm + i) * N + n0 + tn + j] = acc[i][j];
}

// bf16 experts (Q8's last layers): a block 8 output rows of group z (a warp each), its activation rows 4 at a time,
// each lane 8 weights a step (K % 8 == 0)
__global__ void k_gemv_bf16_g(const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
                              const float* X, float* Y, int N, int K) {
    const int z = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31, n = blockIdx.x * 8 + w;
    if (z >= *ng || n >= N)
        return;

    const __nv_bfloat16* wr = (const __nv_bfloat16*)(W + (size_t)gslot[z] * wstride + (size_t)n * ldw);
    const int p1 = off[z + 1];
    for (int pb = off[z]; pb < p1; pb += 4) {
        const int np = min(4, p1 - pb);
        const float* x[4];
        for (int r = 0; r < 4; r++)
            x[r] = X + (size_t)(r < np ? rows ? rows[pb + r] : pb + r : 0) * K;
        float acc[4] = {};
        for (int k = l * 8; k < K; k += 256) {
            const uint4 raw = *(const uint4*)(wr + k);
            const __nv_bfloat162* h2 = (const __nv_bfloat162*)&raw;
            float wf[8];
            for (int i = 0; i < 4; i++) {
                const float2 f = __bfloat1622float2(h2[i]);
                wf[2 * i] = f.x;
                wf[2 * i + 1] = f.y;
            }
            for (int r = 0; r < np; r++) {
                const float4 a = *(const float4*)(x[r] + k), b = *(const float4*)(x[r] + k + 4);
                acc[r] += wf[0] * a.x + wf[1] * a.y + wf[2] * a.z + wf[3] * a.w + wf[4] * b.x + wf[5] * b.y + wf[6] * b.z + wf[7] * b.w;
            }
        }
        for (int r = 0; r < np; r++) {
            const float s = warp_sum(acc[r]);
            if (!l)
                Y[(size_t)(pb + r) * N + n] = s;
        }
    }
}

__global__ void k_softcap(float* lg, int rows, int nv, int nvu, float cap) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * nv)
        return;

    lg[i] = (int)(i % nv) < nvu ? cap * tanhf(lg[i] / cap) : -INFINITY;
}

// ---- DSpark

static_assert(INK_NDM * SBS == MS, "drafting segments");
constexpr int SQR = SBS * G;   // a draft block's query rows of one KV head
constexpr int SKT = 32;        // its keys a tile
constexpr int JN = 2 * SMR + 2 * D;   // the Markov head's input

__device__ __forceinline__ void rope_pair(float& x0, float& x1, int d, int p) {   // NeoX: dims d and d + HD / 2
    float s, c;
    sincosf((float)p * powf(SROPE, -2.f * d / HD), &s, &c);
    const float a = x0 * c - x1 * s, b = x1 * c + x0 * s;
    x0 = a;
    x1 = b;
}

// a warp's head of 128 (4 values a lane: l + 32 i) RMS-normed with w, then rotated at p
__device__ __forceinline__ void head_norm_rope(float* a, const float* w, float eps, int l, int p) {
    float ss = 0;
    for (int i = 0; i < 4; i++)
        ss += a[i] * a[i];
    const float f = rsqrtf(warp_sum(ss) / HD + eps);
    for (int i = 0; i < 4; i++)
        a[i] *= f * w[l + 32 * i];
    rope_pair(a[0], a[2], l, p);
    rope_pair(a[1], a[3], l + 32, p);
}

__global__ void k_smix(const float* f, size_t fs, InkMix mx, int nj, float* out, size_t os, float eps, int T) {
    constexpr int PT = D / 256;
    const int t = blockIdx.x;
    if (t >= T)
        return;

    for (int j = 0; j < nj; j++) {
        float x[PT], ss[1] = { 0 };
        for (int i = 0; i < PT; i++) {
            const int c = threadIdx.x + 256 * i;
            float a = 0;
            for (int k = 0; k < SFT; k++)
                a += mx.w[j][k] * f[k * fs + (size_t)t * D + c];
            x[i] = a;
            ss[0] += a * a;
        }
        block_sums<1>(ss, 1);
        const float r = rsqrtf(ss[0] / D + eps);
        for (int i = 0; i < PT; i++) {
            const int c = threadIdx.x + 256 * i;
            out[j * os + (size_t)t * D + c] = x[i] * r * mx.n[j][c];
        }
    }
}

// a block of 256 a row, a warp a KV head
__global__ void k_skv(const float* k, const float* v, const float* kn, float eps, InkKV c, int T, const Meta* m) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (t >= T)
        return;

    const int g = m->tseg[t], p = m->pos[t];
    float a[4];
    for (int i = 0; i < 4; i++)
        a[i] = k[(size_t)t * KVD + w * HD + l + 32 * i];
    head_norm_rope(a, kn, eps, l, p);
    const size_t ko = kv_at(m, g, p, c, 0) + w * HD, vo = kv_at(m, g, p, c, 1) + w * HD;
    for (int i = 0; i < 4; i++) {
        stk(c.kv, ko + l + 32 * i, c.kvt, a[i]);
        stk(c.kv, vo + l + 32 * i, c.kvt, v[(size_t)t * KVD + w * HD + l + 32 * i]);
    }
}

__global__ void k_skeep(const float* f, float* ring, int T, const Meta* m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const int t = (int)(i / D), c = (int)(i % D), g = m->tseg[t];
    if (t >= m->s0[g] + m->sn[g] - INK_NCR)
        ring[((size_t)m->sslot[g] * INK_NCR + m->pos[t] % INK_NCR) * D + c] = f[i];
}

// a block of 256 a row: warps over its 24 q heads, then its 8 k heads
__global__ void k_sqk(float* q, float* k, const float* qn, const float* kn, float eps, int n, const Meta* m) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (t >= n)
        return;

    for (int h = w; h < AH + AKV; h += 8) {
        float* x = h < AH ? q + ((size_t)t * AH + h) * HD : k + ((size_t)t * AKV + h - AH) * HD;
        float a[4];
        for (int i = 0; i < 4; i++)
            a[i] = x[l + 32 * i];
        head_norm_rope(a, h < AH ? qn : kn, eps, l, m->pos[t]);
        for (int i = 0; i < 4; i++)
            x[l + 32 * i] = a[i];
    }
}

// a block of 256 a draft block and KV head, as k_attn_pf: its SQR rows (query qi = row / G, head row % G), keys in
// tiles of SKT staged in shared memory (f16), the context's before the block's; scores 3 rows x 1 key a thread, the
// output 3 rows x 4 dims
__global__ void __launch_bounds__(256) k_sattn(const float* q, const float* k, const float* v, InkKV c, bool window, float* out, const Meta* m) {
    __shared__ __align__(16) float sq[SQR][SQ];
    __shared__ __align__(16) __half sk[SKT][KLD], sv[SKT][KLD];
    __shared__ float ss[SQR][SKT + 1];
    __shared__ float sm[SQR], sl[SQR], sa[SQR];
    const int g = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (g >= m->nseg)
        return;

    const int r0 = m->s0[g], P = m->pos[r0];
    const int j0 = window ? max(0, P - (SWIN - 1)) : 0, nc = P - j0, nk = nc + SBS;
    for (int i = tid; i < SQR * HD; i += 256) {
        const int qi = i / (G * HD), h = i / HD % G, d = i % HD;
        sq[qi * G + h][d] = q[((size_t)(r0 + qi) * AH + kh * G + h) * HD + d] * rsqrtf((float)HD);
    }
    for (int i = tid; i < SQR; i += 256) {
        sm[i] = -INFINITY;
        sl[i] = 0;
    }

    float acc[3][4] = {};
    for (int k0 = 0; k0 < nk; k0 += SKT) {
        __syncthreads();
        for (int kk = w; kk < SKT; kk += 8) {   // a warp a key row
            const int u = k0 + kk;
            size_t ko = 0, vo = 0;
            if (u < nc) {
                ko = kv_at(m, g, j0 + u, c, 0) + kh * HD;
                vo = kv_at(m, g, j0 + u, c, 1) + kh * HD;
            }
            for (int i = 0; i < 4; i++) {
                const int e = lane + 32 * i;
                const size_t br = (size_t)(r0 + u - nc) * KVD + kh * HD + e;
                sk[kk][e] = __float2half(u < nc ? ldk(c.kv, ko + e, c.kvt) : u < nk ? k[br] : 0.f);
                sv[kk][e] = __float2half(u < nc ? ldk(c.kv, vo + e, c.kvt) : u < nk ? v[br] : 0.f);
            }
        }
        __syncthreads();

        {
            float sc[3] = {};
            for (int e = 0; e < HD; e += 2) {
                const float2 kf = __half22float2(*(const __half2*)&sk[lane][e]);
                for (int i = 0; i < 3; i++) {
                    const float2 qv = *(const float2*)&sq[3 * w + i][e];
                    sc[i] += qv.x * kf.x + qv.y * kf.y;
                }
            }
            for (int i = 0; i < 3; i++)
                ss[3 * w + i][lane] = k0 + lane < nk ? sc[i] : -INFINITY;
        }
        __syncthreads();

        for (int row = w; row < SQR; row += 8) {   // the online softmax: a warp a row, a key a lane
            const float v0 = ss[row][lane];
            float tm = v0;
            for (int o = 16; o; o >>= 1)
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            const float m2 = fmaxf(sm[row], tm), p0 = v0 == -INFINITY ? 0.f : expf(v0 - m2);
            const float ps = warp_sum(p0);
            ss[row][lane] = p0;
            if (!lane) {
                sa[row] = expf(sm[row] - m2);
                sl[row] = sl[row] * sa[row] + ps;
                sm[row] = m2;
            }
        }
        __syncthreads();

        for (int i = 0; i < 3; i++)
            for (int u = 0; u < 4; u++)
                acc[i][u] *= sa[3 * w + i];
        const int kn = min(SKT, nk - k0);
        for (int kk = 0; kk < kn; kk++) {
            const float2 va = __half22float2(*(const __half2*)&sv[kk][4 * lane]), vb = __half22float2(*(const __half2*)&sv[kk][4 * lane + 2]);
            for (int i = 0; i < 3; i++) {
                const float pv = ss[3 * w + i][kk];
                acc[i][0] += pv * va.x;
                acc[i][1] += pv * va.y;
                acc[i][2] += pv * vb.x;
                acc[i][3] += pv * vb.y;
            }
        }
    }

    __syncthreads();
    for (int i = 0; i < 3; i++) {
        const int row = 3 * w + i, qi = row / G, h = row % G;
        for (int u = 0; u < 4; u++)
            out[((size_t)(r0 + qi) * AH + kh * G + h) * HD + 4 * lane + u] = acc[i][u] / sl[row];
    }
}

__global__ void k_sjoint(const float* state, const __nv_bfloat16* w1, const int* did, int i, const float* hid, const float* fring, float* joint,
                         const Meta* m) {
    const int g = blockIdx.x, P = m->pos[m->s0[g]], prev = did[(i - 1) * INK_NDM + g];
    const float* fr = fring + ((size_t)m->sslot[g] * INK_NCR + (P - 1) % INK_NCR) * D;
    float* o = joint + (size_t)g * JN;
    for (int c = threadIdx.x; c < JN; c += blockDim.x)
        o[c] = c < SMR           ? (i > 1 ? state[g * SMR + c] : 0.f)
             : c < 2 * SMR       ? __bfloat162float(w1[(size_t)prev * SMR + c - SMR])
             : c < 2 * SMR + D   ? hid[((size_t)g * SBS + i) * D + c - 2 * SMR]
                                 : fr[c - 2 * SMR - D];
}

__global__ void k_sgate(const float* jo, const float* jb, float* state, float* mk, int i, int nd) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= nd * SMR)
        return;

    const int g = idx / SMR, c = idx % SMR;
    const float* r = jo + (size_t)g * 3 * SMR;
    const float gt = sigm(r[c] + jb[c]), cd = tanhf(r[SMR + c] + jb[SMR + c]), s = i > 1 ? state[idx] : 0.f;
    state[idx] = cd + gt * (s - cd);
    mk[idx] = tanhf(r[2 * SMR + c] + jb[2 * SMR + c]);
}

__global__ void k_scol(const float* lg, float* bias, const float* b2, float cap, int i, int nd) {
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)nd * NVU)
        return;

    const int g = (int)(idx / NVU), v = (int)(idx % NVU);
    bias[idx] = cap * tanhf((lg[((size_t)g * SBS + i) * NV + v] + bias[idx] + b2[v]) / cap);
}

}   // namespace

void ink_mix(const float* blocks, int nb, size_t bstride, const float* cur, const float* query, int nq, float* out, size_t ostride, InkNorm nw,
             int T, cudaStream_t st) {
    cu_launch(k_mix, T, 512, 0, st, blocks, nb, bstride, cur, query, nq, out, ostride, nw, T);
}

void ink_gate_in(const float* x, const float* msg, float* cat, int T, cudaStream_t st) {
    cu_launch(k_gate_in, T, 256, 0, st, x, msg, cat, T);
}

void ink_gate_out(float* x, const float* msg, const float* gf, const float* nw, float eps, int T, cudaStream_t st) {
    cu_launch(k_gate_out, T, 256, 0, st, x, msg, gf, nw, eps, T);
}

void ink_kvq(const float* kr, const float* vr, const float* ring, size_t rstride, const float* kw, const float* vw, const float* kt, const float* vt,
             float scale, float* q, float* r, const float* qc, const float* rc, float thr, float rthr, float eps, bool global, float alpha, float floor_,
             InkKV kv, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_kvq, T, 256, 0, st, kr, vr, ring, rstride, kw, vw, kt, vt, scale, q, r, qc, rc, thr, rthr, eps, global, alpha, floor_, kv, T, m);
}

void ink_attn(const float* q, const float* r, const float* sink, const float* rel, InkKV kv, bool global, const float* gate, float* out, int T,
              const Meta* m, cudaStream_t st) {
    static bool attr[16] = {};   // per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (!attr[dev]) {
        cudaFuncSetAttribute(k_attn_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ATT_SMEM);
        attr[dev] = true;
    }
    if (T >= ATT_T)   // prompt chunks: query tiles (at most T / QT plus a partial one a segment)
        cu_launch(k_attn_pf, dim3((T + QT - 1) / QT + MS, AKV), 256, ATT_SMEM, st, q, r, sink, rel, kv, global, gate, out, m);
    else
        cu_launch(k_attn, dim3(T, AKV), 32 * AW, 0, st, q, r, sink, rel, kv, global, gate, out, T, m);
}

void ink_ores(const float* ao, const float* ring, size_t rstride, const float* w, float scale, float* cur, float* push, int T, const Meta* m,
              cudaStream_t st) {
    cu_launch(k_ores, blocks((size_t)T * D, 256), 256, 0, st, ao, ring, rstride, w, scale, cur, push, T, m);
}

void ink_route(const float* lg, const float* b, float scale, const float* ds, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot,
               int* off, int* rows, int* pos, int* nmiss, cudaStream_t st) {
    cu_launch(k_route, 1, T > 32 ? RT : NE, 0, st, lg, b, scale, ds, T, ids, wts, slot, ng, gslot, off, rows, pos, nmiss);
}

void ink_situ(const float* gu, float* h, const int* ids, const int* pos, const float* gs, float beta, float lbeta, int T, cudaStream_t st) {
    cu_launch(k_situ, blocks((size_t)T * TOPK * FF, 256), 256, 0, st, gu, h, ids, pos, gs, beta, lbeta, T);
}

void ink_fres(const float* yd, const int* pos, const float* wts, float* yg, const float* ring, size_t rstride, const float* w, float scale,
              float* cur, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_gather, blocks((size_t)T * D, 256), 256, 0, st, yd, pos, wts, yg, T);
    cu_launch(k_fres, blocks((size_t)T * D, 256), 256, 0, st, yg, ring, rstride, w, scale, cur, T, m);
}

void ink_keep(const float* k, const float* v, const float* ao, const float* yg, float* ring, size_t rstride, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_keep, blocks((size_t)T * NCH, 256), 256, 0, st, k, v, ao, yg, ring, rstride, T, m);
}

void ink_softcap(float* lg, int rows, int nv, int nvu, float cap, cudaStream_t st) {
    cu_launch(k_softcap, blocks((size_t)rows * nv, 256), 256, 0, st, lg, rows, nv, nvu, cap);
}

void ink_sgemm(const float* W, const float* X, float* Y, int M, int N, int K, cudaStream_t st) {
    cu_launch(k_sgemm, dim3((N + 63) / 64, (M + 63) / 64), 256, 0, st, W, X, Y, M, N, K);
}

void ink_gemv_bf16_grouped(const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows, int gmax,
                           const float* X, float* Y, int N, int K, cudaStream_t st) {
    cu_launch(k_gemv_bf16_g, dim3((N + 7) / 8, gmax), 256, 0, st, W, ldw, wstride, ng, gslot, off, rows, X, Y, N, K);
}

void ink_smix(const float* feat, size_t fstride, InkMix mx, int nj, float* out, size_t ostride, float eps, int T, cudaStream_t st) {
    cu_launch(k_smix, T, 256, 0, st, feat, fstride, mx, nj, out, ostride, eps, T);
}

void ink_skv(const float* k, const float* v, const float* kn, float eps, InkKV kv, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_skv, T, 256, 0, st, k, v, kn, eps, kv, T, m);
}

void ink_skeep(const float* f, float* ring, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_skeep, blocks((size_t)T * D, 256), 256, 0, st, f, ring, T, m);
}

void ink_sqk(float* q, float* k, const float* qn, const float* kn, float eps, int n, const Meta* m, cudaStream_t st) {
    cu_launch(k_sqk, n, 256, 0, st, q, k, qn, kn, eps, n, m);
}

void ink_sattn(const float* q, const float* k, const float* v, InkKV kv, bool window, float* o, int nd, const Meta* m, cudaStream_t st) {
    cu_launch(k_sattn, dim3(nd, AKV), 256, 0, st, q, k, v, kv, window, o, m);
}

void ink_sjoint(const float* state, const void* w1, const int* did, int i, const float* hidden, const float* fring, float* joint, int nd,
                const Meta* m, cudaStream_t st) {
    cu_launch(k_sjoint, nd, 256, 0, st, state, (const __nv_bfloat16*)w1, did, i, hidden, fring, joint, m);
}

void ink_sgate(const float* jo, const float* jb, float* state, float* mk, int i, int nd, cudaStream_t st) {
    cu_launch(k_sgate, blocks((size_t)nd * SMR, 256), 256, 0, st, jo, jb, state, mk, i, nd);
}

void ink_scol(const float* logits, float* bias, const float* b2, float cap, int i, int nd, cudaStream_t st) {
    cu_launch(k_scol, blocks((size_t)nd * NVU, 256), 256, 0, st, logits, bias, b2, cap, i, nd);
}
