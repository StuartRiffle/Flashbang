// GPU ops of Inkling 2 Mini (rt/ink_ops.h). A decode visit is about thirty launches: the fused kernels below and the GEMVs.
#include "ink_ops.h"
#include "../model/inkling-2-mini.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>

namespace {

using namespace ink;
constexpr int G = AH / AKV;   // query heads a KV head
constexpr int AW = 8;         // attention warps a block
constexpr int ATT_T = 32;     // tokens a step from which attention runs in query tiles

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

// a score to select by: NaN and -inf rank as the lowest finite float, so a row of NaN (an overflow upstream) still gets
// real, distinct indices (a NaN counts no score above it: a row of them all took rank 0, the other ranks unwritten)
__device__ __forceinline__ float rankable(float x) {
    return fmaxf(x, -FLT_MAX);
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

constexpr int MXT = D / 4;        // the mix's threads: a float4 of each row each
constexpr int MXS = 5, MXQ = 4;   // its states and queries at most (the blocks and the stream; the messages' 4)

// one block of MXT a token, the states and queries read once into registers: each state's sum of squares and its dot
// with each query, summed over the block; the softmax weights; the mix, from the same registers, RMS-normed with nw
// (if given)
__global__ void __launch_bounds__(MXT) k_mix(const float* blocks, int nb, size_t bstride, const float* cur, const float* query, int nq,
                                             float* out, size_t ostride, InkNorm nw, int T) {
    __shared__ float red[MXT / 32][MXS * (1 + MXQ)], tot[MXS * (1 + MXQ)], p[MXQ][MXS];
    const int t = blockIdx.x, i = threadIdx.x, w = i >> 5, l = i & 31, ns = nb + 1;
    float4 x[MXS], qv[MXQ];
#pragma unroll
    for (int s = 0; s < MXS; s++)
        if (s < ns)
            x[s] = ((const float4*)((s < nb ? blocks + s * bstride : cur) + (size_t)t * D))[i];
#pragma unroll
    for (int k = 0; k < MXQ; k++)
        if (k < nq)
            qv[k] = ((const float4*)(query + (size_t)k * D))[i];

    // [s][0]: state s's sum of squares, [s][1 + k]: its dot with query k
#pragma unroll
    for (int s = 0; s < MXS; s++)
#pragma unroll
        for (int k = 0; k <= MXQ; k++)
            if (s < ns && k <= nq) {
                const float4 y = k ? qv[k - 1] : x[s];
                const float v = warp_sum(x[s].x * y.x + x[s].y * y.y + x[s].z * y.z + x[s].w * y.w);
                if (!l)
                    red[w][s * (1 + MXQ) + k] = v;
            }
    __syncthreads();
    if (i < MXS * (1 + MXQ)) {
        float a = 0;
        for (int k = 0; k < MXT / 32; k++)
            a += red[k][i];
        tot[i] = a;
    }
    __syncthreads();

    if (i < nq) {
        float e[MXS], mx = -INFINITY, sum = 0;
#pragma unroll
        for (int s = 0; s < MXS; s++)
            if (s < ns) {
                e[s] = tot[s * (1 + MXQ) + 1 + i] * rsqrtf(tot[s * (1 + MXQ)] / D + 1e-6f) * rsqrtf((float)D);
                mx = fmaxf(mx, e[s]);
            }
#pragma unroll
        for (int s = 0; s < MXS; s++)
            if (s < ns)
                sum += e[s] = expf(e[s] - mx);
#pragma unroll
        for (int s = 0; s < MXS; s++)
            if (s < ns)
                p[i][s] = e[s] / sum * rsqrtf(tot[s * (1 + MXQ)] / D + 1e-6f);
    }
    __syncthreads();

    float4 o[MXQ];
    float ss[3] = {};
#pragma unroll
    for (int k = 0; k < MXQ; k++)
        if (k < nq) {
            float4 a = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int s = 0; s < MXS; s++)
                if (s < ns) {
                    const float f = p[k][s];
                    a.x += f * x[s].x, a.y += f * x[s].y, a.z += f * x[s].z, a.w += f * x[s].w;
                }
            o[k] = a;
            if (k < 3)
                ss[k] = a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
        }
    if (!nw.w[0]) {
#pragma unroll
        for (int k = 0; k < MXQ; k++)
            if (k < nq)
                ((float4*)(out + k * ostride + (size_t)t * D))[i] = o[k];
        return;
    }

    // with norms (up to 3 outputs): their sums of squares over the block (red and tot are free again)
#pragma unroll
    for (int k = 0; k < 3; k++)
        if (k < nq) {
            const float v = warp_sum(ss[k]);
            if (!l)
                red[w][k] = v;
        }
    __syncthreads();
    if (i < 3) {
        float a = 0;
        for (int k = 0; k < MXT / 32; k++)
            a += red[k][i];
        tot[i] = a;
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < 3; k++)
        if (k < nq) {
            const float f = rsqrtf(tot[k] / D + nw.eps);
            const float4 g = ((const float4*)nw.w[k])[i];
            ((float4*)(out + k * ostride + (size_t)t * D))[i] =
                make_float4(o[k].x * f * g.x, o[k].y * f * g.y, o[k].z * f * g.z, o[k].w * f * g.w);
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

// 8 16-bit weights (WT 1 f16, 2 bf16) as floats
template <int WT> __device__ __forceinline__ void cvt8(const uint4& u, float* f) {
    const uint32_t w[4] = { u.x, u.y, u.z, u.w };
    for (int k = 0; k < 4; k++) {
        const float2 x = WT == 1 ? __half22float2(*(const __half2*)&w[k])
                                 : make_float2(__uint_as_float(w[k] << 16), __uint_as_float(w[k] & 0xffff0000u));
        f[2 * k] = x.x;
        f[2 * k + 1] = x.y;
    }
}

__device__ __forceinline__ float dot4(const float4& a, const float4& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// decode rows' loop gates, nc at once (16-bit weights WT: 2 bf16). Down: a block 4 outputs n of gate c, its warps over the 2 D
// inputs (warps 0 - 3 x, 4 - 7 m), 8 rows a pass: d[c][t][n] = rms(x) . W_down[n][:D] + rms(m) . W_down[n][D:], each
// row's norms from the sums of squares of the same loads
template <int WT> __global__ void __launch_bounds__(256) k_gdown(InkGates gt, float* dn, int T) {
    __shared__ float red[8][4 * 8 + 8];   // a warp's dots [output][row], then its sums of squares [row]
    const int c = blockIdx.y, n0 = blockIdx.x * 4, w = threadIdx.x >> 5, l = threadIdx.x & 31, half = w >> 2, h = threadIdx.x & 127;
    const float* src = half ? gt.m[c] : gt.x[c];
    const uint16_t* W = (const uint16_t*)gt.wd[c] + half * D;
    for (int t0 = 0; t0 < T; t0 += 8) {
        const int mt = min(8, T - t0);
        float acc[4][8] = {}, ss[8] = {};
        for (int k = 8 * h; k < D; k += 8 * 128) {
            float wv[4][8];
#pragma unroll
            for (int o = 0; o < 4; o++)
                cvt8<WT>(__ldg((const uint4*)(W + (size_t)(n0 + o) * 2 * D + k)), wv[o]);
#pragma unroll
            for (int r = 0; r < 8; r++)
                if (r < mt) {
                    const float4* xr = (const float4*)(src + (size_t)(t0 + r) * D + k);
                    const float4 a = xr[0], b = xr[1];
                    ss[r] += dot4(a, a) + dot4(b, b);
#pragma unroll
                    for (int o = 0; o < 4; o++)
                        acc[o][r] += wv[o][0] * a.x + wv[o][1] * a.y + wv[o][2] * a.z + wv[o][3] * a.w + wv[o][4] * b.x + wv[o][5] * b.y +
                                     wv[o][6] * b.z + wv[o][7] * b.w;
                }
        }
#pragma unroll
        for (int r = 0; r < 8; r++)
            if (r < mt) {
#pragma unroll
                for (int o = 0; o < 4; o++) {
                    const float v = warp_sum(acc[o][r]);
                    if (!l)
                        red[w][o * 8 + r] = v;
                }
                const float v = warp_sum(ss[r]);
                if (!l)
                    red[w][32 + r] = v;
            }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int o = threadIdx.x / 8, r = threadIdx.x % 8;
            if (r < mt) {
                float dx = 0, dm = 0, sx = 0, sm = 0;
                for (int v = 0; v < 4; v++) {
                    dx += red[v][o * 8 + r];
                    dm += red[4 + v][o * 8 + r];
                    sx += red[v][32 + r];
                    sm += red[4 + v][32 + r];
                }
                dn[((size_t)c * T + t0 + r) * RANK + n0 + o] = rsqrtf(sx / D + 1e-6f) * dx + rsqrtf(sm / D + 1e-6f) * dm;
            }
        }
        __syncthreads();
    }
}

// up: 4 lanes an element i (each a quarter of its RANK-wide gain and forget rows, in registers) for every gate and row:
// y = x - tanh(f) x + tanh(g) m (unnormed), and each block's sums of y^2 per gate and row into gss. The gates run last
// to first: only y[0] may be its input x[0] (a window layer's gates all read its one mix)
constexpr int GQ = RANK / 4, GB = D * 4 / INK_GU;   // a lane's share of a row; the up kernel's blocks
template <int WT> __global__ void __launch_bounds__(INK_GU) k_gup(InkGates gt, int nc, const float* dn, float* gss, int T) {
    __shared__ __align__(16) float sd[3][INK_GTM][RANK];
    __shared__ float red[INK_GU / 32][3 * INK_GTM];
    for (int k = threadIdx.x; k < nc * T * RANK; k += INK_GU)
        sd[k / (T * RANK)][k / RANK % T][k % RANK] = dn[k];
    __syncthreads();

    const int i = (blockIdx.x * INK_GU + threadIdx.x) / 4, q = threadIdx.x & 3, l = threadIdx.x & 31, w = threadIdx.x >> 5;
    for (int c = nc - 1; c >= 0; c--) {
        uint4 rg[GQ / 8], rf[GQ / 8];
        const uint4* pg = (const uint4*)((const uint16_t*)gt.wg[c] + (size_t)i * RANK + q * GQ);
        const uint4* pf = (const uint4*)((const uint16_t*)gt.wg[c] + (size_t)(D + i) * RANK + q * GQ);
        for (int k = 0; k < GQ / 8; k++) {
            rg[k] = __ldg(pg + k);
            rf[k] = __ldg(pf + k);
        }
        for (int t = 0; t < T; t++) {
            float g = 0, f = 0;
            for (int k = 0; k < GQ / 8; k++) {
                float a[8], b[8];
                cvt8<WT>(rg[k], a);
                cvt8<WT>(rf[k], b);
                const float* d = &sd[c][t][q * GQ + 8 * k];
                const float4 d0 = *(const float4*)d, d1 = *(const float4*)(d + 4);
                g += a[0] * d0.x + a[1] * d0.y + a[2] * d0.z + a[3] * d0.w + a[4] * d1.x + a[5] * d1.y + a[6] * d1.z + a[7] * d1.w;
                f += b[0] * d0.x + b[1] * d0.y + b[2] * d0.z + b[3] * d0.w + b[4] * d1.x + b[5] * d1.y + b[6] * d1.z + b[7] * d1.w;
            }
            for (int o = 1; o < 4; o <<= 1) {
                g += __shfl_xor_sync(0xffffffffu, g, o);
                f += __shfl_xor_sync(0xffffffffu, f, o);
            }
            const size_t o = (size_t)t * D + i;
            float y = 0;
            if (!q) {
                const float x = gt.x[c][o];
                y = x - tanhf(f) * x + tanhf(g) * gt.m[c][o];
                gt.y[c][o] = y;
            }
            const float s = warp_sum(y * y);
            if (!l)
                red[w][c * INK_GTM + t] = s;
        }
    }
    __syncthreads();
    for (int k = threadIdx.x; k < nc * T; k += INK_GU) {
        const int c = k / T, t = k % T;
        float a = 0;
        for (int v = 0; v < INK_GU / 32; v++)
            a += red[v][c * INK_GTM + t];
        gss[((size_t)c * T + t) * GB + blockIdx.x] = a;
    }
}

// norm: a block a row and gate, y RMS-normed with its weight (if given)
__global__ void k_gnorm(InkGates gt, const float* gss, float eps, int T) {
    __shared__ float f;
    const int t = blockIdx.x, c = blockIdx.y;
    if (!gt.nw[c])
        return;
    if (threadIdx.x < 32) {
        float a = 0;
        for (int b = threadIdx.x; b < GB; b += 32)
            a += gss[((size_t)c * T + t) * GB + b];
        a = warp_sum(a);
        if (!threadIdx.x)
            f = rsqrtf(a / D + eps);
    }
    __syncthreads();
    float* y = gt.y[c] + (size_t)t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        y[i] = y[i] * f * gt.nw[c][i];
}

__global__ void k_to16(const void* s, int st, void* d, int dt, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n)
        return;

    const float v = st == 2 ? __bfloat162float(((const __nv_bfloat16*)s)[i]) : ((const float*)s)[i];
    if (dt == 1)
        ((__half*)d)[i] = __float2half(v);
    else
        ((__nv_bfloat16*)d)[i] = __float2bfloat16(v);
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

// a token's 4 blocks of 256, a warp a head: block 0 k and v through their convolutions (with input taps on a global
// layer), k clipped, v RMS-normed, both into the KV; blocks 1 - 3 8 q heads each, q clipped (times tau) and r clipped
// (times tau)
__global__ void k_kvq(const float* kr, const float* vr, const float* ring, size_t rstride, const float* kw, const float* vw, const float* kt,
                      const float* vt, float scale, float* q, float* r, const float* qc, const float* rc, float thr, float rthr, float eps,
                      bool global, float alpha, float floor_, InkKV c, int T, const Meta* m) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (t >= T)
        return;

    const int g = m->tseg[t];
    if (!blockIdx.y) {
        const size_t ko = kv_at(m, g, m->pos[t], c, 0) + w * HD,
                     vo = kv_at(m, g, m->pos[t], c, 1) + w * HD;   // (its lookups under the convolutions')
        float kk[4], vv[4], sk = 0, sv = 0;
        for (int i = 0; i < 4; i++) {
            const int ch = w * HD + l + 32 * i;
            kk[i] = conv(kr, KVD, ring, rstride, t, m, ch, kw, kt ? kt + ((size_t)t * AKV + w) * NC : nullptr, scale);
            vv[i] = conv(vr, KVD, ring + KVD, rstride, t, m, ch, vw, vt ? vt + ((size_t)t * AKV + w) * NC : nullptr, scale);
            sk += kk[i] * kk[i];
            sv += vv[i] * vv[i];
        }
        const float fk = thr / fmaxf(sqrtf(warp_sum(sk)), thr), fv = rsqrtf(warp_sum(sv) / HD + eps);
        for (int i = 0; i < 4; i++) {
            stk(c.kv, ko + l + 32 * i, c.kvt, kk[i] * fk);
            stk(c.kv, vo + l + 32 * i, c.kvt, vv[i] * fv);
        }
        return;
    }

    const float tau = global ? 1.f + alpha * logf(fmaxf(1.f, (m->pos[t] + 1) / floor_)) : 1.f;
    {
        const int h = (blockIdx.y - 1) * 8 + w;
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

// decode attention's partials over its key splits (rows x splits <= ASP): [row][KV head][split][head] max, sum, the
// weighted values; and each (row, KV head)'s blocks done (one compute stream a GPU: no sharing)
constexpr int ASP = 64;
__device__ float g_apart[ASP * AKV * G * (HD + 2)];
__device__ unsigned g_acnt[ATT_T * AKV];

// q . k of one key for the G query heads (q from shared memory), K format KT: its 16-byte pieces loaded together, then
// the products
template <int KT> __device__ __forceinline__ void qk_dot(const void* kv, size_t ko, const float (*sq)[HD], float* s) {
    constexpr int EP = KT == KV_F16 || KT == KV_BF16 ? 8 : 4;   // elements a piece
    for (int e0 = 0; e0 < HD; e0 += 16 * EP) {
        uint4 kr[16];
        const uint4* src = (const uint4*)((const uint8_t*)kv + (ko + e0) * (EP == 8 ? 2 : 4));
#pragma unroll
        for (int e = 0; e < 16; e++)
            kr[e] = src[e];
#pragma unroll
        for (int e = 0; e < 16; e++) {
            float k8[8];
            if (EP == 8)
                cvt8<KT == KV_F16 ? 1 : 2>(kr[e], k8);
            else
                k8[0] = __uint_as_float(kr[e].x), k8[1] = __uint_as_float(kr[e].y), k8[2] = __uint_as_float(kr[e].z),
                k8[3] = __uint_as_float(kr[e].w);
#pragma unroll
            for (int h = 0; h < G; h++)
#pragma unroll
                for (int u = 0; u < EP; u++)
                    s[h] += sq[h][e0 + e * EP + u] * k8[u];
        }
    }
}

// 4 V elements at o (format KT) as floats
template <int KT> __device__ __forceinline__ void ldv4(const void* kv, size_t o, float* v) {
    if (KT == KV_F16 || KT == KV_BF16) {
        const uint2 u = *(const uint2*)((const uint16_t*)kv + o);
        const uint32_t w[2] = { u.x, u.y };
        for (int k = 0; k < 2; k++) {
            const float2 x = KT == KV_F16 ? __half22float2(*(const __half2*)&w[k])
                                          : make_float2(__uint_as_float(w[k] << 16), __uint_as_float(w[k] & 0xffff0000u));
            v[2 * k] = x.x;
            v[2 * k + 1] = x.y;
        }
    } else {
        const float4 a = *(const float4*)((const float*)kv + o);
        v[0] = a.x, v[1] = a.y, v[2] = a.z, v[3] = a.w;
    }
}

// v as fbcu's cu_quant writes it for formats of 32-element spans without mins (amax / 127 a span, q to nearest), the
// warp holding the span's 32 consecutive elements
__device__ __forceinline__ void quant32(float v, size_t o, const CuAct& qa) {
    float amax = fabsf(v);
    for (int k = 16; k; k >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, k));
    const float s = amax / 127.0f;
    qa.q[o] = (int8_t)(s > 0 ? __float2int_rn(v / s) : 0);
    if (!(threadIdx.x & 31))
        qa.s[o / 32] = s;
}

// decode rows, KV format KT: a block (AW warps) a row, KV head and key split. The split's keys in groups of 32, a key
// a lane: its q . k for the G query heads and the relative bias less the sink; an online softmax a warp, the V rows 4
// dims a lane, 8 keys' rows loaded together; the warps merged; the splits merged by the last block of the (row, KV head)
// to finish, with the virtual sink; out times sigmoid(gate), and with qa.q also quantized there for the output GEMV
template <int KT> __global__ void __launch_bounds__(32 * AW)
    k_attn(const float* q, const float* r, const float* sink, const float* rel, InkKV c, bool global, const float* gate, float* out,
           CuAct qa, int T, const Meta* m) {
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sr[G][NREL], ssk[G];
    __shared__ __align__(16) float wacc[AW][G][HD];
    __shared__ float wm[AW][G], wl[AW][G];
    __shared__ bool last;
    const int t = blockIdx.x, kh = blockIdx.y, sp = blockIdx.z, ns = gridDim.z, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    const int p = m->pos[t], g = m->tseg[t], j0 = global ? 0 : max(0, p - WIN + 1), ng = (p - j0) / 32 + 1;
    const int ne = min(ns, (ng + 2 * AW - 1) / (2 * AW));   // the splits used: two groups a warp at least (short contexts take fewer)
    if (sp >= ne)
        return;
    const size_t qh = (size_t)t * AH + kh * G;
    for (int i = threadIdx.x; i < G * HD; i += 32 * AW)
        sq[i / HD][i % HD] = q[qh * HD + i] * rsqrtf((float)HD);
    if (threadIdx.x < G * NREL)
        sr[threadIdx.x / NREL][threadIdx.x % NREL] = r[qh * NREL + threadIdx.x];
    if (threadIdx.x < G)
        ssk[threadIdx.x] = sink[qh + threadIdx.x];
    __syncthreads();

    float mx[G], ls[G], acc[G][4];
    for (int h = 0; h < G; h++) {
        mx[h] = -INFINITY;
        ls[h] = 0;
        for (int i = 0; i < 4; i++)
            acc[h][i] = 0;
    }

    for (int gi = sp * AW + w; gi < ng; gi += ne * AW) {
        const int jb = j0 + 32 * gi, j = jb + l, nk = min(32, p - jb + 1);   // (the group's first key is in range)
        const bool ok = l < nk;
        unsigned long long vo = 0;
        float sc[G];
        if (ok) {
            const size_t ko = kv_at(m, g, j, c, 0) + kh * HD;
            vo = kv_at(m, g, j, c, 1) + kh * HD;
            float s[G] = {};
            qk_dot<KT>(c.kv, ko, sq, s);

            const int d = p - j;
            for (int h = 0; h < G; h++) {
                float b = -ssk[h];
                if (d < EXT) {
                    const float4* rb = (const float4*)(rel + (size_t)d * NREL);
                    for (int k = 0; k < NREL / 4; k++) {
                        const float4 x = __ldg(rb + k);
                        b += sr[h][4 * k] * x.x + sr[h][4 * k + 1] * x.y + sr[h][4 * k + 2] * x.z + sr[h][4 * k + 3] * x.w;
                    }
                }
                sc[h] = s[h] + b;
            }
        }

        float pj[G];
        for (int h = 0; h < G; h++) {
            float gm = ok ? sc[h] : -INFINITY;
            for (int o = 16; o; o >>= 1)
                gm = fmaxf(gm, __shfl_xor_sync(0xffffffffu, gm, o));
            const float nm = fmaxf(mx[h], gm), a = expf(mx[h] - nm);
            pj[h] = ok ? expf(sc[h] - nm) : 0.f;
            ls[h] = ls[h] * a + warp_sum(pj[h]);
            for (int i = 0; i < 4; i++)
                acc[h][i] *= a;
            mx[h] = nm;
        }

        for (int i0 = 0; i0 < nk; i0 += 8) {   // each key's V row, its weights from its lane; 8 rows in flight at once
            float v4[8][4], pv[8][G];
#pragma unroll
            for (int u = 0; u < 8; u++) {
                const int i = min(i0 + u, nk - 1);   // (past the group's keys: its last again, weight 0)
                ldv4<KT>(c.kv, __shfl_sync(0xffffffffu, vo, i) + 4 * l, v4[u]);
                for (int h = 0; h < G; h++) {
                    const float x = __shfl_sync(0xffffffffu, pj[h], i);
                    pv[u][h] = i0 + u < nk ? x : 0.f;
                }
            }
#pragma unroll
            for (int u = 0; u < 8; u++)
                for (int h = 0; h < G; h++)
                    for (int e = 0; e < 4; e++)
                        acc[h][e] += pv[u][h] * v4[u][e];
        }
    }

    for (int h = 0; h < G; h++) {
        if (!l) {
            wm[w][h] = mx[h];
            wl[w][h] = ls[h];
        }
        *(float4*)&wacc[w][h][4 * l] = make_float4(acc[h][0], acc[h][1], acc[h][2], acc[h][3]);
    }
    __syncthreads();

    float* part = g_apart + (size_t)(t * AKV + kh) * ns * G * (HD + 2);   // this (row, KV head)'s partials
    for (int i = threadIdx.x; i < G * HD; i += 32 * AW) {
        const int h = i / HD, e = i % HD;
        float M = ne == 1 ? 0.f : -INFINITY;   // one split: the virtual sink's logit 0 joins here
        for (int k = 0; k < AW; k++)
            M = fmaxf(M, wm[k][h]);
        float L = ne == 1 ? expf(-M) : 0.f, A = 0;
        for (int k = 0; k < AW; k++) {
            if (wm[k][h] == -INFINITY)
                continue;
            const float f = expf(wm[k][h] - M);
            L += wl[k][h] * f;
            A += wacc[k][h][e] * f;
        }
        if (ne == 1) {   // (a warp's 32 consecutive outputs: G HD = 384, 256 threads)
            const size_t o = (qh + h) * HD + e;
            const float v = A / L * sigm(gate[o]);
            out[o] = v;
            if (qa.q)
                quant32(v, o, qa);
        } else {
            float* pp = part + ((size_t)sp * G + h) * (HD + 2);
            pp[2 + e] = A;
            if (!e) {
                pp[0] = M;
                pp[1] = L;
            }
        }
    }
    if (ne == 1)
        return;

    __threadfence();
    __syncthreads();
    if (!threadIdx.x) {
        last = atomicAdd(&g_acnt[t * AKV + kh], 1u) == (unsigned)ne - 1;
        if (last)
            g_acnt[t * AKV + kh] = 0;
    }
    __syncthreads();
    if (!last)
        return;

    for (int i = threadIdx.x; i < G * HD; i += 32 * AW) {
        const int h = i / HD, e = i % HD;
        float M = 0;   // the virtual sink's logit
        for (int s = 0; s < ne; s++)
            M = fmaxf(M, __ldcg(part + ((size_t)s * G + h) * (HD + 2)));
        float L = expf(-M), A = 0;
        for (int s = 0; s < ne; s++) {
            const float* pp = part + ((size_t)s * G + h) * (HD + 2);
            const float ms = __ldcg(pp);
            if (ms == -INFINITY)
                continue;
            const float f = expf(ms - M);
            L += __ldcg(pp + 1) * f;
            A += __ldcg(pp + 2 + e) * f;
        }
        const size_t o = (qh + h) * HD + e;
        const float v = A / L * sigm(gate[o]);
        out[o] = v;
        if (qa.q)
            quant32(v, o, qa);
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

// one block of up to RT threads: each warp the best TOPK of a token's sigmoid scores (by score + bias, ties to the lower
// id), their scores over the sum times scale times the expert's down scale; then the resident experts' plan (as
// rt/dsf.cu's: groups in ascending id, their rows, pos per assignment), the first NE threads an expert. The ids and the
// experts' slots stay in shared memory.
constexpr int RT = 1024, RA = (MT + 2) * TOPK, RS = 32;   // threads at most, assignments at most, rows ranked in shared memory

__global__ void __launch_bounds__(RT) k_route(const float* lg, const float* b, float scale, const float* ds, int T, int* ids, float* wts,
                                             const int* slot, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss) {
    __shared__ int cnt[NE], base[NE], sl[NE], sid[RA], wsum[NE / 32], miss;
    __shared__ float stop[RT / 32][TOPK], ss[RS][NE], sv[RS][NE];
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, e = threadIdx.x;
    if (e < NE) {
        sl[e] = slot[e];
        cnt[e] = 0;
    }
    if (!e)
        miss = 0;

    if (T <= RS) {   // decode rows: a thread a (row, expert), its rank among the row's scores in shared memory
        for (int k = threadIdx.x; k < T * NE; k += blockDim.x) {
            const int t = k / NE, x = k % NE;
            const float s = sigm(lg[(size_t)t * NE + x]);
            ss[t][x] = s;
            sv[t][x] = rankable(s + b[x]);
        }
        __syncthreads();
        for (int k = threadIdx.x; k < T * NE; k += blockDim.x) {
            const int t = k / NE, x = k % NE;
            const float v = sv[t][x];
            int rk = 0;   // the scores above it, and the equal ones of lower id
            for (int j = 0; j < NE; j++) {
                const float o = sv[t][j];
                rk += o > v || (o == v && j < x);
            }
            if (rk < TOPK)
                sid[t * TOPK + rk] = x;
        }
        __syncthreads();
        for (int k = threadIdx.x; k < T * TOPK; k += blockDim.x) {
            const int t = k / TOPK, x = sid[k];
            float sum = 0;
            for (int j = 0; j < TOPK; j++)
                sum += ss[t][sid[t * TOPK + j]];
            ids[k] = x;
            wts[k] = ss[t][x] / fmaxf(sum, 1e-20f) * scale * (ds ? ds[x] : 1.f);
        }
    }

    for (int t = T <= RS ? T : w; t < T; t += blockDim.x >> 5) {   // prompt chunks: a warp a row, ranks by shuffles
        float s[NE / 32], v[NE / 32];
        int rk[NE / 32] = {};   // each score's rank: the scores above it, and the equal ones of lower id
        for (int j = 0; j < NE / 32; j++) {
            const int x = j * 32 + lane;
            s[j] = sigm(lg[(size_t)t * NE + x]);
            v[j] = rankable(s[j] + b[x]);
        }
        for (int src = 0; src < 32; src++)
#pragma unroll
            for (int j2 = 0; j2 < NE / 32; j2++) {
                const float o = __shfl_sync(0xffffffffu, v[j2], src);
                const int oi = j2 * 32 + src;
#pragma unroll
                for (int j = 0; j < NE / 32; j++)
                    rk[j] += o > v[j] || (o == v[j] && oi < j * 32 + lane);
            }
        for (int j = 0; j < NE / 32; j++)
            if (rk[j] < TOPK) {
                sid[t * TOPK + rk[j]] = j * 32 + lane;
                stop[w][rk[j]] = s[j];
            }
        __syncwarp();
        if (lane < TOPK) {
            float sum = 0;
            for (int k = 0; k < TOPK; k++)
                sum += stop[w][k];
            const int x = sid[t * TOPK + lane];
            ids[t * TOPK + lane] = x;
            wts[t * TOPK + lane] = stop[w][lane] / fmaxf(sum, 1e-20f) * scale * (ds ? ds[x] : 1.f);
        }
        __syncwarp();
    }

    const int n = T * TOPK;
    __syncthreads();
    for (int i = e; i < n; i += blockDim.x) {
        if (sl[sid[i]] >= 0)
            atomicAdd(&cnt[sid[i]], 1);
        else
            atomicAdd(&miss, 1);
    }

    __syncthreads();
    if (!e)
        *nmiss = miss;
    int sc = 0;   // inclusive scan of (rows, groups) packed: in each warp, then the warps before
    if (e < NE) {
        sc = cnt[e] * 1024 + (cnt[e] > 0);
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, sc, o);
            if (lane >= o)
                sc += v;
        }
        if (lane == 31)
            wsum[w] = sc;
    }
    __syncthreads();

    if (e < NE) {
        for (int k = 0; k < w; k++)
            sc += wsum[k];
        const int ex = sc - cnt[e] * 1024 - (cnt[e] > 0), g = ex & 1023, o = ex >> 10;
        base[e] = o;
        if (cnt[e]) {
            gslot[g] = sl[e];
            off[g] = o;
        }
        if (e == NE - 1) {
            *ng = sc & 1023;
            off[sc & 1023] = sc >> 10;
        }
    }

    __syncthreads();
    // each group's rows in token order: k_gemv_g's passes of 8 make a row's bits depend on its place in the group, so
    // it is the same place in every run
    if (e < NE && cnt[e])
        for (int i = 0, p = base[e]; i < n; i++)
            if (sid[i] == e) {
                rows[p] = i / TOPK;
                pos[i] = p++;
            }
    for (int i = e; i < n; i += blockDim.x)
        if (sl[sid[i]] < 0)
            pos[i] = -1;
}

// with aq, the h rows also quantized as fbcu's cu_quant would for the down GEMM (spans of aq <= 128, mins per mg): a
// span is aq consecutive threads of one assignment (FF % 128 == 0), inside a block of 256
__global__ void __launch_bounds__(256) k_situ(const float* gu, float* h, const int* ids, const int* pos, const float* gs, float beta,
                                              float lbeta, int T, CuAct qa, int aq, int mg) {
    __shared__ float wmax[8];
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;   // (the grid covers T TOPK FF exactly)
    const int a = (int)(i / FF), c = (int)(i % FF), p = pos[a], lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    float v = 0;
    if (p >= 0) {
        const float s = gs ? gs[ids[a]] : 1.f;
        const float gv = gu[(size_t)p * 2 * FF + c] * s, uv = gu[(size_t)p * 2 * FF + FF + c] * s;
        v = beta * tanhf(gv / beta) * sigm(gv) * lbeta * tanhf(uv / lbeta);
        h[(size_t)p * FF + c] = v;
    }
    if (!aq)
        return;

    float amax = fabsf(v);   // as k_quant: amax / 127 per span, q to nearest, the scale per 32, s * sum(q) per mg
    for (int o = 16; o; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (aq > 32) {
        if (!lane)
            wmax[w] = amax;
        __syncthreads();
        for (int j = 0; j < aq / 32; j++)
            amax = fmaxf(amax, wmax[(w & ~(aq / 32 - 1)) + j]);
    }
    const float s = amax / 127.0f;
    const int q = s > 0 ? __float2int_rn(v / s) : 0;
    int sum = q;
    for (int o = mg / 2; o; o >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (p < 0)
        return;
    const size_t o = (size_t)p * FF + c;
    qa.q[o] = (int8_t)q;
    if (!lane)
        qa.s[o / 32] = s;
    if (mg && !(lane & (mg - 1)))
        qa.m[o / mg] = s * (float)sum;
}

// the FFN's output yg[t] = the token's resident experts' rows times their weights, then through its convolution added
// to the stream (the rows before it in its segment, which the convolution reads, gathered again here)
__global__ void k_fres(const float* yd, const int* pos, const float* wts, float* yg, const float* ring, size_t rstride, const float* w,
                       float scale, float* cur, int T, const Meta* m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const int t = (int)(i / D), c = (int)(i % D), g = m->tseg[t];
    auto gather = [&](int u) {
        float s = 0;
        for (int k = 0; k < TOPK; k++) {
            const int p = pos[u * TOPK + k];
            if (p >= 0)
                s += wts[u * TOPK + k] * yd[(size_t)p * D + c];
        }
        return s;
    };

    float in[NC];   // as conv(): in(t - j) inside the segment, else the ring's row
    in[0] = gather(t);
    yg[i] = in[0];
    for (int j = 1; j < NC; j++) {
        const int p = m->pos[t] - j;
        in[j] = t - j >= m->s0[g] ? gather(t - j) : p < 0 ? 0.f : ring[m->sslot[g] * rstride + (size_t)(p % INK_NCR) * NCH + c];
    }
    float s = in[0];
    for (int k = 0; k < NC; k++)
        s += w[c * NC + k] * in[NC - 1 - k];
    cur[i] += s * scale;
}

// 8 consecutive weights from element i (16-byte aligned), format WT: 0 f32, 1 f16, 2 bf16
template <int WT> __device__ __forceinline__ void ldw8(const void* W, size_t i, float* f) {
    if (WT == 0) {
        const float4 a = __ldg((const float4*)((const float*)W + i)), b = __ldg((const float4*)((const float*)W + i) + 1);
        f[0] = a.x, f[1] = a.y, f[2] = a.z, f[3] = a.w, f[4] = b.x, f[5] = b.y, f[6] = b.z, f[7] = b.w;
        return;
    }
    const uint4 u = __ldg((const uint4*)((const uint16_t*)W + i));
    const uint32_t w[4] = { u.x, u.y, u.z, u.w };
    for (int k = 0; k < 4; k++) {
        const float2 x = WT == 1 ? __half22float2(*(const __half2*)&w[k])
                                 : make_float2(__uint_as_float(w[k] << 16), __uint_as_float(w[k] & 0xffff0000u));
        f[2 * k] = x.x;
        f[2 * k + 1] = x.y;
    }
}

__device__ __forceinline__ float dot8(const float* w, const float4& a, const float4& b) {
    return w[0] * a.x + w[1] * a.y + w[2] * a.z + w[3] * a.w + w[4] * b.x + w[5] * b.y + w[6] * b.z + w[7] * b.w;
}

// Y[M][N] = X[M][K] W[N][K]^T for few outputs and rows (the router, the sinks): a block 4 outputs, its threads over K,
// 8 weights of each output a thread a step, 8 rows a pass (each activation load serves the 4 outputs; K % 8 == 0)
template <int WT> __global__ void __launch_bounds__(256) k_gemv_n(const void* W, const float* X, float* Y, int M, int N, int K) {
    __shared__ float red[8][4 * 8];
    const int n0 = blockIdx.x * 4, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    for (int m0 = 0; m0 < M; m0 += 8) {
        const int mm = min(8, M - m0);
        float acc[4][8] = {};
        for (int k = 8 * threadIdx.x; k < K; k += 8 * 256) {
            float wv[4][8];
#pragma unroll
            for (int o = 0; o < 4; o++)
                if (n0 + o < N)
                    ldw8<WT>(W, (size_t)(n0 + o) * K + k, wv[o]);
                else
                    for (int e = 0; e < 8; e++)
                        wv[o][e] = 0;
#pragma unroll
            for (int r = 0; r < 8; r++)
                if (r < mm) {
                    const float4 a = *(const float4*)(X + (size_t)(m0 + r) * K + k), b = *(const float4*)(X + (size_t)(m0 + r) * K + k + 4);
#pragma unroll
                    for (int o = 0; o < 4; o++)
                        acc[o][r] += dot8(wv[o], a, b);
                }
        }
#pragma unroll
        for (int r = 0; r < 8; r++)
            if (r < mm)
#pragma unroll
                for (int o = 0; o < 4; o++) {
                    const float v = warp_sum(acc[o][r]);
                    if (!l)
                        red[w][o * 8 + r] = v;
                }
        __syncthreads();
        if (threadIdx.x < 32) {
            const int o = threadIdx.x / 8, r = threadIdx.x % 8;
            if (n0 + o < N && r < mm) {
                float a = 0;
                for (int v = 0; v < 8; v++)
                    a += red[v][o * 8 + r];
                Y[(size_t)(m0 + r) * N + n0 + o] = a;
            }
        }
        __syncthreads();
    }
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

// a block of 256 a draft block, KV head and key split, as k_attn_pf: its SQR rows (query qi = row / G, head row % G),
// keys in tiles of SKT staged in shared memory (f16), the context's before the block's; scores 3 rows x 1 key a thread,
// the output 3 rows x 4 dims. The tiles split over gridDim.z blocks, 4 tiles a block at least (the every-position
// layer reads the whole context); each split's softmax partials (max, sum, values a row) into part, merged by the last
// block of the (draft block, KV head) to finish
__device__ unsigned g_scnt[INK_NDM * AKV];
__global__ void __launch_bounds__(256)
    k_sattn(const float* q, const float* k, const float* v, InkKV c, bool window, float* out, const Meta* m, float* part) {
    __shared__ __align__(16) float sq[SQR][SQ];
    __shared__ __align__(16) __half sk[SKT][KLD], sv[SKT][KLD];
    __shared__ float ss[SQR][SKT + 1];
    __shared__ float sm[SQR], sl[SQR], sa[SQR];
    const int g = blockIdx.x, kh = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    if (g >= m->nseg)
        return;

    const int r0 = m->s0[g], P = m->pos[r0];
    const int j0 = window ? max(0, P - (SWIN - 1)) : 0, nc = P - j0, nk = nc + SBS;
    const int nt = (nk + SKT - 1) / SKT, ne = min((int)gridDim.z, (nt + 3) / 4), sp = blockIdx.z;   // tiles, splits used
    if (sp >= ne)
        return;
    const int kb = sp * nt / ne * SKT, ke = min(nk, (sp + 1) * nt / ne * SKT);
    for (int i = tid; i < SQR * HD; i += 256) {
        const int qi = i / (G * HD), h = i / HD % G, d = i % HD;
        sq[qi * G + h][d] = q[((size_t)(r0 + qi) * AH + kh * G + h) * HD + d] * rsqrtf((float)HD);
    }
    for (int i = tid; i < SQR; i += 256) {
        sm[i] = -INFINITY;
        sl[i] = 0;
    }

    float acc[3][4] = {};
    for (int k0 = kb; k0 < ke; k0 += SKT) {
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
    if (ne == 1) {
        for (int i = 0; i < 3; i++) {
            const int row = 3 * w + i, qi = row / G, h = row % G;
            for (int u = 0; u < 4; u++)
                out[((size_t)(r0 + qi) * AH + kh * G + h) * HD + 4 * lane + u] = acc[i][u] / sl[row];
        }
        return;
    }

    float* pb = part + (size_t)(g * AKV + kh) * gridDim.z * SQR * (HD + 2);   // this (draft block, KV head)'s partials
    float* pp = pb + (size_t)sp * SQR * (HD + 2);
    for (int i = 0; i < 3; i++)
        for (int u = 0; u < 4; u++)
            pp[(3 * w + i) * (HD + 2) + 2 + 4 * lane + u] = acc[i][u];
    for (int row = tid; row < SQR; row += 256) {
        pp[row * (HD + 2)] = sm[row];
        pp[row * (HD + 2) + 1] = sl[row];
    }
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (!tid) {
        last = atomicAdd(&g_scnt[g * AKV + kh], 1u) == (unsigned)ne - 1;
        if (last)
            g_scnt[g * AKV + kh] = 0;
    }
    __syncthreads();
    if (!last)
        return;

    for (int i = tid; i < SQR * HD; i += 256) {
        const int row = i / HD, e = i % HD, qi = row / G, h = row % G;
        float M = -INFINITY, L = 0, A = 0;
        for (int s = 0; s < ne; s++)
            M = fmaxf(M, __ldcg(pb + ((size_t)s * SQR + row) * (HD + 2)));
        for (int s = 0; s < ne; s++) {
            const float* x = pb + ((size_t)s * SQR + row) * (HD + 2);
            const float f = expf(__ldcg(x) - M);
            L += __ldcg(x + 1) * f;
            A += __ldcg(x + 2 + e) * f;
        }
        out[((size_t)(r0 + qi) * AH + kh * G + h) * HD + e] = A / L;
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

// the draft rows' logits plus the Markov head's bias (-inf past the real vocabulary), for their candidates
__global__ void k_sbias(float* lg, const float* b2, int n) {
    const size_t idx = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (idx >= (size_t)n * NV)
        return;

    const int v = (int)(idx % NV);
    lg[idx] = v < NVU ? lg[idx] + b2[v] : -INFINITY;
}

// a Markov step over each draft block's candidates (row i's logits + b2, op_sample_cand): candidate v's score cap
// tanh((x_v + W_2[v] . mk) / cap), a thread a candidate (W_2 bf16 [NVU][SMR]); the draft the best (ties: the lower id),
// its softmax probability over the candidates
constexpr int SPK = 8;   // candidates a thread at most (op_sample_cand's cap / 256)
__global__ void __launch_bounds__(256) k_spick(const float* cval, const int* cidx, const int* ccnt, int ccap, const __nv_bfloat16* w2,
                                               const float* mk, float cap, int i, int* did, float* conf) {
    __shared__ __align__(16) float smk[SMR];
    __shared__ float bv[8], bs[8];
    __shared__ int bi[8];
    const int g = blockIdx.x, r = g * SBS + i, tid = threadIdx.x, l = tid & 31, w = tid >> 5;
    for (int k = tid; k < SMR; k += 256)
        smk[k] = mk[g * SMR + k];
    __syncthreads();

    const int n = min(ccnt[r], ccap);
    float sc[SPK], best = -INFINITY;
    int bix = 0x7fffffff;
#pragma unroll
    for (int k = 0; k < SPK; k++) {
        const int c = tid + 256 * k;
        sc[k] = -INFINITY;
        if (c >= n)
            continue;
        const int v = cidx[(size_t)r * ccap + c];
        const uint4* wr = (const uint4*)(w2 + (size_t)v * SMR);
        float d = 0;
        for (int j = 0; j < SMR / 8; j++) {
            float wf[8];
            cvt8<2>(__ldg(wr + j), wf);
            const float4 a = *(const float4*)&smk[8 * j], b = *(const float4*)&smk[8 * j + 4];
            d += dot8(wf, a, b);
        }
        sc[k] = rankable(cap * tanhf((cval[(size_t)r * ccap + c] + d) / cap));
        if (sc[k] > best || (sc[k] == best && v < bix)) {
            best = sc[k];
            bix = v;
        }
    }

    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bix, o);
        if (ov > best || (ov == best && oi < bix)) {
            best = ov;
            bix = oi;
        }
    }
    if (!l) {
        bv[w] = best;
        bi[w] = bix;
    }
    __syncthreads();
    best = bv[0];
    bix = bi[0];
    for (int k = 1; k < 8; k++)
        if (bv[k] > best || (bv[k] == best && bi[k] < bix)) {
            best = bv[k];
            bix = bi[k];
        }

    float s = 0;
#pragma unroll
    for (int k = 0; k < SPK; k++)
        s += sc[k] > -INFINITY ? __expf(sc[k] - best) : 0.f;
    s = warp_sum(s);
    if (!l)
        bs[w] = s;
    __syncthreads();
    if (!tid) {
        float t = 0;
        for (int k = 0; k < 8; k++)
            t += bs[k];
        did[i * INK_NDM + g] = bix;
        conf[i * INK_NDM + g] = 1.f / t;
    }
}

}   // namespace

void ink_mix(const float* blocks, int nb, size_t bstride, const float* cur, const float* query, int nq, float* out, size_t ostride, InkNorm nw,
             int T, cudaStream_t st) {
    cu_launch(k_mix, T, MXT, 0, st, blocks, nb, bstride, cur, query, nq, out, ostride, nw, T);
}

void ink_gate_in(const float* x, const float* msg, float* cat, int T, cudaStream_t st) {
    cu_launch(k_gate_in, T, 256, 0, st, x, msg, cat, T);
}

void ink_gate_out(float* x, const float* msg, const float* gf, const float* nw, float eps, int T, cudaStream_t st) {
    cu_launch(k_gate_out, T, 256, 0, st, x, msg, gf, nw, eps, T);
}

void ink_gates(const InkGates& gt, int nc, float* dn, float* gss, float eps, int T, cudaStream_t st) {
    cu_launch(k_gdown<2>, dim3(RANK / 4, nc), 256, 0, st, gt, dn, T);
    cu_launch(k_gup<2>, GB, INK_GU, 0, st, gt, nc, dn, gss, T);
    cu_launch(k_gnorm, dim3(T, nc), 256, 0, st, gt, gss, eps, T);
}

void ink_to16(const void* src, int st, void* dst, int dt, size_t n, cudaStream_t s) {
    cu_launch(k_to16, blocks(n, 256), 256, 0, s, src, st, dst, dt, n);
}

void ink_kvq(const float* kr, const float* vr, const float* ring, size_t rstride, const float* kw, const float* vw, const float* kt, const float* vt,
             float scale, float* q, float* r, const float* qc, const float* rc, float thr, float rthr, float eps, bool global, float alpha, float floor_,
             InkKV kv, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_kvq, dim3(T, 1 + AH / 8), 256, 0, st, kr, vr, ring, rstride, kw, vw, kt, vt, scale, q, r, qc, rc, thr, rthr, eps, global,
              alpha, floor_, kv, T, m);
}

bool ink_attn(const float* q, const float* r, const float* sink, const float* rel, InkKV kv, bool global, const float* gate, float* out,
              int T, const Meta* m, CuAct qa, cudaStream_t st) {
    static bool attr[16] = {};   // per device
    int dev = 0;
    cudaGetDevice(&dev);
    if (!attr[dev]) {
        cudaFuncSetAttribute(k_attn_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ATT_SMEM);
        attr[dev] = true;
    }
    if (T >= ATT_T) {   // prompt chunks: query tiles (at most T / QT plus a partial one a segment)
        cu_launch(k_attn_pf, dim3((T + QT - 1) / QT + MS, AKV), 256, ATT_SMEM, st, q, r, sink, rel, kv, global, gate, out, m);
        return false;
    } else {   // decode rows: the keys split over blocks, more for a global visit (every position) than a window's 1024
        const int ns = std::max(1, std::min(global ? 32 : 4, ASP / T));
        const dim3 grid(T, AKV, ns);
        if (kv.kvt == KV_F16)
            cu_launch(k_attn<KV_F16>, grid, 32 * AW, 0, st, q, r, sink, rel, kv, global, gate, out, qa, T, m);
        else if (kv.kvt == KV_BF16)
            cu_launch(k_attn<KV_BF16>, grid, 32 * AW, 0, st, q, r, sink, rel, kv, global, gate, out, qa, T, m);
        else
            cu_launch(k_attn<KV_F32>, grid, 32 * AW, 0, st, q, r, sink, rel, kv, global, gate, out, qa, T, m);
    }
    return qa.q;
}

void ink_ores(const float* ao, const float* ring, size_t rstride, const float* w, float scale, float* cur, float* push, int T, const Meta* m,
              cudaStream_t st) {
    cu_launch(k_ores, blocks((size_t)T * D, 256), 256, 0, st, ao, ring, rstride, w, scale, cur, push, T, m);
}

void ink_route(const float* lg, const float* b, float scale, const float* ds, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot,
               int* off, int* rows, int* pos, int* nmiss, cudaStream_t st) {
    cu_launch(k_route, 1, T > RS ? RT : std::min(RT, NE * T), 0, st, lg, b, scale, ds, T, ids, wts, slot, ng, gslot, off, rows, pos, nmiss);
}

void ink_situ(const float* gu, float* h, const int* ids, const int* pos, const float* gs, float beta, float lbeta, int T, CuAct qa,
              int code, cudaStream_t st) {
    static_assert(FF % 128 == 0, "spans inside an assignment");
    cu_launch(k_situ, blocks((size_t)T * TOPK * FF, 256), 256, 0, st, gu, h, ids, pos, gs, beta, lbeta, T, qa, code >> 8, code & 255);
}

void ink_fres(const float* yd, const int* pos, const float* wts, float* yg, const float* ring, size_t rstride, const float* w, float scale,
              float* cur, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_fres, blocks((size_t)T * D, 256), 256, 0, st, yd, pos, wts, yg, ring, rstride, w, scale, cur, T, m);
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

void ink_gemv_n(const void* W, int wt, const float* X, float* Y, int M, int N, int K, cudaStream_t st) {
    if (wt == 0)
        cu_launch(k_gemv_n<0>, blocks(N, 4), 256, 0, st, W, X, Y, M, N, K);
    else if (wt == 1)
        cu_launch(k_gemv_n<1>, blocks(N, 4), 256, 0, st, W, X, Y, M, N, K);
    else
        cu_launch(k_gemv_n<2>, blocks(N, 4), 256, 0, st, W, X, Y, M, N, K);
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

void ink_sattn(const float* q, const float* k, const float* v, InkKV kv, bool window, float* o, int nd, const Meta* m, float* part,
               cudaStream_t st) {
    cu_launch(k_sattn, dim3(nd, AKV, std::max(1, INK_SSPLIT / nd)), 256, 0, st, q, k, v, kv, window, o, m, part);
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

void ink_sbias(float* logits, const float* b2, int n, cudaStream_t st) {
    cu_launch(k_sbias, blocks((size_t)n * NV, 256), 256, 0, st, logits, b2, n);
}

void ink_spick(const float* cval, const int* cidx, const int* ccnt, int ccap, const void* w2, const float* mk, float cap, int i, int* did,
               float* conf, int nd, cudaStream_t st) {
    if (ccap > 256 * SPK)
        abort();
    cu_launch(k_spick, nd, 256, 0, st, cval, cidx, ccnt, ccap, (const __nv_bfloat16*)w2, mk, cap, i, did, conf);
}
