// GPU ops of Inkling 2 Mini (rt/ink_ops.h). Straightforward kernels: correctness first, tuned later.
#include "ink_ops.h"
#include "../model/inkling-2-mini.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace {

using namespace ink;
constexpr int G = AH / AKV;   // query heads a KV head

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}


// the sums over the block of n values a thread (n <= 32), in every thread's v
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

// ---- embedding, depth mix, loop gates

constexpr int DT = D / 256;   // a row's floats per thread (blocks of 256)

// one block of 256 a token: the states in registers, their norms and query dots in one block reduction
__global__ void k_mix(const float* blocks, int nb, size_t bstride, const float* cur, const float* query, int nq, float* out, size_t ostride,
                      int T) {
    const int t = blockIdx.x;
    if (t >= T)
        return;

    const int ns = nb + 1;
    float x[6][DT];
    float red[6 * 5];
    for (int s = 0; s < ns; s++) {
        const float* src = (s < nb ? blocks + s * bstride : cur) + (size_t)t * D;
        red[s] = 0;
        for (int i = 0; i < DT; i++) {
            x[s][i] = src[threadIdx.x + i * 256];
            red[s] += x[s][i] * x[s][i];
        }
        for (int q = 0; q < nq; q++) {
            float d = 0;
            for (int i = 0; i < DT; i++)
                d += x[s][i] * query[q * D + threadIdx.x + i * 256];
            red[ns + s * nq + q] = d;
        }
    }

    block_sums<30>(red, ns * (1 + nq));
    float inv[6];
    for (int s = 0; s < ns; s++)
        inv[s] = rsqrtf(red[s] / D + 1e-6f);
    const float sc = rsqrtf((float)D);
    for (int q = 0; q < nq; q++) {
        float p[6], mx = -INFINITY, sum = 0;
        for (int s = 0; s < ns; s++) {
            p[s] = red[ns + s * nq + q] * inv[s] * sc;
            mx = fmaxf(mx, p[s]);
        }
        for (int s = 0; s < ns; s++) {
            p[s] = expf(p[s] - mx);
            sum += p[s];
        }
        float* o = out + q * ostride + (size_t)t * D;
        for (int i = 0; i < DT; i++) {
            float a = 0;
            for (int s = 0; s < ns; s++)
                a += p[s] * inv[s] * x[s][i];
            o[threadIdx.x + i * 256] = a / sum;
        }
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

__global__ void k_gate_out(float* x, const float* msg, const float* g, const float* f, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        x[i] = x[i] - tanhf(f[i]) * x[i] + tanhf(g[i]) * msg[i];
}

// ---- short convolutions (the ring holds raw inputs, NCH floats a row)

__device__ __forceinline__ float conv_in(const float* x, int C, const float* ring, size_t rstride, int t, int j, const Meta* m, int c) {
    const int g = m->tseg[t];
    if (t - j >= m->s0[g])
        return x[(size_t)(t - j) * C + c];
    const int p = m->pos[t] - j;
    return p < 0 ? 0.f : ring[m->sslot[g] * rstride + (size_t)(p % INK_NCR) * NCH + c];
}

__global__ void k_conv(const float* x, int C, const float* ring, size_t rstride, const float* w, const float* taps, int heads, float scale,
                       float* out, int T, const Meta* m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * C)
        return;

    const int t = (int)(i / C), c = (int)(i % C);
    float in[NC];
    for (int j = 0; j < NC; j++)
        in[j] = j ? conv_in(x, C, ring, rstride, t, j, m, c) : x[i];   // in[j]: the input j tokens back
    float s = in[0];
    for (int k = 0; k < NC; k++)
        s += w[c * NC + k] * in[NC - 1 - k];
    if (taps) {
        const float* tp = taps + ((size_t)t * heads + c / (C / heads)) * NC;
        for (int lag = 0; lag < NC; lag++)
            s += tp[lag] * in[lag];
    }
    out[i] = s * scale;
}

__global__ void k_conv_keep(const float* x, int C, float* ring, size_t rstride, int T, const Meta* m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * C)
        return;

    const int t = (int)(i / C), c = (int)(i % C), g = m->tseg[t];
    if (t < m->s0[g] + m->sn[g] - INK_NCR)
        return;
    ring[m->sslot[g] * rstride + (size_t)(m->pos[t] % INK_NCR) * NCH + c] = x[i];
}

// ---- attention inputs, KV pages, attention

// one warp a head: 24 q, 8 k, 8 v, 24 r heads a token
__global__ void k_qkvr(float* q, float* k, float* v, float* r, const float* qc, const float* rc, float thr, float rthr, float eps, bool global,
                       float alpha, float floor_, int T, const Meta* m) {
    const int t = blockIdx.x, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (t >= T)
        return;

    const float tau = global ? 1.f + alpha * logf(fmaxf(1.f, (m->pos[t] + 1) / floor_)) : 1.f;
    for (int h = w; h < AH + 2 * AKV + AH; h += blockDim.x >> 5) {
        if (h < AH) {   // q: 128 a head, 4 a lane
            float* x = q + ((size_t)t * AH + h) * HD;
            float a[4], ss = 0;
            for (int i = 0; i < 4; i++) {
                a[i] = x[l + 32 * i] * qc[h * HD + l + 32 * i];
                ss += a[i] * a[i];
            }
            const float f = thr / fmaxf(sqrtf(warp_sum(ss)), thr) * tau;
            for (int i = 0; i < 4; i++)
                x[l + 32 * i] = a[i] * f;
        } else if (h < AH + AKV) {
            float* x = k + ((size_t)t * AKV + h - AH) * HD;
            float ss = 0;
            for (int i = 0; i < 4; i++)
                ss += x[l + 32 * i] * x[l + 32 * i];
            const float f = thr / fmaxf(sqrtf(warp_sum(ss)), thr);
            for (int i = 0; i < 4; i++)
                x[l + 32 * i] *= f;
        } else if (h < AH + 2 * AKV) {
            float* x = v + ((size_t)t * AKV + h - AH - AKV) * HD;
            float ss = 0;
            for (int i = 0; i < 4; i++)
                ss += x[l + 32 * i] * x[l + 32 * i];
            const float f = rsqrtf(warp_sum(ss) / HD + eps);
            for (int i = 0; i < 4; i++)
                x[l + 32 * i] *= f;
        } else {   // r: 16 a head, lanes 0 .. 15
            const int hh = h - AH - 2 * AKV;
            float* x = r + ((size_t)t * AH + hh) * NREL;
            const float a = l < NREL ? x[l] * rc[hh * NREL + l] : 0.f;
            const float f = rthr / fmaxf(sqrtf(warp_sum(a * a)), rthr) * tau;
            if (l < NREL)
                x[l] = a * f;
        }
    }
}

__device__ __forceinline__ size_t kv_at(const Meta* m, int g, int p, int nvis, int vi, int which) {
    const int pg = m->page[m->poff[g] + p / KP];
    return ((size_t)pg * nvis * 2 + vi * 2 + which) * KP * KVD + (size_t)(p % KP) * KVD;
}

__global__ void k_kv_put(const float* k, const float* v, void* kv, int nvis, int vi, int kvt, int T, const Meta* m) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * KVD)
        return;

    const int t = (int)(i / KVD), e = (int)(i % KVD), g = m->tseg[t];
    stk(kv, kv_at(m, g, m->pos[t], nvis, vi, 0) + e, kvt, k[i]);
    stk(kv, kv_at(m, g, m->pos[t], nvis, vi, 1) + e, kvt, v[i]);
}

// a block (4 warps) a token and KV head: its G query heads; the keys spread over the warps, an online softmax each,
// merged at the end with the virtual sink
__global__ void k_attn(const float* q, const float* r, const float* sink, const float* rel, const void* kv, int nvis, int vi, int kvt,
                       bool global, float* out, int T, const Meta* m) {
    __shared__ float tab[G][EXT];
    __shared__ float wm[4][G], wl[4][G], wacc[4][G][HD];
    const int t = blockIdx.x, kh = blockIdx.y, w = threadIdx.x >> 5, l = threadIdx.x & 31;
    if (t >= T)
        return;

    const int p = m->pos[t], g = m->tseg[t];
    const int j0 = global ? 0 : max(0, p - WIN + 1), nd = min(EXT, p + 1);
    for (int i = threadIdx.x; i < G * nd; i += blockDim.x) {   // the bias by distance, less the sink
        const int h = kh * G + i / nd, d = i % nd;
        const float* rr = r + ((size_t)t * AH + h) * NREL;
        float s = 0;
        for (int c = 0; c < NREL; c++)
            s += rr[c] * rel[d * NREL + c];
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

    for (int j = j0 + w; j <= p; j += 4) {
        const size_t ko = kv_at(m, g, j, nvis, vi, 0) + kh * HD, vo = kv_at(m, g, j, nvis, vi, 1) + kh * HD;
        float kk[4], vv[4];
        for (int i = 0; i < 4; i++) {
            kk[i] = ldk(kv, ko + l + 32 * i, kvt);
            vv[i] = ldk(kv, vo + l + 32 * i, kvt);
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
        for (int k = 0; k < 4; k++)
            M = fmaxf(M, wm[k][h]);
        float L = expf(-M), A = 0;
        for (int k = 0; k < 4; k++) {
            if (wm[k][h] == -INFINITY)
                continue;
            const float f = expf(wm[k][h] - M);
            L += wl[k][h] * f;
            A += wacc[k][h][e] * f;
        }
        out[((size_t)t * AH + kh * G + h) * HD + e] = A / L;
    }
}

// ---- MoE

__global__ void k_topk(const float* lg, const float* b, float scale, const float* ds, int T, int* ids, float* wts) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T)
        return;

    float s[NE / 32], v[NE / 32];
    for (int j = 0; j < NE / 32; j++) {
        const int e = j * 32 + lane;
        s[j] = sigm(lg[(size_t)t * NE + e]);
        v[j] = s[j] + b[e];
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

// as rt/dsf.cu's: one block of NE threads, groups of resident experts (ascending id), their rows, pos per assignment
__global__ void k_moe_plan(const int* ids, const int* slot, int n, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss) {
    __shared__ int cnt[NE], sc[NE], base[NE], miss;
    const int e = threadIdx.x;
    cnt[e] = 0;
    if (!e)
        miss = 0;
    __syncthreads();
    for (int i = e; i < n; i += NE) {
        if (slot[ids[i]] >= 0)
            atomicAdd(&cnt[ids[i]], 1);
        else
            atomicAdd(&miss, 1);
    }

    __syncthreads();
    if (!e)
        *nmiss = miss;
    sc[e] = cnt[e] * 1024 + (cnt[e] > 0);   // inclusive scan of (rows, groups) packed
    __syncthreads();
    for (int o = 1; o < NE; o <<= 1) {
        const int v = e >= o ? sc[e - o] : 0;
        __syncthreads();
        sc[e] += v;
        __syncthreads();
    }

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

    __syncthreads();
    for (int i = e; i < n; i += NE) {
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

__global__ void k_moe_gather(const float* yd, const int* pos, const float* wts, float* y, int T) {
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

__global__ void k_softcap(float* lg, int rows, int nv, int nvu, float cap) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * nv)
        return;

    lg[i] = (int)(i % nv) < nvu ? cap * tanhf(lg[i] / cap) : -INFINITY;
}

}   // namespace

void ink_mix(const float* blocks, int nb, size_t bstride, const float* cur, const float* query, int nq, float* out, size_t ostride, int T,
             cudaStream_t st) {
    cu_launch(k_mix, T, 256, 0, st, blocks, nb, bstride, cur, query, nq, out, ostride, T);
}

void ink_gate_in(const float* x, const float* msg, float* cat, int T, cudaStream_t st) {
    cu_launch(k_gate_in, T, 256, 0, st, x, msg, cat, T);
}

void ink_gate_out(float* x, const float* msg, const float* g, const float* f, int T, cudaStream_t st) {
    cu_launch(k_gate_out, blocks((size_t)T * D, 256), 256, 0, st, x, msg, g, f, (size_t)T * D);
}

void ink_conv(const float* x, int C, const float* ring, size_t rstride, const float* w, const float* taps, int heads, float scale, float* out,
              int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_conv, blocks((size_t)T * C, 256), 256, 0, st, x, C, ring, rstride, w, taps, heads, scale, out, T, m);
}

void ink_conv_keep(const float* x, int C, float* ring, size_t rstride, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_conv_keep, blocks((size_t)T * C, 256), 256, 0, st, x, C, ring, rstride, T, m);
}

void ink_qkvr(float* q, float* k, float* v, float* r, const float* qc, const float* rc, float thr, float rthr, float eps, bool global,
              float alpha, float floor_, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_qkvr, T, 256, 0, st, q, k, v, r, qc, rc, thr, rthr, eps, global, alpha, floor_, T, m);
}

void ink_kv_put(const float* k, const float* v, void* kv, int nvis, int vi, int kvt, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_kv_put, blocks((size_t)T * KVD, 256), 256, 0, st, k, v, kv, nvis, vi, kvt, T, m);
}

void ink_attn(const float* q, const float* r, const float* sink, const float* rel, const void* kv, int nvis, int vi, int kvt, bool global,
              float* out, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_attn, dim3(T, AKV), 128, 0, st, q, r, sink, rel, kv, nvis, vi, kvt, global, out, T, m);
}

void ink_route(const float* lg, const float* b, float scale, const float* ds, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot,
               int* off, int* rows, int* pos, int* nmiss, cudaStream_t st) {
    cu_launch(k_topk, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, scale, ds, T, ids, wts);
    cu_launch(k_moe_plan, 1, NE, 0, st, ids, slot, T * TOPK, ng, gslot, off, rows, pos, nmiss);
}

void ink_situ(const float* gu, float* h, const int* ids, const int* pos, const float* gs, float beta, float lbeta, int T, cudaStream_t st) {
    cu_launch(k_situ, blocks((size_t)T * TOPK * FF, 256), 256, 0, st, gu, h, ids, pos, gs, beta, lbeta, T);
}

void ink_moe_gather(const float* yd, const int* pos, const float* wts, float* y, int T, cudaStream_t st) {
    cu_launch(k_moe_gather, blocks((size_t)T * D, 256), 256, 0, st, yd, pos, wts, y, T);
}

void ink_softcap(float* lg, int rows, int nv, int nvu, float cap, cudaStream_t st) {
    cu_launch(k_softcap, blocks((size_t)rows * nv, 256), 256, 0, st, lg, rows, nv, nvu, cap);
}
