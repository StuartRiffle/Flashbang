// GPU ops of DeepSeek V4.1 Flash (rt/dsf_ops.h). Straightforward kernels but the attention's, on the tensor cores
// (tool/check_dsf.cu checks it).
#include "dsf_ops.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>

namespace {

constexpr int D = 5120, NB = 4, MIX = 24;                         // copy width, copies, coefficients a sublayer
constexpr int AH = 64, AD = 512, WIN = 128, RING = DSF_RING;      // heads, latent, window, ring rows
constexpr int IH = 32, ID = 128, ITOP = 512, CBS = 8, CTOP = 2048;   // indexer heads, size, kept; candidate blocks
constexpr int NE = 384, MK = 6, FF = 2304;                        // experts, experts a token, expert FFN width
constexpr int SNE = DSF_SNE, SMK = DSF_SMK;                       // DSpark's

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

// a score to select by: NaN and -inf rank as the lowest finite float, so a row of NaN (an overflow upstream) still picks
// real, distinct indices; it once left the routing with its sentinel id, which wrote past its array
__device__ __forceinline__ float rankable(float x) {
    return fmaxf(x, -FLT_MAX);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// the sum over the block, in every thread
__device__ float block_sum(float v) {
    __shared__ float s[32];
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (!l)
        s[w] = v;
    __syncthreads();
    v = threadIdx.x < nw ? s[threadIdx.x] : 0.f;
    if (!w)
        v = warp_sum(v);
    if (!threadIdx.x)
        s[0] = v;
    __syncthreads();
    v = s[0];
    __syncthreads();
    return v;
}

// the exclusive prefix sum over the block's threads, in each thread; the total in *tot
__device__ int block_scan(int v, int* tot) {
    __shared__ int s[33];
    const int l = threadIdx.x & 31, w = threadIdx.x >> 5, nw = (blockDim.x + 31) >> 5;
    int x = v;
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (l >= o)
            x += y;
    }

    __syncthreads();
    if (l == 31)
        s[w] = x;
    __syncthreads();
    if (!threadIdx.x) {
        int a = 0;
        for (int i = 0; i < nw; i++) {
            const int b = s[i];
            s[i] = a;
            a += b;
        }

        s[32] = a;
    }

    __syncthreads();
    const int r = s[w] + x - v;
    *tot = s[32];
    __syncthreads();
    return r;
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

// ---- hyper-connections

__global__ void k_hc_mix(const float* raw, const float* R, const float* sc, const float* b, float eps, float heps, int iters, float* mix) {
    const int t = blockIdx.x;
    const float* r = R + (size_t)t * NB * D;
    float ss = 0;
    for (int i = threadIdx.x; i < NB * D; i += blockDim.x)
        ss += r[i] * r[i];
    ss = block_sum(ss);
    if (threadIdx.x)
        return;

    const float rs = rsqrtf(ss / (NB * D) + eps);
    const float* m = raw + (size_t)t * MIX;
    float* o = mix + (size_t)t * MIX;
    for (int j = 0; j < NB; j++) {
        o[j] = sigm(m[j] * rs * sc[0] + b[j]) + heps;
        o[NB + j] = 2 * sigm(m[NB + j] * rs * sc[1] + b[NB + j]);
    }

    float c[NB][NB];
    for (int j = 0; j < NB; j++) {   // softmax over each row, + heps
        float mx = -INFINITY, s = 0;
        for (int k = 0; k < NB; k++)
            mx = fmaxf(mx, c[j][k] = m[2 * NB + j * NB + k] * rs * sc[2] + b[2 * NB + j * NB + k]);
        for (int k = 0; k < NB; k++)
            s += c[j][k] = expf(c[j][k] - mx);
        for (int k = 0; k < NB; k++)
            c[j][k] = c[j][k] / s + heps;
    }

    for (int it = 0; it < iters; it++) {   // a column normalization, then row and column ones
        if (it) {
            for (int j = 0; j < NB; j++) {
                float s = 0;
                for (int k = 0; k < NB; k++)
                    s += c[j][k];
                for (int k = 0; k < NB; k++)
                    c[j][k] /= s + heps;
            }
        }

        for (int k = 0; k < NB; k++) {
            float s = 0;
            for (int j = 0; j < NB; j++)
                s += c[j][k];
            for (int j = 0; j < NB; j++)
                c[j][k] /= s + heps;
        }
    }

    for (int j = 0; j < NB; j++)
        for (int k = 0; k < NB; k++)
            o[2 * NB + j * NB + k] = c[j][k];
}

__global__ void k_hc_pre(const float* R, const float* mix, int ldm, const float* w, float* out, float eps) {
    const int t = blockIdx.x;
    const float* r = R + (size_t)t * NB * D;
    const float* p = mix + (size_t)t * ldm;
    const float p0 = p[0], p1 = p[1], p2 = p[2], p3 = p[3];
    float y[D / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        y[k] = p0 * r[i] + p1 * r[D + i] + p2 * r[2 * D + i] + p3 * r[3 * D + i];
        ss += y[k] * y[k];
    }

    float* o = out + (size_t)t * D;
    float rs = 1;
    if (w)
        rs = rsqrtf(block_sum(ss) / D + eps);
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        o[i] = w ? y[k] * rs * w[i] : y[k];
    }
}

__device__ __forceinline__ void hc_post(float* R, float yv, const float* m, int t, int d) {
    float* r = R + (size_t)t * NB * D;
    float x[NB];
#pragma unroll
    for (int j = 0; j < NB; j++)
        x[j] = r[j * D + d];
#pragma unroll
    for (int k = 0; k < NB; k++) {
        float v = m[NB + k] * yv;
#pragma unroll
        for (int j = 0; j < NB; j++)
            v += m[2 * NB + j * NB + k] * x[j];
        r[k * D + d] = v;
    }
}

__global__ void k_hc_post(float* R, const float* y, const float* mix, float* P) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    const float* m = mix + (size_t)t * MIX;
    hc_post(R, y[(size_t)t * D + d], m, t, d);
    if (P && !blockIdx.x && threadIdx.x < NB)
        P[t * NB + threadIdx.x] = m[threadIdx.x];
}

__global__ void k_combine(float* R, float* P, const float* mix, const float* yg, const float* yr, const int* nmiss, const float* ys) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    const size_t i = (size_t)t * D + d;
    float y = ys[i];
    if (yg)
        y += yg[i];
    if (*nmiss)
        y += yr[i];
    const float* m = mix + (size_t)t * MIX;
    hc_post(R, y, m, t, d);
    if (!blockIdx.x && threadIdx.x < NB)
        P[t * NB + threadIdx.x] = m[threadIdx.x];
}

// ---- attention pieces

__global__ void k_rope(float* x, int T, int heads, int hd, size_t ld, const float* fr, const Meta* m, int shift, int inv, int gmaj) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * heads * 32)
        return;

    const int pr = (int)(i % 32), h = (int)(i / 32 % heads), t = (int)(i / 32 / heads);
    const int p = m->pos[t] - shift;
    float* v = gmaj ? x + ((size_t)(h / 8) * T + t) * 8 * hd + (size_t)(h % 8) * hd : x + (size_t)t * ld + (size_t)h * hd;
    v += hd - 64 + 2 * pr;
    float s, c;
    sincosf((float)p * fr[pr], &s, &c);
    if (inv)
        s = -s;
    const float a = v[0], b = v[1];
    v[0] = a * c - b * s;
    v[1] = a * s + b * c;
}

__global__ void k_ring_put(const float* kv, void* ring, size_t sstride, int kvt, const Meta* m) {
    const int t = blockIdx.x;
    const size_t base = (size_t)m->slot[t] * sstride + (size_t)(m->pos[t] % RING) * AD;
    for (int d = threadIdx.x; d < AD; d += blockDim.x)
        stk(ring, base + d, kvt, kv[(size_t)t * AD + d]);
}

__global__ void k_compress(const float* kv, const float* sc, int ratio, const float* tail, size_t tstride, const float* w, float eps,
                           float* out, const Meta* m) {
    const int t = blockIdx.x, p = m->pos[t];
    if (ratio == 2 && !(p & 1))
        return;

    const bool row = t > m->s0[m->tseg[t]];   // the group's first token is the row before (else the slot's tail of the group)
    const float* tl = tail + (size_t)m->slot[t] * tstride + (size_t)((p >> 1) % DSF_TG) * 2 * AD;
    const float* pk = row ? kv + (size_t)(t - 1) * AD : tl;
    const float* ps = row ? sc + (size_t)(t - 1) * AD : tl + AD;
    float v[AD / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < AD / 256; k++) {
        const int d = threadIdx.x + k * 256;
        const float x1 = kv[(size_t)t * AD + d];
        if (ratio == 1) {
            v[k] = x1;
        } else {
            const float a = ps[d], b = sc[(size_t)t * AD + d], mx = fmaxf(a, b), ea = expf(a - mx), eb = expf(b - mx);
            v[k] = (pk[d] * ea + x1 * eb) / (ea + eb);
        }
        ss += v[k] * v[k];
    }

    const float rs = rsqrtf(block_sum(ss) / AD + eps);
#pragma unroll
    for (int k = 0; k < AD / 256; k++) {
        const int d = threadIdx.x + k * 256;
        out[(size_t)t * AD + d] = v[k] * rs * w[d];
    }
}

__global__ void k_tail(const float* kv, const float* sc, float* tail, size_t tstride, const Meta* m) {
    const int s = blockIdx.x;
    if (s >= m->nseg || m->sn[s] <= 0)
        return;

    for (int t = max(m->s0[s], m->s0[s] + m->sn[s] - 2 * DSF_TG); t < m->s0[s] + m->sn[s]; t++) {
        if (m->pos[t] & 1)
            continue;

        float* o = tail + (size_t)m->sslot[s] * tstride + (size_t)((m->pos[t] >> 1) % DSF_TG) * 2 * AD;
        for (int d = threadIdx.x; d < AD; d += blockDim.x) {
            o[d] = kv[(size_t)t * AD + d];
            o[AD + d] = sc[(size_t)t * AD + d];
        }
    }
}

__global__ void k_latent_put(const float* lat, const float* ik, void* pages, int kvt, int ratio, const Meta* m) {
    const int t = blockIdx.x, p = m->pos[t];
    if ((p + 1) % ratio)
        return;

    const int j = p / ratio, per = KP / ratio, s = m->tseg[t];
    const int page = m->page[m->poff[s] + j * ratio / KP], row = j % per;
    const size_t base = (size_t)page * per * (AD + ID);
    for (int d = threadIdx.x; d < AD; d += blockDim.x)
        stk(pages, base + (size_t)row * AD + d, kvt, lat[(size_t)t * AD + d]);
    for (int d = threadIdx.x; d < ID; d += blockDim.x)
        stk(pages, base + (size_t)per * AD + (size_t)row * ID + d, kvt, ik[(size_t)t * ID + d]);
}

// latent j's (index key's) element offset in a source's pages
__device__ __forceinline__ size_t lat_at(const Meta* m, int s, int j, int ratio, bool key) {
    const int per = KP / ratio, page = m->page[m->poff[s] + j * ratio / KP], row = j % per;
    const size_t base = (size_t)page * per * (AD + ID);
    return key ? base + (size_t)per * AD + (size_t)row * ID : base + (size_t)row * AD;
}

// ---- the indexer

constexpr int IT = 32;   // keys a scoring block

__global__ void __launch_bounds__(256) k_idx_score(const float* q, const float* w, const void* pages, int kvt, int ratio, float* sc, int cap,
                                                   const uint8_t* cmask, int t0, const Meta* m) {
    __shared__ float qs[IH][ID];
    __shared__ float ks[IT][ID + 1];
    __shared__ float red[8][IT];
    const int qi = blockIdx.y, t = t0 + qi, j0 = blockIdx.x * IT;
    const int vis = (m->pos[t] + 1) / ratio, s = m->tseg[t];
    if (j0 >= vis)
        return;

    for (int i = threadIdx.x; i < IH * ID; i += 256)
        qs[i / ID][i % ID] = q[(size_t)t * IH * ID + i];
    for (int i = threadIdx.x; i < IT * ID; i += 256) {
        const int k = i / ID, d = i % ID, j = j0 + k;
        ks[k][d] = j < vis ? ldk(pages, lat_at(m, s, j, ratio, true) + d, kvt) : 0.f;
    }

    __syncthreads();
    const int k = threadIdx.x % IT, hg = threadIdx.x / IT;   // key, a group of 4 heads
    float acc = 0;
#pragma unroll
    for (int hh = 0; hh < 4; hh++) {
        const int h = hg * 4 + hh;
        float dot = 0;
#pragma unroll 8
        for (int d = 0; d < ID; d++)
            dot += qs[h][d] * ks[k][d];
        acc += fmaxf(dot, 0.f) * w[(size_t)t * IH + h] * (1.f / 64);   // w / sqrt(IH ID)
    }

    red[hg][k] = acc;
    __syncthreads();
    if (threadIdx.x < IT) {
        const int j = j0 + threadIdx.x;
        float v = 0;
        for (int g = 0; g < 8; g++)
            v += red[g][threadIdx.x];
        if (cmask && vis > CBS * CTOP && !cmask[(size_t)t * (cap / CBS) + j / CBS])
            v = -INFINITY;
        if (j < vis)
            sc[(size_t)qi * cap + j] = v;
    }
}

__device__ __forceinline__ uint32_t okey(float f) {   // order-preserving
    const uint32_t u = __float_as_uint(f);
    return u & 0x80000000u ? ~u : u | 0x80000000u;
}

// over the threads' bins (hist, n bins, bins b..b+per-1 a thread): the bin b with at least need values at or above it and
// fewer above; *above: the values above it
__device__ int find_bin(const uint32_t* hist, int n, int need, int* above) {
    __shared__ int res[2];
    const int per = (n + blockDim.x - 1) / blockDim.x, b0 = n - (threadIdx.x + 1) * per;   // thread 0: the top bins
    int c = 0;
    for (int b = b0; b < b0 + per; b++)
        if (b >= 0)
            c += hist[b];
    int tot;
    const int before = block_scan(c, &tot);   // the values in higher bins than this thread's
    if (before < need && before + c >= need) {
        int a = before;
        for (int b = b0 + per - 1; b >= b0; b--) {
            if (b < 0)
                continue;
            if (a + (int)hist[b] >= need) {
                res[0] = b;
                res[1] = a;
                break;
            }
            a += hist[b];
        }
    }

    __syncthreads();
    *above = res[1];
    const int r = res[0];
    __syncthreads();
    return r;
}

// the K-th largest key of key(i), i < n (n > K): its value and how many of that value to keep (the rest are above)
template <class F> __device__ void kth_key(F key, int n, int K, uint32_t* thr, int* ntie) {
    __shared__ uint32_t hist[4096];
    int need = K, above;
    uint32_t prefix = 0;
    const int shifts[3] = { 20, 8, 0 }, bits[3] = { 12, 12, 8 };
    for (int lv = 0; lv < 3; lv++) {
        const int nb = 1 << bits[lv];
        for (int i = threadIdx.x; i < nb; i += blockDim.x)
            hist[i] = 0;
        __syncthreads();
        for (int i = threadIdx.x; i < n; i += blockDim.x) {
            const uint32_t k = key(i);
            if (lv == 0 || (k >> (shifts[lv] + bits[lv])) == prefix)
                atomicAdd(&hist[(k >> shifts[lv]) & (nb - 1)], 1u);
        }

        __syncthreads();
        const int b = find_bin(hist, nb, need, &above);
        need -= above;
        prefix = prefix << bits[lv] | (uint32_t)b;
    }

    *thr = prefix;
    *ntie = need;
}

// keep(i) for i < n: the values above thr and the first ntie equal to it; emit(i, rank) in order of i
template <class F, class E> __device__ void collect(F key, int n, uint32_t thr, int ntie, E emit) {
    const int per = (n + blockDim.x - 1) / blockDim.x, i0 = threadIdx.x * per, i1 = min(n, i0 + per);
    int gt = 0, eq = 0;
    for (int i = i0; i < i1; i++) {
        const uint32_t k = key(i);
        gt += k > thr;
        eq += k == thr;
    }

    int tg, te;
    int gb = block_scan(gt, &tg), eb = block_scan(eq, &te);
    for (int i = i0; i < i1; i++) {
        const uint32_t k = key(i);
        if (k > thr) {
            emit(i, gb + min(eb, ntie));
            gb++;
        } else if (k == thr) {
            if (eb < ntie)
                emit(i, gb + eb);
            eb++;
        }
    }
}

__global__ void __launch_bounds__(1024) k_idx_top(const float* sc, int cap, int ratio, int* sel, int t0, const Meta* m) {
    const int qi = blockIdx.x, t = t0 + qi, vis = (m->pos[t] + 1) / ratio;
    int* o = sel + (size_t)t * ITOP;
    if (vis <= ITOP) {
        for (int i = threadIdx.x; i < ITOP; i += blockDim.x)
            o[i] = i < vis ? i : -1;
        return;
    }

    const float* x = sc + (size_t)qi * cap;
    auto key = [x](int i) { return okey(x[i]); };
    uint32_t thr;
    int ntie;
    kth_key(key, vis, ITOP, &thr, &ntie);
    collect(key, vis, thr, ntie, [o](int i, int r) { o[r] = i; });
}

__global__ void __launch_bounds__(1024) k_cand(const float* sc, int cap, int ratio, uint8_t* cmask, int t0, const Meta* m) {
    const int qi = blockIdx.x, t = t0 + qi, vis = (m->pos[t] + 1) / ratio, nb = (vis + CBS - 1) / CBS;
    if (nb <= CTOP)
        return;

    const float* x = sc + (size_t)qi * cap;
    uint8_t* o = cmask + (size_t)t * (cap / CBS);
    auto key = [x, vis, nb](int b) {   // a block's best score; the newest block first of all
        if (b == nb - 1)
            return 0xffffffffu;
        float v = -INFINITY;
        for (int j = b * CBS; j < min(vis, b * CBS + CBS); j++)
            v = fmaxf(v, x[j]);
        return okey(v);
    };

    uint32_t thr;
    int ntie;
    kth_key(key, nb, CTOP, &thr, &ntie);
    for (int b = threadIdx.x; b < nb; b += blockDim.x)
        o[b] = 0;
    __syncthreads();
    collect(key, nb, thr, ntie, [o](int b, int) { o[b] = 1; });
}

// ---- sparse latent attention on the tensor cores, as rt/hy.cu's k_attn: a block per (token, 32 heads, split of the keys), 32 keys
// a tile; a warp owns 64 of the 512 dims in q.K and P V, and four heads in the softmax between
constexpr int AB = 32, AT = 32, AW = 64, KW = AD / AW;   // heads a block, keys a tile, dims a warp, warps
struct AttnMem {
    __half k[AT][AD];
    float s[KW][AB][AT];   // the warps' parts of the scores
    __half p[AB][AT];
    float f[AB];           // what the tile's new maximum leaves of the sums so far
};

// c (16 x 8) += a (16 x 16, row major) b (16 x 8, column major): f16 in, f32 sums
__device__ __forceinline__ void mma(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ uint32_t h2(__half a, __half b) {
    const __half2 h = __halves2half2(a, b);
    return *(const uint32_t*)&h;
}

__global__ void __launch_bounds__(KW * 32) k_attn(const float* q, const void* ring, size_t sstride, const void* pages, int ratio, const int* sel,
                                                  int kvt, const float* sink, float* out, float* part, int T, const Meta* m) {
    extern __shared__ char smem[];
    AttnMem& M = *(AttnMem*)smem;
    constexpr int G = AB / 16;   // the block's groups of 16 heads: the tensor cores' rows
    const int t = blockIdx.y, h0 = blockIdx.x * AB, ns = gridDim.z, i = threadIdx.x, w = i >> 5, lane = i & 31;
    const int r = lane >> 2, c = 2 * (lane & 3), d0 = w * AW;   // a fragment's row (and row + 8), its pair of columns
    const int p = m->pos[t], s = m->tseg[t], nw = min(p + 1, WIN);
    const int* st = sel ? sel + (size_t)t * ITOP : nullptr;
    int ns1 = 0;
    if (st) {   // the selection is ascending with -1 after
        for (int j = i; j < ITOP; j += blockDim.x)
            ns1 += st[j] >= 0;
        ns1 = (int)block_sum((float)ns1);
    }

    const int nk = nw + ns1;   // the window's keys, then the selected latents
    const int k0 = (int)((int64_t)nk * blockIdx.z / ns), k1 = (int)((int64_t)nk * (blockIdx.z + 1) / ns);

    uint32_t qa[G][AW / 16][4];
    const float* qh = q + ((size_t)t * AH + h0) * AD + d0 + c;
    const float scale = rsqrtf((float)AD);
    auto q2 = [qh, scale](int h, int d) {
        const __half2 v = __floats2half2_rn(qh[h * AD + d] * scale, qh[h * AD + d + 1] * scale);
        return *(const uint32_t*)&v;
    };
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int k = 0; k < AW / 16; k++) {
            qa[g][k][0] = q2(g * 16 + r, k * 16);
            qa[g][k][1] = q2(g * 16 + r + 8, k * 16);
            qa[g][k][2] = q2(g * 16 + r, k * 16 + 8);
            qa[g][k][3] = q2(g * 16 + r + 8, k * 16 + 8);
        }

    float acc[G][AW / 8][4] = {}, mx[AB / KW], l[AB / KW] = {};
#pragma unroll
    for (int j = 0; j < AB / KW; j++)
        mx[j] = -1e30f;

    for (int kb = k0; kb < k1; kb += AT) {
        const int nt = min(AT, k1 - kb);
        __syncthreads();
        for (int j = i; j < AT * (AD / 8); j += blockDim.x) {   // 8 dims of a key at a time
            const int kk = j / (AD / 8), d = j % (AD / 8) * 8;
            uint4* o = (uint4*)&M.k[kk][d];
            if (kk >= nt) {
                *o = make_uint4(0, 0, 0, 0);
                continue;
            }

            const int x = kb + kk;
            const void* src = x < nw ? ring : pages;
            const size_t off = (x < nw ? (size_t)m->slot[t] * sstride + (size_t)((p - nw + 1 + x) % RING) * AD : lat_at(m, s, st[x - nw], ratio, false)) + d;
            if (kvt == KV_F16)
                *o = *(const uint4*)((const __half*)src + off);
            else
#pragma unroll
                for (int e = 0; e < 8; e++)
                    M.k[kk][d + e] = __float2half(ldk(src, off + e, kvt));
        }

        __syncthreads();
#pragma unroll
        for (int kg = 0; kg < AT / 8; kg++) {   // q.K
            float v[G][4] = {};
            const __half* kr = &M.k[kg * 8 + r][d0 + c];
#pragma unroll
            for (int k = 0; k < AW / 16; k++) {
                const uint32_t kv[2] = { *(const uint32_t*)(kr + k * 16), *(const uint32_t*)(kr + k * 16 + 8) };
#pragma unroll
                for (int g = 0; g < G; g++)
                    mma(v[g], qa[g][k], kv);
            }

#pragma unroll
            for (int g = 0; g < G; g++) {
                float *a = &M.s[w][g * 16 + r][kg * 8 + c], *b = &M.s[w][g * 16 + r + 8][kg * 8 + c];
                a[0] = v[g][0], a[1] = v[g][1], b[0] = v[g][2], b[1] = v[g][3];
            }
        }

        __syncthreads();
#pragma unroll
        for (int j = 0; j < AB / KW; j++) {   // the softmax under a running maximum
            const int h = w * (AB / KW) + j;
            float v = 0;
#pragma unroll
            for (int x = 0; x < KW; x++)
                v += M.s[x][h][lane];
            float tm = lane < nt ? v : -1e30f;
            for (int o = 16; o; o >>= 1)
                tm = fmaxf(tm, __shfl_xor_sync(0xffffffffu, tm, o));
            tm = fmaxf(tm, mx[j]);
            const float f = expf(mx[j] - tm);
            const __half e = __float2half(lane < nt ? expf(v - tm) : 0.f);
            M.p[h][lane] = e;
            l[j] = l[j] * f + warp_sum(__half2float(e));
            mx[j] = tm;
            if (!lane)
                M.f[h] = f;
        }

        __syncthreads();

        uint32_t pa[G][AT / 16][4];
#pragma unroll
        for (int g = 0; g < G; g++) {
            const float f0 = M.f[g * 16 + r], f1 = M.f[g * 16 + r + 8];
#pragma unroll
            for (int n = 0; n < AW / 8; n++)
                acc[g][n][0] *= f0, acc[g][n][1] *= f0, acc[g][n][2] *= f1, acc[g][n][3] *= f1;
#pragma unroll
            for (int k = 0; k < AT / 16; k++) {
                pa[g][k][0] = *(const uint32_t*)&M.p[g * 16 + r][k * 16 + c];
                pa[g][k][1] = *(const uint32_t*)&M.p[g * 16 + r + 8][k * 16 + c];
                pa[g][k][2] = *(const uint32_t*)&M.p[g * 16 + r][k * 16 + 8 + c];
                pa[g][k][3] = *(const uint32_t*)&M.p[g * 16 + r + 8][k * 16 + 8 + c];
            }
        }
#pragma unroll
        for (int k = 0; k < AT / 16; k++)   // P V
#pragma unroll
            for (int n = 0; n < AW / 8; n++) {
                const int d = d0 + n * 8 + r, x = k * 16 + c;
                const uint32_t kv[2] = { h2(M.k[x][d], M.k[x + 1][d]), h2(M.k[x + 8][d], M.k[x + 9][d]) };
#pragma unroll
                for (int g = 0; g < G; g++)
                    mma(acc[g][n], pa[g][k], kv);
            }
    }

    // rows of 512 sums over their weights' sum and the sink's, or (split keys) the partial sums, their maximum and weight for
    // k_attn_join
    __syncthreads();
    if (lane < AB / KW) {
        const int h = h0 + w * (AB / KW) + lane;
        if (ns == 1) {
            const float tm = fmaxf(mx[lane], sink[h]), f = expf(mx[lane] - tm);
            M.f[h - h0] = f / (l[lane] * f + expf(sink[h] - tm));
        } else {
            float* pp = part + (((size_t)t * AH + h) * ns + blockIdx.z) * (AD + 2);
            pp[AD] = mx[lane];
            pp[AD + 1] = l[lane];
        }
    }

    __syncthreads();
#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int x = 0; x < 2; x++) {
            const int h = g * 16 + r + 8 * x;
            const float f = ns == 1 ? M.f[h] : 1.f;
            float* o = ns == 1 ? out + ((size_t)((h0 + h) / 8) * T + t) * 8 * AD + (size_t)(h % 8) * AD : part + (((size_t)t * AH + h0 + h) * ns + blockIdx.z) * (AD + 2);
#pragma unroll
            for (int n = 0; n < AW / 8; n++) {
                o[d0 + n * 8 + c] = acc[g][n][2 * x] * f;
                o[d0 + n * 8 + c + 1] = acc[g][n][2 * x + 1] * f;
            }
        }
}

__global__ void k_attn_join(const float* part, const float* sink, int T, float* out, int ns) {
    const int th = blockIdx.x, h = th % AH;   // token * AH + head
    float* o = out + ((size_t)(h / 8) * T + th / AH) * 8 * AD + (size_t)(h % 8) * AD;
    const float* pp = part + (size_t)th * ns * (AD + 2);
    const float sk = sink[h];
    float M = sk;
    for (int z = 0; z < ns; z++)
        M = fmaxf(M, pp[z * (AD + 2) + AD]);
    float L = expf(sk - M);
    for (int z = 0; z < ns; z++)
        L += pp[z * (AD + 2) + AD + 1] * expf(pp[z * (AD + 2) + AD] - M);
    for (int d = threadIdx.x; d < AD; d += blockDim.x) {
        float a = 0;
        for (int z = 0; z < ns; z++)
            a += pp[z * (AD + 2) + d] * expf(pp[z * (AD + 2) + AD] - M);
        o[d] = a / L;
    }
}

__global__ void k_group_cat(const float* x, float* out, int T, int n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * 8 * n)
        return;

    const int t = (int)(i / (8 * n)), g = (int)(i / n % 8), j = (int)(i % n);
    out[i] = x[((size_t)g * T + t) * n + j];
}

// ---- MoE

// the best MK_ of NE_ (the model's 6 of 384, DSpark's 3 of 128)
template <int NE_ = NE, int MK_ = MK>
__global__ void k_topk(const float* lg, const float* b, const float* bv, float scale, int T, int* ids, float* wts, const Meta* m) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T)
        return;

    const float* bias = bv && m->rp[t][1] ? bv : b;
    float s[NE_ / 32], v[NE_ / 32];
    for (int j = 0; j < NE_ / 32; j++) {
        const int e = j * 32 + lane;
        const float x = lg[(size_t)t * NE_ + e];
        s[j] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
        v[j] = rankable(s[j] + bias[e]);
    }

    float top[MK_];
    int ix[MK_];
    for (int k = 0; k < MK_; k++) {
        float bvv = -INFINITY, bs = 0;
        int bi = 1 << 30;
        for (int j = 0; j < NE_ / 32; j++)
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
        for (int k = 0; k < MK_; k++)
            sum += top[k];
        for (int k = 0; k < MK_; k++) {
            ids[t * MK_ + k] = ix[k];
            wts[t * MK_ + k] = top[k] / (sum + 1e-20f) * scale;
        }
    }
}

// as rt/ops.cu's moe_plan: one block of NE_ threads, groups of resident experts (ascending id), their rows, pos per assignment
template <int NE_ = NE, int MK_ = MK>
__global__ void k_moe_plan(const int* ids, const int* slot, int n, int* ng, int* gslot, int* off, int* rows, int* pos, int* nmiss) {
    __shared__ int cnt[NE_], sc[NE_], base[NE_], miss;
    const int e = threadIdx.x;
    cnt[e] = 0;
    if (!e)
        miss = 0;
    __syncthreads();
    for (int i = e; i < n; i += NE_) {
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
    for (int o = 1; o < NE_; o <<= 1) {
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

    if (e == NE_ - 1) {
        *ng = sc[e] & 1023;
        off[sc[e] & 1023] = sc[e] >> 10;
    }

    __syncthreads();
    // each group's rows in token order: k_gemv_g's passes of 8 make a row's bits depend on its place in the group, so
    // it is the same place in every run
    if (cnt[e])
        for (int i = 0, p = base[e]; i < n; i++)
            if (ids[i] == e) {
                rows[p] = i / MK_;
                pos[i] = p++;
            }
    for (int i = e; i < n; i += NE_)
        if (slot[ids[i]] < 0)
            pos[i] = -1;
}

__device__ __forceinline__ float swiglu(float g, float u, float c) {
    g = fminf(g, c);
    u = fminf(fmaxf(u, -c), c);
    return g * sigm(g) * u;
}

__global__ void k_swiglu_rows(const float* gu, float* h, size_t n, float c) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        h[i] = swiglu(gu[i / FF * 2 * FF + i % FF], gu[i / FF * 2 * FF + FF + i % FF], c);
}

__global__ void k_swiglu(float* g, const float* u, size_t n, float c) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        g[i] = swiglu(g[i], u[i], c);
}

template <int MK_ = MK> __global__ void k_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const int t = (int)(i / D), d = (int)(i % D);
    float s = 0;
    for (int k = 0; k < MK_; k++) {
        const int p = pos[t * MK_ + k];
        if (p >= 0)
            s += wts[t * MK_ + k] * yd[(size_t)p * D + d];
    }

    yg[i] = s;
}

__global__ void __launch_bounds__(256)
    k_lot_sum(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* z) {
    const int u = blockIdx.x, e0 = start[u], e1 = start[u + 1];
    float* y = z + (size_t)tok[u] * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0;
        for (int e = e0; e < e1; e++)
            s += wts[ent[2 * e]] * yd[(size_t)ent[2 * e + 1] * D + d];
        y[d] += s;
    }
}

__global__ void k_add_rows(float* z, const float* y, const int* idx) {
    const int u = blockIdx.x;
    float* o = z + (size_t)idx[u] * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        o[d] += y[(size_t)u * D + d];
}

// ---- DSpark

constexpr int SBS = DSF_SBS, SMR = DSF_SMR;   // a draft block's rows, the Markov head's rank

__global__ void k_hc_mean(const float* R, float* out, int ldo) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    const float* r = R + (size_t)t * NB * D;
    out[(size_t)t * ldo + i] = 0.25f * (r[i] + r[D + i] + r[2 * D + i] + r[3 * D + i]);
}

// row t of a drafting segment's block (rows s0 .. s0 + SBS - 1 at positions s + 1 .. s + SBS), head blockIdx.y: over the
// segment's window of target latents (positions max(0, s - 127) .. s of the slot's ring) and the block's own rows kb
__global__ void k_spark_attn(const float* q, const void* ring, size_t sstride, int kvt, const float* kb, const float* sink, float* out,
                             int T, const Meta* m) {
    __shared__ float qs[AD], sc[WIN + SBS];
    const int t = blockIdx.x, h = blockIdx.y, t0 = m->s0[m->tseg[t]], s = m->pos[t0] - 1;
    const int w0 = max(0, s - WIN + 1), nw = s - w0 + 1, nk = nw + SBS;
    const size_t rb = (size_t)m->slot[t] * sstride;
    for (int d = threadIdx.x; d < AD; d += blockDim.x)
        qs[d] = q[(size_t)t * AH * AD + (size_t)h * AD + d];
    __syncthreads();

    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5, nwp = blockDim.x >> 5;
    for (int j = wp; j < nk; j += nwp) {
        float a = 0;
        if (j < nw) {
            const size_t b = rb + (size_t)((w0 + j) % RING) * AD;
            for (int d = lane; d < AD; d += 32)
                a += qs[d] * ldk(ring, b + d, kvt);
        } else {
            const float* k = kb + (size_t)(t0 + j - nw) * AD;
            for (int d = lane; d < AD; d += 32)
                a += qs[d] * k[d];
        }
        a = warp_sum(a);
        if (!lane)
            sc[j] = a * rsqrtf((float)AD);
    }
    __syncthreads();

    float mx = sink[h];
    for (int j = 0; j < nk; j++)
        mx = fmaxf(mx, sc[j]);
    __syncthreads();
    for (int j = threadIdx.x; j < nk; j += blockDim.x)
        sc[j] = expf(sc[j] - mx);
    __syncthreads();
    float sum = expf(sink[h] - mx);
    for (int j = 0; j < nk; j++)
        sum += sc[j];

    float* o = out + ((size_t)(h / 8) * T + t) * 8 * AD + (size_t)(h % 8) * AD;
    for (int d = threadIdx.x; d < AD; d += blockDim.x) {
        float a = 0;
        for (int j = 0; j < nw; j++)
            a += sc[j] * ldk(ring, rb + (size_t)((w0 + j) % RING) * AD + d, kvt);
        for (int j = nw; j < nk; j++)
            a += sc[j] * kb[(size_t)(t0 + j - nw) * AD + d];
        o[d] = a / sum;
    }
}

// the Markov head's input at step i of drafting segment g: its token ids[g][i]'s row of m1 (bf16 or f16, SMR wide)
__global__ void k_spark_embed(const void* m1, int f16, const int* ids, int i, float* e) {
    const int g = blockIdx.x, tk = ids[g * (SBS + 1) + i];
    for (int d = threadIdx.x; d < SMR; d += blockDim.x) {
        const size_t k = (size_t)tk * SMR + d;
        e[(size_t)g * SMR + d] = f16 ? __half2float(((const __half*)m1)[k]) : __bfloat162float(((const __nv_bfloat16*)m1)[k]);
    }
}

// the draft after it: the argmax of logits row g * SBS + i plus the Markov bias row g (the first on ties) into
// ids[g][i + 1], and its confidence sigmoid(conf . [xc row | e row]) into cf[g][i]
__global__ void k_spark_pick(const float* logits, const float* bias, const float* xc, const float* e, const float* conf, int i, int* ids,
                             float* cf, int nv) {
    __shared__ float bvs[32];
    __shared__ int bis[32];
    const int g = blockIdx.x, r = g * SBS + i;
    const float *lr = logits + (size_t)r * nv, *br = bias + (size_t)g * nv;
    float bv = -INFINITY;
    int bi = 1 << 30;
    for (int v = threadIdx.x; v < nv; v += blockDim.x) {
        const float x = rankable(lr[v] + br[v]);
        if (x > bv) {
            bv = x;
            bi = v;
        }
    }
    for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    if (!lane) {
        bvs[w] = bv;
        bis[w] = bi;
    }

    float c = 0;
    for (int d = threadIdx.x; d < D; d += blockDim.x)
        c += conf[d] * xc[(size_t)r * D + d];
    for (int d = threadIdx.x; d < SMR; d += blockDim.x)
        c += conf[D + d] * e[(size_t)g * SMR + d];
    c = block_sum(c);   // (its barriers also publish bvs)
    if (!threadIdx.x) {
        for (int k = 1; k < nw; k++)
            if (bvs[k] > bvs[0] || (bvs[k] == bvs[0] && bis[k] < bis[0])) {
                bvs[0] = bvs[k];
                bis[0] = bis[k];
            }
        ids[g * (SBS + 1) + i + 1] = bis[0];
        cf[g * SBS + i] = sigm(c);
    }
}

// ---- Engram

__global__ void k_engram(float* R, const float* kv, const float* g, float eps, const Meta* m) {
    __shared__ float red[3 * NB][8];
    __shared__ float gate[NB];
    const int t = blockIdx.x;
    if (m->rp[t][1])
        return;   // an image token: gate 0

    float* r = R + (size_t)t * NB * D;
    const float* key = kv + (size_t)t * (NB + 1) * D;
    const float* val = key + NB * D;
    float a[3 * NB] = {};
    for (int i = threadIdx.x; i < D; i += blockDim.x)
#pragma unroll
        for (int c = 0; c < NB; c++) {
            const float x = r[c * D + i], k = key[c * D + i];
            a[c] += x * x;
            a[NB + c] += k * k;
            a[2 * NB + c] += x * k * g[c * D + i];
        }
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
    for (int j = 0; j < 3 * NB; j++) {
        a[j] = warp_sum(a[j]);
        if (!lane)
            red[j][w] = a[j];
    }

    __syncthreads();
    if (threadIdx.x < NB) {
        const int c = threadIdx.x;
        float sx = 0, sk = 0, dt = 0;
        for (int i = 0; i < 8; i++) {
            sx += red[c][i];
            sk += red[NB + c][i];
            dt += red[2 * NB + c][i];
        }

        const float dot = dt * rsqrtf(sx / D + eps) * rsqrtf(sk / D + eps) * rsqrtf((float)D);
        const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        gate[c] = sigm(dot < 0 ? -mag : mag);
    }

    __syncthreads();
    for (int i = threadIdx.x; i < D; i += blockDim.x)
#pragma unroll
        for (int c = 0; c < NB; c++)
            r[c * D + i] += gate[c] * val[i];
}

// ---- the vision encoder (rt/dsf_vision.h): f16 activations, f32 sums and residual

constexpr int VP = 14, VD = 1024, VFF = 2816, VK = 608;   // patch side, width, MLP width, a patch's values padded to 32

// patch i of a py x px grid (raster order) as f16 [hi values | the same again]: (v / 255 - 0.5) / 0.5 rounded to bf16,
// [3][14][14] then zeros to VK
__global__ void k_vis_patches(const uint8_t* img, int w, __half* out) {
    const int px = w / VP, y = blockIdx.x / px, x = blockIdx.x % px;
    for (int f = threadIdx.x; f < VK; f += blockDim.x) {
        float v = 0;
        if (f < 3 * VP * VP) {
            const int c = f / (VP * VP), ky = f / VP % VP, kx = f % VP;
            v = (img[((size_t)(y * VP + ky) * w + x * VP + kx) * 3 + c] / 255.f - 0.5f) / 0.5f;
            v = __bfloat162float(__float2bfloat16(v));
        }
        out[(size_t)blockIdx.x * 2 * VK + f] = out[(size_t)blockIdx.x * 2 * VK + VK + f] = __float2half(v);
    }
}

__global__ void k_vis_rms(const float* x, const float* w, __half* y, float eps) {
    const float* r = x + (size_t)blockIdx.x * VD;
    float v[VD / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < VD / 256; k++) {
        v[k] = r[threadIdx.x + k * 256];
        ss += v[k] * v[k];
    }

    const float rs = rsqrtf(block_sum(ss) / VD + eps);
#pragma unroll
    for (int k = 0; k < VD / 256; k++)
        y[(size_t)blockIdx.x * VD + threadIdx.x + k * 256] = __float2half(v[k] * rs * w[threadIdx.x + k * 256]);
}

// q and k of the 16 heads of 64: pairs (i, i + 32), turned by the patch's row (i < 16) or column, base 10000 over 32
__global__ void k_vis_rope(__half* qkv, int n, int px) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;   // (patch, q or k, head, pair)
    if (i >= (size_t)n * 2 * 16 * 32)
        return;

    const int pr = (int)(i % 32), h = (int)(i / 32 % 32), p = (int)(i / 32 / 32);
    __half* v = qkv + (size_t)p * 3 * VD + (size_t)h * 64;   // h < 16: q's heads, then k's
    const int pos = pr < 16 ? p / px : p % px;
    float s, c;
    sincosf(pos * powf(10000.f, -2.f * (pr % 16) / 32), &s, &c);
    const float a = __half2float(v[pr]), b = __half2float(v[pr + 32]);
    v[pr] = __float2half(a * c - b * s);
    v[pr + 32] = __float2half(b * c + a * s);
}

__global__ void k_vis_swiglu(const __half* gu, __half* h, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const float g = __half2float(gu[i / VFF * 2 * VFF + i % VFF]), u = __half2float(gu[i / VFF * 2 * VFF + VFF + i % VFF]);
        h[i] = __float2half(g * sigm(g) * u);
    }
}

// the aligner's 3 x 3 merge (F.unfold of the zero-padded grid): block b's row is [channel][ky][kx]
__global__ void k_vis_unfold(const __half* x, int px, int py, __half* out) {
    const int lw = (px + 2) / 3, by = blockIdx.x / lw, bx = blockIdx.x % lw;
    for (int f = threadIdx.x; f < 9 * VD; f += blockDim.x) {
        const int c = f / 9, ky = f % 9 / 3, kx = f % 3, y = by * 3 + ky, xx = bx * 3 + kx;
        out[(size_t)blockIdx.x * 9 * VD + f] = y < py && xx < px ? x[((size_t)y * px + xx) * VD + c] : __float2half(0.f);
    }
}

__global__ void k_gelu_h(const float* x, __half* y, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        y[i] = __float2half(0.5f * x[i] * (1.f + erff(x[i] * 0.70710678f)));
}

}   // namespace

void dsf_vis_patches(const uint8_t* img, int h, int w, void* out, cudaStream_t st) {
    k_vis_patches<<<(h / VP) * (w / VP), 256, 0, st>>>(img, w, (__half*)out);
}

void dsf_vis_rms(const float* x, const float* w, void* y, int rows, float eps, cudaStream_t st) {
    k_vis_rms<<<rows, 256, 0, st>>>(x, w, (__half*)y, eps);
}

void dsf_vis_rope(void* qkv, int n, int px, cudaStream_t st) {
    k_vis_rope<<<blocks((size_t)n * 2 * 16 * 32, 256), 256, 0, st>>>((__half*)qkv, n, px);
}

void dsf_vis_swiglu(const void* gu, void* h, int n, cudaStream_t st) {
    k_vis_swiglu<<<blocks((size_t)n * VFF, 256), 256, 0, st>>>((const __half*)gu, (__half*)h, (size_t)n * VFF);
}

void dsf_vis_unfold(const void* x, int px, int py, void* out, cudaStream_t st) {
    k_vis_unfold<<<((px + 2) / 3) * ((py + 2) / 3), 256, 0, st>>>((const __half*)x, px, py, (__half*)out);
}

void dsf_gelu_h(const float* x, void* y, size_t n, cudaStream_t st) {
    k_gelu_h<<<blocks(n, 256), 256, 0, st>>>(x, (__half*)y, n);
}

void dsf_hc_mix(const float* raw, const float* R, const float* scale, const float* base, float eps, float heps, int iters, float* mix,
                int T, cudaStream_t st) {
    cu_launch(k_hc_mix, T, 256, 0, st, raw, R, scale, base, eps, heps, iters, mix);
}

void dsf_hc_pre(const float* R, const float* mix, int ldm, const float* w, float* out, float eps, int T, cudaStream_t st) {
    cu_launch(k_hc_pre, T, 256, 0, st, R, mix, ldm, w, out, eps);
}

void dsf_hc_post(float* R, const float* y, const float* mix, float* P, int T, cudaStream_t st) {
    cu_launch(k_hc_post, dim3(D / 256, T), 256, 0, st, R, y, mix, P);
}

void dsf_combine(float* R, float* P, const float* mix, const float* yg, const float* yr, const int* nmiss, const float* ys, int T,
                 cudaStream_t st) {
    cu_launch(k_combine, dim3(D / 256, T), 256, 0, st, R, P, mix, yg, yr, nmiss, ys);
}

void dsf_rope(float* x, int T, int heads, int hd, size_t ld, const float* fr, const Meta* m, int shift, bool inv, bool gmaj,
              cudaStream_t st) {
    cu_launch(k_rope, blocks((size_t)T * heads * 32, 256), 256, 0, st, x, T, heads, hd, ld, fr, m, shift, (int)inv, (int)gmaj);
}

void dsf_ring_put(const float* kv, void* ring, size_t sstride, int kvt, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_ring_put, T, 128, 0, st, kv, ring, sstride, kvt, m);
}

void dsf_compress(const float* kv, const float* sc, int ratio, const float* tail, size_t tstride, const float* w, float eps, float* out,
                  int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_compress, T, 256, 0, st, kv, sc, ratio, tail, tstride, w, eps, out, m);
}

void dsf_tail(const float* kv, const float* sc, float* tail, size_t tstride, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_tail, T < MS ? T : MS, 256, 0, st, kv, sc, tail, tstride, m);
}

void dsf_latent_put(const float* lat, const float* ik, void* pages, int kvt, int ratio, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_latent_put, T, 128, 0, st, lat, ik, pages, kvt, ratio, m);
}

void dsf_idx_score(const float* q, const float* w, const void* pages, int kvt, int ratio, float* sc, int cap, const uint8_t* cmask, int t0,
                   int nq, const Meta* m, cudaStream_t st) {
    cu_launch(k_idx_score, dim3(blocks(cap, IT), nq), 256, 0, st, q, w, pages, kvt, ratio, sc, cap, cmask, t0, m);
}

void dsf_idx_top(const float* sc, int cap, int ratio, int* sel, int t0, int nq, const Meta* m, cudaStream_t st) {
    cu_launch(k_idx_top, nq, 1024, 0, st, sc, cap, ratio, sel, t0, m);
}

void dsf_cand(const float* sc, int cap, int ratio, uint8_t* cmask, int t0, int nq, const Meta* m, cudaStream_t st) {
    cu_launch(k_cand, nq, 1024, 0, st, sc, cap, ratio, cmask, t0, m);
}

void dsf_attn(const float* q, const void* ring, size_t sstride, const void* pages, int ratio, const int* sel, int kvt, const float* sink,
              float* out, float* part, int T, const Meta* m, cudaStream_t st) {
    const int ns = T <= 16 ? 16 : T <= 64 ? 4 : T <= 128 ? 2 : 1;   // key splits: decode-sized steps fill the GPU
    cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(AttnMem));
    cu_launch(k_attn, dim3(AH / AB, T, ns), KW * 32, sizeof(AttnMem), st, q, ring, sstride, pages, ratio, sel, kvt, sink, out, part, T, m);
    if (ns > 1)
        cu_launch(k_attn_join, T * AH, 128, 0, st, part, sink, T, out, ns);
}

void dsf_group_cat(const float* x, float* out, int T, int n, cudaStream_t st) {
    cu_launch(k_group_cat, blocks((size_t)T * 8 * n, 256), 256, 0, st, x, out, T, n);
}

void dsf_route(const float* lg, const float* b, const float* bv, float scale, int T, int* ids, float* wts, const int* slot, int* ng,
               int* gslot, int* off, int* rows, int* pos, int* nmiss, const Meta* m, cudaStream_t st) {
    cu_launch(k_topk<>, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, bv, scale, T, ids, wts, m);
    cu_launch(k_moe_plan<>, 1, NE, 0, st, ids, slot, T * MK, ng, gslot, off, rows, pos, nmiss);
}

void dsf_topk(const float* lg, const float* b, const float* bv, float scale, int T, int* ids, float* wts, const Meta* m, cudaStream_t st) {
    cu_launch(k_topk<>, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, bv, scale, T, ids, wts, m);
}

void dsf_lot_sum(const float* yd, const int* tok, const int* start, const int* ent, const float* wts, float* z, int nu, cudaStream_t st) {
    cu_launch(k_lot_sum, nu, 256, 0, st, yd, tok, start, ent, wts, z);
}

void dsf_add_rows(float* z, const float* y, const int* idx, int n, cudaStream_t st) {
    cu_launch(k_add_rows, n, 256, 0, st, z, y, idx);
}

void dsf_spark_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
                     int* rows, int* pos, int* nmiss, const Meta* m, cudaStream_t st) {
    cu_launch(k_topk<SNE, SMK>, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, nullptr, scale, T, ids, wts, m);
    cu_launch(k_moe_plan<SNE, SMK>, 1, SNE, 0, st, ids, slot, T * SMK, ng, gslot, off, rows, pos, nmiss);
}

void dsf_swiglu_rows(const float* gu, float* h, int rows, float c, cudaStream_t st) {
    cu_launch(k_swiglu_rows, blocks((size_t)rows * FF, 256), 256, 0, st, gu, h, (size_t)rows * FF, c);
}

void dsf_swiglu(float* g, const float* u, size_t n, float c, cudaStream_t st) {
    cu_launch(k_swiglu, blocks(n, 256), 256, 0, st, g, u, n, c);
}

void dsf_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st) {
    cu_launch(k_moe_gather<>, blocks((size_t)T * D, 256), 256, 0, st, yd, pos, wts, yg, T);
}

void dsf_spark_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st) {
    cu_launch(k_moe_gather<SMK>, blocks((size_t)T * D, 256), 256, 0, st, yd, pos, wts, yg, T);
}

void dsf_hc_mean(const float* R, float* out, int ldo, int T, cudaStream_t st) {
    cu_launch(k_hc_mean, dim3(D / 256, T), 256, 0, st, R, out, ldo);
}

void dsf_spark_attn(const float* q, const void* ring, size_t sstride, int kvt, const float* kb, const float* sink, float* out, int T,
                    const Meta* m, cudaStream_t st) {
    cu_launch(k_spark_attn, dim3(T, AH), 128, 0, st, q, ring, sstride, kvt, kb, sink, out, T, m);
}

void dsf_spark_embed(const void* m1, int f16, const int* ids, int i, float* e, int n, cudaStream_t st) {
    cu_launch(k_spark_embed, n, SMR, 0, st, m1, f16, ids, i, e);
}

void dsf_spark_pick(const float* logits, const float* bias, const float* xc, const float* e, const float* conf, int i, int* ids, float* cf,
                    int nv, int n, cudaStream_t st) {
    cu_launch(k_spark_pick, n, 512, 0, st, logits, bias, xc, e, conf, i, ids, cf, nv);
}

void dsf_engram(float* R, const float* kv, const float* g, float eps, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_engram, T, 256, 0, st, R, kv, g, eps, m);
}
