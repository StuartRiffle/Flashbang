// GPU ops of GLM 5.3 Flash (rt/glm_ops.h). Straightforward kernels: correctness first, tuned later.
#include "glm_ops.h"
#include "../cuda/launch.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cfloat>

namespace {

constexpr int D = 4096, NB = 4, MIX = 24;              // copy width, copies, coefficients a sublayer
constexpr int KH = 64, KD = 128, KQ = KH * KD;         // KDA heads, head size, width
constexpr int AH = 64, AD = 512, IH = 32, ID = 128;    // MLA heads, latent; indexer heads, size
constexpr int POOL = 4, ITOP = 512;                    // positions a pool, pools a query keeps
constexpr int NE = 288, MK = 8, FF = 2048;             // experts, experts a token, expert FFN width
constexpr size_t PE = GLM_PAGE;                        // a layer's page, elements
constexpr size_t OK_ = (size_t)KP * AD, OG_ = OK_ + (size_t)KP * ID, OP_ = OG_ + (size_t)KP * ID;   // keys, gates, pooled

__device__ __forceinline__ float sigm(float x) {
    return 1.f / (1.f + expf(-x));
}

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

unsigned segs(int T) {
    return T < MSX ? T : MSX;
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

// The coefficients, then the normed read, in a block of 1024 a token: the residual stays in its registers for both. The
// Sinkhorn runs in warp 0, a cell [row j][column k] in lane 4 j + k (lanes 16 .. 31 repeat them)
__global__ void __launch_bounds__(1024) k_hc_in(const float* raw, const float* R, const float* sc, const float* b, const float* w, float eps,
                                                float heps, int iters, float* mix, float* out) {
    __shared__ float pre[NB];
    constexpr int DT = D / 1024;
    const int t = blockIdx.x, i = threadIdx.x;
    const float* r = R + (size_t)t * NB * D;
    float v[NB][DT], ss = 0;
#pragma unroll
    for (int j = 0; j < NB; j++)
#pragma unroll
        for (int k = 0; k < DT; k++) {
            v[j][k] = r[j * D + i + k * 1024];
            ss += v[j][k] * v[j][k];
        }

    const float rs = rsqrtf(block_sum(ss) / (NB * D) + eps);
    if (i < 32) {
        const float* m = raw + (size_t)t * MIX;
        float* o = mix + (size_t)t * MIX;
        if (i < NB)
            pre[i] = o[i] = sigm(m[i] * rs * sc[0] + b[i]) + heps;
        else if (i < 2 * NB)
            o[i] = 2 * sigm(m[i] * rs * sc[1] + b[i]);

        auto sum = [](float x, int bit) {   // over a row's (bit 1) or a column's (bit 4) four lanes
            x += __shfl_xor_sync(0xffffffffu, x, bit);
            return x + __shfl_xor_sync(0xffffffffu, x, 2 * bit);
        };
        const int e = 2 * NB + (i & 15);
        float c = m[e] * rs * sc[2] + b[e], mx = fmaxf(c, __shfl_xor_sync(0xffffffffu, c, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        c = expf(c - mx);   // softmax over each row, + heps
        c = c / sum(c, 1) + heps;
        for (int it = 0; it < iters; it++) {   // a column normalization, then row and column ones
            if (it)
                c /= sum(c, 1) + heps;
            c /= sum(c, 4) + heps;
        }

        if (i < 16)
            o[e] = c;
    }

    __syncthreads();
    float y[DT];
    ss = 0;
#pragma unroll
    for (int k = 0; k < DT; k++) {
        y[k] = pre[0] * v[0][k] + pre[1] * v[1][k] + pre[2] * v[2][k] + pre[3] * v[3][k];
        ss += y[k] * y[k];
    }

    const float ys = rsqrtf(block_sum(ss) / D + eps);
#pragma unroll
    for (int k = 0; k < DT; k++)
        out[(size_t)t * D + i + k * 1024] = y[k] * ys * w[i + k * 1024];
}

__global__ void k_hc_mean(const float* R, const float* w, float* out, float eps) {
    const int t = blockIdx.x;
    const float* r = R + (size_t)t * NB * D;
    float y[D / 256], ss = 0;
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        y[k] = 0.25f * (r[i] + r[D + i] + r[2 * D + i] + r[3 * D + i]);
        ss += y[k] * y[k];
    }

    float* o = out + (size_t)t * D;
    const float rs = rsqrtf(block_sum(ss) / D + eps);
#pragma unroll
    for (int k = 0; k < D / 256; k++) {
        const int i = threadIdx.x + k * 256;
        o[i] = y[k] * rs * w[i];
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

__global__ void k_hc_post(float* R, const float* y, const float* mix) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    hc_post(R, y[(size_t)t * D + d], mix + (size_t)t * MIX, t, d);
}

__global__ void k_combine(float* R, const float* mix, const float* yg, const float* yr, const int* nmiss, const float* ys) {
    const int t = blockIdx.y, d = blockIdx.x * 256 + threadIdx.x;
    const size_t i = (size_t)t * D + d;
    float y = ys[i];
    if (yg)
        y += yg[i];
    if (*nmiss)
        y += yr[i];
    hc_post(R, y, mix + (size_t)t * MIX, t, d);
}

// ---- KDA

// element offset of segment s's recurrent state in buffer (current + ahead) % (its buffers) of its slot (as rt/ops.cu's)
__device__ __forceinline__ size_t sbase(const Meta* m, int s, size_t stride, int ahead) {
    const int slot = m->sslot[s];
    return (sbuf_first(slot, m->n2, m->nc, m->nb) + (m->sbuf[s] + ahead) % sbuf_count(slot, m->n2, m->nc, m->nb)) * stride;
}

// the buffer ahead of the current one that takes the state after token t of segment s (0: not a checkpoint)
__device__ __forceinline__ int ckpt_ahead(const Meta* m, int s, int t) {
    const int k = t - m->s0[s] - m->ckpt[s];
    return m->ckpt[s] >= 0 && k >= 0 && t < m->s0[s] + m->sn[s] - 1 ? k + 1 : 0;
}

template <int ST> __device__ __forceinline__ float sload(const void* S, size_t i) {
    return ST == 0   ? ((const float*)S)[i]
           : ST == 1 ? __half2float(((const __half*)S)[i])
                     : __uint_as_float((uint32_t)((const uint16_t*)S)[i] << 16);
}

template <int ST> __device__ __forceinline__ void sstore(void* S, size_t i, float v) {
    if (ST == 0)
        ((float*)S)[i] = v;
    else if (ST == 1)
        ((__half*)S)[i] = __float2half(v);
    else
        ((__nv_bfloat16*)S)[i] = __float2bfloat16(v);
}

// a block per (head, 32 of its 128 state columns); 8 groups of 32 threads split the 128 k rows (16 each) and hold their
// 16 x 32 part of the state in registers for the whole segment (as op_gdn's)
constexpr int GJ = 32, GG = 8, GI = KD / GG;

template <int ST>
__global__ void __launch_bounds__(GJ* GG) k_kda(const float* q, const float* k, const float* v, const float* f, const float* b, const float* A,
                                                const float* dtb, float lb, void* S, size_t sstride, float* y, const Meta* m) {
    const int h = blockIdx.x / (KD / GJ), sg = blockIdx.y;
    if (sg >= m->nseg)
        return;

    const int jj = threadIdx.x % GJ, g = threadIdx.x / GJ, j = blockIdx.x % (KD / GJ) * GJ + jj, i0 = g * GI;
    __shared__ float qs[KD], ks[KD], as[KD], red[GG][GJ];
    const size_t sh = sbase(m, sg, sstride, 0) + (size_t)h * KD * KD;
    float s[GI];
#pragma unroll
    for (int ii = 0; ii < GI; ii++)
        s[ii] = sload<ST>(S, sh + (size_t)(i0 + ii) * KD + j);
    const float scale = rsqrtf((float)KD), na = -A[h];
    const int ts = m->s0[sg], te = ts + m->sn[sg];
    for (int t = ts; t < te; t++) {
        const size_t r = (size_t)t * KQ + h * KD;
        __syncthreads();
        if (threadIdx.x < KD) {
            qs[threadIdx.x] = q[r + threadIdx.x];
            ks[threadIdx.x] = k[r + threadIdx.x];
        } else {
            const int c = threadIdx.x - KD;
            as[c] = __expf(lb * sigm((f[r + c] + dtb[h * KD + c]) * na));
        }
        const float vj = v[r + j], beta = sigm(b[(size_t)t * KH + h]);
        __syncthreads();

        // the decayed state's recall of k, summed over the groups
        float mem = 0;
#pragma unroll
        for (int ii = 0; ii < GI; ii++) {
            s[ii] *= as[i0 + ii];
            mem += s[ii] * ks[i0 + ii];
        }
        red[g][jj] = mem;
        __syncthreads();
        mem = 0;
#pragma unroll
        for (int kk = 0; kk < GG; kk++)
            mem += red[kk][jj];

        // the update, and the output for q, summed over the groups
        const float e = (vj - mem) * beta;
        float o = 0;
#pragma unroll
        for (int ii = 0; ii < GI; ii++) {
            s[ii] += ks[i0 + ii] * e;
            o += s[ii] * qs[i0 + ii];
        }

        __syncthreads();
        red[g][jj] = o;
        __syncthreads();
        if (!g) {
            float acc = 0;
#pragma unroll
            for (int kk = 0; kk < GG; kk++)
                acc += red[kk][jj];
            y[r + j] = acc * scale;
        }

        if (const int c = ckpt_ahead(m, sg, t)) {
            const size_t sk = sbase(m, sg, sstride, c) + (size_t)h * KD * KD;
#pragma unroll
            for (int ii = 0; ii < GI; ii++)
                sstore<ST>(S, sk + (size_t)(i0 + ii) * KD + j, s[ii]);
        }
    }

#pragma unroll
    for (int ii = 0; ii < GI; ii++)
        sstore<ST>(S, sh + (size_t)(i0 + ii) * KD + j, s[ii]);
}

// ---- latent attention

// per (head, 32 rows): each thread holds K / 8 of a row's weights; per token x in shared memory, 8 lanes a row
template <int K> __global__ void __launch_bounds__(256) k_headmm(const __nv_bfloat16* W, const float* x, size_t ldx, float* y, int H, int N, int T) {
    __shared__ float xs[K];
    const int h = blockIdx.x, r = threadIdx.x >> 3, ks = threadIdx.x & 7, n = blockIdx.y * 32 + r;
    float w[K / 8];
    const __nv_bfloat16* wr = W + ((size_t)h * N + n) * K;
#pragma unroll
    for (int i = 0; i < K / 8; i++)
        w[i] = __bfloat162float(wr[i * 8 + ks]);
    for (int t = 0; t < T; t++) {
        __syncthreads();
        for (int i = threadIdx.x; i < K; i += 256)
            xs[i] = x[(size_t)t * ldx + (size_t)h * K + i];
        __syncthreads();
        float a = 0;
#pragma unroll
        for (int i = 0; i < K / 8; i++)
            a += w[i] * xs[i * 8 + ks];
        a += __shfl_xor_sync(0xffffffffu, a, 1);
        a += __shfl_xor_sync(0xffffffffu, a, 2);
        a += __shfl_xor_sync(0xffffffffu, a, 4);
        if (!ks)
            y[((size_t)t * H + h) * N + n] = a;
    }
}

// position p's page (element offset) in segment s's table
__device__ __forceinline__ size_t page_of(const Meta* m, int s, int p) {
    return (size_t)m->page[m->poff[s] + p / KP] * PE;
}

__global__ void k_kv_put(const float* lat, const float* ik, const float* ig, void* pages, int kvt, const Meta* m) {
    const int t = blockIdx.x, p = m->pos[t], row = p % KP;
    const size_t base = page_of(m, m->tseg[t], p);
    for (int d = threadIdx.x; d < AD; d += blockDim.x)
        stk(pages, base + (size_t)row * AD + d, kvt, lat[(size_t)t * AD + d]);
    for (int d = threadIdx.x; d < ID; d += blockDim.x) {
        stk(pages, base + OK_ + (size_t)row * ID + d, kvt, ik[(size_t)t * ID + d]);
        stk(pages, base + OG_ + (size_t)row * ID + d, kvt, ig[(size_t)t * ID + d]);
    }
}

__global__ void k_pool(void* pages, int kvt, const float* ape, const Meta* m) {
    const int t = blockIdx.x, p = m->pos[t], d = threadIdx.x;
    if (p % POOL != POOL - 1)
        return;

    const size_t base = page_of(m, m->tseg[t], p);
    const int r0 = p % KP - (POOL - 1);
    float lg[POOL], mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < POOL; i++)
        mx = fmaxf(mx, lg[i] = ldk(pages, base + OG_ + (size_t)(r0 + i) * ID + d, kvt) + ape[i * ID + d]);
    float s = 0, a = 0;
#pragma unroll
    for (int i = 0; i < POOL; i++) {
        const float e = expf(lg[i] - mx);
        s += e;
        a += e * ldk(pages, base + OK_ + (size_t)(r0 + i) * ID + d, kvt);
    }

    stk(pages, base + OP_ + (size_t)(r0 / POOL) * ID + d, kvt, a / s);
}

constexpr int IT = 32;   // pools a scoring block

__global__ void __launch_bounds__(256) k_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0,
                                                   const Meta* m) {
    __shared__ float qs[IH][ID];
    __shared__ float ks[IT][ID + 1];
    __shared__ float red[8][IT];
    const int qi = blockIdx.y, t = t0 + qi, j0 = blockIdx.x * IT;
    const int vis = (m->pos[t] + 1) / POOL, s = m->tseg[t];
    if (vis <= ITOP || j0 >= vis)
        return;

    for (int i = threadIdx.x; i < IH * ID; i += 256)
        qs[i / ID][i % ID] = q[(size_t)t * IH * ID + i];
    for (int i = threadIdx.x; i < IT * ID; i += 256) {
        const int k = i / ID, d = i % ID, j = j0 + k;
        ks[k][d] = j < vis ? ldk(pages, page_of(m, s, j * POOL) + OP_ + (size_t)(j % (KP / POOL)) * ID + d, kvt) : 0.f;
    }

    __syncthreads();
    const int k = threadIdx.x % IT, hg = threadIdx.x / IT;   // pool, a group of 4 heads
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

__global__ void __launch_bounds__(1024) k_idx_top(const float* sc, int cap, int* sel, int t0, const Meta* m) {
    const int qi = blockIdx.x, t = t0 + qi, vis = (m->pos[t] + 1) / POOL;
    if (vis <= ITOP)
        return;

    int* o = sel + (size_t)t * ITOP;
    const float* x = sc + (size_t)qi * cap;
    auto key = [x](int i) { return okey(x[i]); };
    uint32_t thr;
    int ntie;
    kth_key(key, vis, ITOP, &thr, &ntie);
    collect(key, vis, thr, ntie, [o](int i, int r) { o[r] = i; });
}

// Attention as flash attention on the tensor cores: a block per (token, 32 heads, split of the keys), 32 keys a tile; a
// warp owns 64 of the 512 dims in q.K and in P V (K = V, f16 in shared memory), four heads in the softmax between (a key
// a lane). Its keys: the positions 0 .. p (up to ITOP visible pools), else the selected pools' and the tail's
constexpr int AB = 32, AT = 32, AW = 64;   // heads a block, keys a tile, dims a warp
struct AttnMem {
    __half k[AT][AD];
    float s[AD / AW][AB][AT];   // the warps' parts of the scores
    __half p[AB][AT];
    float f[AB];                // what the tile's new maximum leaves of the sums so far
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

__global__ void __launch_bounds__(256) k_attn(const float* q, const void* pages, const int* sel, int kvt, float* out, float* part, const Meta* m) {
    extern __shared__ char smem[];
    AttnMem& M = *(AttnMem*)smem;
    constexpr int G = AB / 16;   // the block's groups of 16 heads: the tensor cores' rows
    const int t = blockIdx.y, h0 = blockIdx.x * AB, ns = gridDim.z, i = threadIdx.x, w = i >> 5, lane = i & 31;
    const int r = lane >> 2, c = 2 * (lane & 3), d0 = w * AW;   // a fragment's row (and row + 8), its pair of columns
    const int p = m->pos[t], s = m->tseg[t], vis = (p + 1) / POOL;
    const bool dense = vis <= ITOP;
    const int nk = dense ? p + 1 : ITOP * POOL + (p + 1) % POOL;
    const int k0 = (int)((int64_t)nk * blockIdx.z / ns), k1 = (int)((int64_t)nk * (blockIdx.z + 1) / ns);
    const int* st = sel + (size_t)t * ITOP;

    uint32_t qa[G][AW / 16][4];
    const float* qh = q + ((size_t)t * AH + h0) * AD + d0 + c;
    auto q2 = [qh](int h, int d) {
        const __half2 v = __floats2half2_rn(qh[h * AD + d] * (1.f / 16), qh[h * AD + d + 1] * (1.f / 16));   // 1 / sqrt(256): the head size before absorption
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

    float acc[G][AW / 8][4] = {}, mx[AB / 8], l[AB / 8] = {};
#pragma unroll
    for (int j = 0; j < AB / 8; j++)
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

            const int x = kb + kk, pk = dense ? x : x < ITOP * POOL ? st[x / POOL] * POOL + x % POOL : vis * POOL + x - ITOP * POOL;
            const size_t off = page_of(m, s, pk) + (size_t)(pk % KP) * AD + d;
            if (kvt == KV_F16)
                *o = *(const uint4*)((const __half*)pages + off);
            else
#pragma unroll
                for (int e = 0; e < 8; e++)
                    M.k[kk][d + e] = __float2half(ldk(pages, off + e, kvt));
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
        for (int j = 0; j < AB / 8; j++) {   // the softmax under a running maximum
            const int h = w * (AB / 8) + j;
            float v = 0;
#pragma unroll
            for (int x = 0; x < AD / AW; x++)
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

    // rows of 512 sums over their weights' sum, or (split keys) the partial sums, their maximum and weight for k_attn_join
    __syncthreads();
    if (ns == 1) {
        if (lane < AB / 8)
            M.f[w * (AB / 8) + lane] = 1 / l[lane];
        __syncthreads();
    } else if (lane < AB / 8) {
        float* pp = part + (((size_t)t * AH + h0 + w * (AB / 8) + lane) * ns + blockIdx.z) * (AD + 2);
        pp[AD] = mx[lane];
        pp[AD + 1] = l[lane];
    }

#pragma unroll
    for (int g = 0; g < G; g++)
#pragma unroll
        for (int x = 0; x < 2; x++) {
            const int h = g * 16 + r + 8 * x;
            const float f = ns == 1 ? M.f[h] : 1.f;
            float* o = ns == 1 ? out + ((size_t)t * AH + h0 + h) * AD : part + (((size_t)t * AH + h0 + h) * ns + blockIdx.z) * (AD + 2);
#pragma unroll
            for (int n = 0; n < AW / 8; n++) {
                o[d0 + n * 8 + c] = acc[g][n][2 * x] * f;
                o[d0 + n * 8 + c + 1] = acc[g][n][2 * x + 1] * f;
            }
        }
}

__global__ void k_attn_join(const float* part, float* out, int ns) {
    const int th = blockIdx.x;   // token * AH + head
    const float* pp = part + (size_t)th * ns * (AD + 2);
    float M = -1e30f;
    for (int z = 0; z < ns; z++)
        M = fmaxf(M, pp[z * (AD + 2) + AD]);
    float L = 0;
    for (int z = 0; z < ns; z++)
        L += pp[z * (AD + 2) + AD + 1] * expf(pp[z * (AD + 2) + AD] - M);
    for (int d = threadIdx.x; d < AD; d += blockDim.x) {
        float a = 0;
        for (int z = 0; z < ns; z++)
            a += pp[z * (AD + 2) + d] * expf(pp[z * (AD + 2) + AD] - M);
        out[(size_t)th * AD + d] = a / L;
    }
}

// ---- MoE

__global__ void k_topk(const float* lg, const float* b, float scale, int T, int* ids, float* wts) {
    const int t = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= T)
        return;

    float s[NE / 32], v[NE / 32];
    for (int j = 0; j < NE / 32; j++) {
        const int e = j * 32 + lane;
        s[j] = sigm(lg[(size_t)t * NE + e]);
        v[j] = rankable(s[j] + b[e]);
    }

    float top[MK];
    int ix[MK];
    for (int k = 0; k < MK; k++) {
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
        for (int k = 0; k < MK; k++)
            sum += top[k];
        sum = fmaxf(sum, 6.103515625e-5f);
        for (int k = 0; k < MK; k++) {
            ids[t * MK + k] = ix[k];
            wts[t * MK + k] = top[k] / sum * scale;
        }
    }
}

// as rt/ops.cu's moe_plan: one block of NE threads, groups of resident experts (ascending id), their rows, pos per assignment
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
    // each group's rows in token order: k_gemv_g's passes of 8 make a row's bits depend on its place in the group, so
    // it is the same place in every run
    if (cnt[e])
        for (int i = 0, p = base[e]; i < n; i++)
            if (ids[i] == e) {
                rows[p] = i / MK;
                pos[i] = p++;
            }
    for (int i = e; i < n; i += NE)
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

__global__ void k_swiglu_scaled(const float* gu, float* h, size_t n, float c, const float* xs, const int* ids, const int* pos) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= n || pos[i / FF] < 0)
        return;

    const size_t r = pos[i / FF], j = i % FF;
    const float* s = xs + ids[i / FF];
    h[r * FF + j] = s[2 * NE] * swiglu(s[0] * gu[r * 2 * FF + j], s[NE] * gu[r * 2 * FF + FF + j], c);
}

__global__ void k_swiglu(float* g, const float* u, size_t n, float c) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        g[i] = swiglu(g[i], u[i], c);
}

__global__ void k_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i >= (size_t)T * D)
        return;

    const int t = (int)(i / D), d = (int)(i % D);
    float s = 0;
    for (int k = 0; k < MK; k++) {
        const int p = pos[t * MK + k];
        if (p >= 0)
            s += wts[t * MK + k] * yd[(size_t)p * D + d];
    }

    yg[i] = s;
}

// ---- layer norm

__global__ void k_layernorm(const float* x, const float* w, const float* b, float* y, int n, float eps) {
    const float* r = x + (size_t)blockIdx.x * n;
    float s = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        s += r[i];
    const float mean = block_sum(s) / n;
    float v = 0;
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        v += (r[i] - mean) * (r[i] - mean);
    const float rs = rsqrtf(block_sum(v) / n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x)
        y[(size_t)blockIdx.x * n + i] = (r[i] - mean) * rs * w[i] + b[i];
}

}   // namespace

void glm_layernorm(const float* x, const float* w, const float* b, float* y, int rows, int n, float eps, cudaStream_t st) {
    cu_launch(k_layernorm, rows, 128, 0, st, x, w, b, y, n, eps);
}

void glm_hc_in(const float* raw, const float* R, const float* scale, const float* base, const float* w, float eps, float heps, int iters,
               float* mix, float* out, int T, cudaStream_t st) {
    cu_launch(k_hc_in, T, 1024, 0, st, raw, R, scale, base, w, eps, heps, iters, mix, out);
}

void glm_hc_mean(const float* R, const float* w, float* out, float eps, int T, cudaStream_t st) {
    cu_launch(k_hc_mean, T, 256, 0, st, R, w, out, eps);
}

void glm_hc_post(float* R, const float* y, const float* mix, int T, cudaStream_t st) {
    cu_launch(k_hc_post, dim3(D / 256, T), 256, 0, st, R, y, mix);
}

void glm_combine(float* R, const float* mix, const float* yg, const float* yr, const int* nmiss, const float* ys, int T, cudaStream_t st) {
    cu_launch(k_combine, dim3(D / 256, T), 256, 0, st, R, mix, yg, yr, nmiss, ys);
}

void glm_kda(const float* q, const float* k, const float* v, const float* f, const float* b, const float* A, const float* dtb, float lb,
             void* S, int sfmt, size_t sstride, float* y, int T, const Meta* m, cudaStream_t st) {
    const dim3 g(KH * (KD / GJ), segs(T));
    if (sfmt == 1)
        cu_launch(k_kda<1>, g, GJ * GG, 0, st, q, k, v, f, b, A, dtb, lb, S, sstride, y, m);
    else if (sfmt == 2)
        cu_launch(k_kda<2>, g, GJ * GG, 0, st, q, k, v, f, b, A, dtb, lb, S, sstride, y, m);
    else
        cu_launch(k_kda<0>, g, GJ * GG, 0, st, q, k, v, f, b, A, dtb, lb, S, sstride, y, m);
}

void glm_headmm(const void* W, const float* x, size_t ldx, float* y, int H, int N, int K, int T, cudaStream_t st) {
    const dim3 g(H, N / 32);
    if (K == 256)
        cu_launch(k_headmm<256>, g, 256, 0, st, (const __nv_bfloat16*)W, x, ldx, y, H, N, T);
    else
        cu_launch(k_headmm<512>, g, 256, 0, st, (const __nv_bfloat16*)W, x, ldx, y, H, N, T);
}

void glm_kv_put(const float* lat, const float* ik, const float* ig, void* pages, int kvt, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_kv_put, T, 128, 0, st, lat, ik, ig, pages, kvt, m);
}

void glm_pool(void* pages, int kvt, const float* ape, int T, const Meta* m, cudaStream_t st) {
    cu_launch(k_pool, T, ID, 0, st, pages, kvt, ape, m);
}

void glm_idx_score(const float* q, const float* w, const void* pages, int kvt, float* sc, int cap, int t0, int nq, const Meta* m,
                   cudaStream_t st) {
    cu_launch(k_idx_score, dim3(blocks(cap, IT), nq), 256, 0, st, q, w, pages, kvt, sc, cap, t0, m);
}

void glm_idx_top(const float* sc, int cap, int* sel, int t0, int nq, const Meta* m, cudaStream_t st) {
    cu_launch(k_idx_top, nq, 1024, 0, st, sc, cap, sel, t0, m);
}

void glm_attn(const float* q, const void* pages, const int* sel, int kvt, float* out, float* part, int T, const Meta* m, cudaStream_t st) {
    const int ns = T <= 16 ? 16 : T <= 64 ? 4 : T <= 128 ? 2 : 1;   // key splits: decode-sized steps fill the GPU
    cudaFuncSetAttribute(k_attn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(AttnMem));
    cu_launch(k_attn, dim3(AH / AB, T, ns), 256, sizeof(AttnMem), st, q, pages, sel, kvt, out, part, m);
    if (ns > 1)
        cu_launch(k_attn_join, T * AH, 128, 0, st, part, out, ns);
}

void glm_route(const float* lg, const float* b, float scale, int T, int* ids, float* wts, const int* slot, int* ng, int* gslot, int* off,
               int* rows, int* pos, int* nmiss, cudaStream_t st) {
    cu_launch(k_topk, blocks((size_t)T * 32, 128), 128, 0, st, lg, b, scale, T, ids, wts);
    cu_launch(k_moe_plan, 1, NE, 0, st, ids, slot, T * MK, ng, gslot, off, rows, pos, nmiss);
}

void glm_swiglu_rows(const float* gu, float* h, int rows, float c, const float* xs, const int* ids, const int* pos, cudaStream_t st) {
    if (xs)
        cu_launch(k_swiglu_scaled, blocks((size_t)rows * FF, 256), 256, 0, st, gu, h, (size_t)rows * FF, c, xs, ids, pos);
    else
        cu_launch(k_swiglu_rows, blocks((size_t)rows * FF, 256), 256, 0, st, gu, h, (size_t)rows * FF, c);
}

void glm_swiglu(float* g, const float* u, size_t n, float c, cudaStream_t st) {
    cu_launch(k_swiglu, blocks(n, 256), 256, 0, st, g, u, n, c);
}

void glm_moe_gather(const float* yd, const int* pos, const float* wts, float* yg, int T, cudaStream_t st) {
    cu_launch(k_moe_gather, blocks((size_t)T * D, 256), 256, 0, st, yd, pos, wts, yg, T);
}
