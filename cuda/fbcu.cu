// fb-op CUDA kernels. The decoders follow the scalar dec_ref of src/formats: 32 elements per call as int8
// with scales per 16, so results match the CPU reference up to fp32 summation order.
#include "fbcu.h"
#include "launch.h"
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include "../src/formats/iq_grids.h"

#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
static const cudaStream_t cu_default_stream = cudaStreamPerThread;
#else
static const cudaStream_t cu_default_stream = nullptr;
#endif

// same order as fb::Type
enum {
    T_F32,
    T_F16,
    T_BF16,
    T_E4M3,
    T_Q1_0,
    T_Q2_0,
    T_Q4_0,
    T_Q4_1,
    T_Q5_0,
    T_Q5_1,
    T_Q8_0,
    T_Q8_1,
    T_MXFP4,
    T_NVFP4,
    T_Q2_K,
    T_Q3_K,
    T_Q4_K,
    T_Q5_K,
    T_Q6_K,
    T_Q8_K,
    T_TQ1_0,
    T_TQ2_0,
    T_IQ1_S,
    T_IQ1_M,
    T_IQ2_XXS,
    T_IQ2_XS,
    T_IQ2_S,
    T_IQ3_XXS,
    T_IQ3_S,
    T_IQ4_NL,
    T_IQ4_XS
};

// a CUDA call that must succeed
#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        cudaError_t e_ = (x);                                                                                                              \
        if (e_ != cudaSuccess) {                                                                                                           \
            printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                                                      \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

// the IQ codebooks, copied from iq_grids.h by cu_init
__device__ uint64_t g_iq2xxs[256], g_iq2xs[512], g_iq2s[1024], g_iq1s[2048];
__device__ uint32_t g_iq3xxs[256], g_iq3s[512];

// ---------------------------------------------------------------------------------------------
// formats: elements and bytes per block, scale group G (16 / 32), span SG of one float scale, has min, and
// IS: the scale is that float times an integer sub-scale per G (K-quants, IQ). Activations get one scale
// per max(SG, 32) (cu_quant), so the GEMM sums whole SG spans as integers.

template <int T> struct Fmt;
#define FMT(T_, QK_, BY_, G_, SG_, MIN_, IS_)                                                                                              \
    template <> struct Fmt<T_> {                                                                                                           \
        static constexpr int QK = QK_, BY = BY_, G = G_, SG = SG_;                                                                         \
        static constexpr bool MIN = MIN_, IS = IS_;                                                                                        \
    };
//  type        QK   BY   G   SG  MIN IS
FMT(T_Q1_0, 128, 18, 32, 128, 0, 0)
FMT(T_Q2_0, 64, 18, 32, 64, 0, 0)
FMT(T_Q4_0, 32, 18, 32, 32, 0, 0)
FMT(T_Q4_1, 32, 20, 32, 32, 1, 0)
FMT(T_Q5_0, 32, 22, 32, 32, 0, 0)
FMT(T_Q5_1, 32, 24, 32, 32, 1, 0)
FMT(T_Q8_0, 32, 34, 32, 32, 0, 0)
FMT(T_MXFP4, 32, 17, 32, 32, 0, 0)
FMT(T_NVFP4, 64, 36, 16, 16, 0, 0)
FMT(T_Q2_K, 256, 84, 16, 256, 1, 1)
FMT(T_Q3_K, 256, 110, 16, 256, 0, 1)
FMT(T_Q4_K, 256, 144, 32, 256, 1, 1)
FMT(T_Q5_K, 256, 176, 32, 256, 1, 1)
FMT(T_Q6_K, 256, 210, 16, 256, 0, 1)
FMT(T_TQ1_0, 256, 54, 32, 256, 0, 0)
FMT(T_TQ2_0, 256, 66, 32, 256, 0, 0)
FMT(T_IQ1_S, 256, 50, 32, 256, 0, 1)
FMT(T_IQ1_M, 256, 56, 16, 256, 0, 1)
FMT(T_IQ2_XXS, 256, 66, 32, 256, 0, 1)
FMT(T_IQ2_XS, 256, 74, 16, 256, 0, 1)
FMT(T_IQ2_S, 256, 82, 16, 256, 0, 1)
FMT(T_IQ3_XXS, 256, 98, 32, 256, 0, 1)
FMT(T_IQ3_S, 256, 110, 32, 256, 0, 1)
FMT(T_IQ4_NL, 32, 18, 32, 32, 0, 0)
FMT(T_IQ4_XS, 256, 136, 32, 256, 0, 1)

// 32 int8 packed 4 per word; element e = s[h] * is[h] * q[e] + m[h], h = e / 16 (is only if Fmt::IS)
struct Q32 {
    uint32_t w[8];
    float s[2], m[2];
    int is[2];
};

// Decoders read staged copies in shared memory. Blocks keep their global alignment mod 16 there (W 16-byte aligned):
// the largest power of 2 dividing BY, so fp16 loads are aligned and ldw loads N words from an address aligned
// to AL bytes (AL < 4: funnel shifts of aligned words).
__device__ __forceinline__ float h2f(const uint8_t* p) {
    return __half2float(__ushort_as_half(*(const unsigned short*)p));
}
template <int N, int AL = 1> __device__ __forceinline__ void ldw(const uint8_t* p, uint32_t* w) {
    if (AL >= 16 && N % 4 == 0) {
        for (int i = 0; i < N / 4; i++) {
            const uint4 v = ((const uint4*)p)[i];
            w[4 * i] = v.x;
            w[4 * i + 1] = v.y;
            w[4 * i + 2] = v.z;
            w[4 * i + 3] = v.w;
        }

        return;
    }

    if (AL >= 8 && N % 2 == 0) {
        for (int i = 0; i < N / 2; i++) {
            const uint2 v = ((const uint2*)p)[i];
            w[2 * i] = v.x;
            w[2 * i + 1] = v.y;
        }

        return;
    }

    const uint32_t* a = (const uint32_t*)(p - ((uintptr_t)p & 3));
    if (AL >= 4) {
        for (int i = 0; i < N; i++)
            w[i] = a[i];
        return;
    }

    const uint32_t sh = ((uintptr_t)p & 3) * 8;
    uint32_t lo = a[0];
    for (int i = 0; i < N; i++) {
        const uint32_t hi = a[i + 1];
        w[i] = __funnelshift_r(lo, hi, sh);
        lo = hi;
    }
}

// bytes x - c without borrows (needs x + 0x80 - c < 0x100)
__device__ __forceinline__ uint32_t bsub(uint32_t x, uint32_t c) {
    return (x + (0x80 - c) * 0x01010101u) ^ 0x80808080u;
}
// low 4 bits of n -> bytes 0 / 1
__device__ __forceinline__ uint32_t spread4(uint32_t n) {
    return (n & 15) * 0x00204081u & 0x01010101u;
}

// 4 signs (low bits of n) applied to the 4 bytes of x, x bytes > 0
__device__ __forceinline__ uint32_t sgn4(uint32_t x, uint32_t n) {
    const uint32_t s = spread4(n);
    return (x ^ s * 0xff) + s;
}

// o[i] byte j = m[j] byte i
__device__ __forceinline__ void transpose4(const uint32_t* m, uint32_t* o) {
    const uint32_t t0 = __byte_perm(m[0], m[1], 0x5140), t1 = __byte_perm(m[2], m[3], 0x5140);
    const uint32_t t2 = __byte_perm(m[0], m[1], 0x7362), t3 = __byte_perm(m[2], m[3], 0x7362);
    o[0] = __byte_perm(t0, t1, 0x5410);
    o[1] = __byte_perm(t0, t1, 0x7632);
    o[2] = __byte_perm(t2, t3, 0x5410);
    o[3] = __byte_perm(t2, t3, 0x7632);
}

// 16-entry int8 table t (4 words) applied to 4 nibble values held in the bytes of n
__device__ __forceinline__ uint32_t lut16(uint32_t n, const uint32_t* t) {
    const uint32_t s = (n & 7) | (n >> 4 & 0x70) | (n >> 8 & 0x700) | (n >> 12 & 0x7000);
    const uint32_t lo = __byte_perm(t[0], t[1], s), hi = __byte_perm(t[2], t[3], s), m = (n >> 3 & 0x01010101) * 0xff;
    return (lo & ~m) | (hi & m);
}
#define B4(a, b, c, d) ((uint32_t)(uint8_t)(a) | (uint32_t)(uint8_t)(b) << 8 | (uint32_t)(uint8_t)(c) << 16 | (uint32_t)(uint8_t)(d) << 24)
__constant__ uint32_t c_iq4nl[4] = { B4(-127, -104, -83, -65), B4(-49, -35, -22, -10), B4(1, 13, 25, 38), B4(53, 69, 89, 113) };
__constant__ uint32_t c_fp4[4] = { B4(0, 1, 2, 3), B4(4, 6, 8, 12), B4(0, -1, -2, -3), B4(-4, -6, -8, -12) };

// 16 bytes of nibbles (Q4_0 layout: word i -> elements 4i.. low, 16 + 4i.. high) through a table
__device__ __forceinline__ void nib4(Q32& r, const uint32_t* x, const uint32_t* lut) {
    const uint32_t t[4] = { lut[0], lut[1], lut[2], lut[3] };
    for (int i = 0; i < 4; i++) {
        r.w[i] = lut16(x[i] & 0x0f0f0f0f, t);
        r.w[4 + i] = lut16(x[i] >> 4 & 0x0f0f0f0f, t);
    }
}

// 5-bit: nibbles from x, bit 4 from qh (elements 0..31)
__device__ __forceinline__ void nib5(Q32& r, uint32_t qh, const uint32_t* x) {
    for (int i = 0; i < 4; i++) {
        r.w[i] = (x[i] & 0x0f0f0f0f) | spread4(qh >> 4 * i) << 4;
        r.w[4 + i] = (x[i] >> 4 & 0x0f0f0f0f) | spread4(qh >> (16 + 4 * i)) << 4;
    }
}

__device__ __forceinline__ void scale(Q32& r, float s) {
    r.s[0] = r.s[1] = s;
}
__device__ __forceinline__ uint32_t sign7(uint32_t i) {
    return i | (__popc(i) & 1) << 7;
}   // 7 sign bits + parity

__device__ __forceinline__ void scale_min_k4(const uint8_t* q, int j, int& sc, int& mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 15) | (q[j - 4] >> 6) << 4;
        mn = (q[j + 4] >> 4) | (q[j] >> 6) << 4;
    }
}

__device__ __forceinline__ float ue4m3_half(uint32_t x) {
    if (x == 0x7f)
        return 0.0f;

    const uint32_t e = x >> 3 & 15, m = x & 7;
    return e ? __uint_as_float((e + 119) << 23 | m << 20) : (float)m * 0.0009765625f;
}

// trits per byte: ((x * 3^p) & 255) * 3 >> 8, on 4 bytes
__device__ __forceinline__ uint32_t trit4(uint32_t x, uint32_t p) {
    const uint32_t e = ((x & 0x00ff00ff) * p & 0x00ff00ff) * 3, o = ((x >> 8 & 0x00ff00ff) * p & 0x00ff00ff) * 3;
    return (e >> 8 & 0x00030003) | (o & 0x03000300);
}

// iq1 grid bytes are -1..1: 8 g + ds per byte, biased to 0x80 so ds = +-1 (dsw = +-0x01010101) never carries
__device__ __forceinline__ uint32_t iq1w(uint32_t g, uint32_t dsw) {
    return (((g << 3 & 0xf8f8f8f8) ^ 0x80808080) + dsw) ^ 0x80808080;
}

// b: block, c: 32-element chunk within the block
template <int T> __device__ __forceinline__ void dec(const uint8_t* b, int c, Q32& r);

template <> __device__ __forceinline__ void dec<T_Q1_0>(const uint8_t* b, int c, Q32& r) {
    uint32_t x;
    ldw<1>(b + 2 + 4 * c, &x);
    for (int i = 0; i < 8; i++)   // bit -> +1 / -1
        r.w[i] = ~(spread4(x >> 4 * i) * 0xfe);
    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_Q2_0>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[2];
    ldw<2>(b + 2 + 8 * c, x);
    for (int h = 0; h < 2; h++) {   // byte i of x[h]: elements 16h + 4i + j at bits 2j
        uint32_t m[4];
        for (int j = 0; j < 4; j++)
            m[j] = bsub(x[h] >> 2 * j & 0x03030303, 1);
        transpose4(m, r.w + 4 * h);
    }

    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_Q4_0>(const uint8_t* b, int, Q32& r) {
    uint32_t x[4];
    ldw<4>(b + 2, x);
    for (int i = 0; i < 4; i++) {
        r.w[i] = bsub(x[i] & 0x0f0f0f0f, 8);
        r.w[4 + i] = bsub(x[i] >> 4 & 0x0f0f0f0f, 8);
    }

    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_Q4_1>(const uint8_t* b, int, Q32& r) {
    uint32_t x[4];
    ldw<4, 4>(b + 4, x);
    for (int i = 0; i < 4; i++) {
        r.w[i] = x[i] & 0x0f0f0f0f;
        r.w[4 + i] = x[i] >> 4 & 0x0f0f0f0f;
    }

    scale(r, h2f(b));
    r.m[0] = r.m[1] = h2f(b + 2);
}

template <> __device__ __forceinline__ void dec<T_Q5_0>(const uint8_t* b, int, Q32& r) {
    uint32_t x[5];
    ldw<5>(b + 2, x);   // qh, qs
    nib5(r, x[0], x + 1);
    for (int i = 0; i < 8; i++)
        r.w[i] = bsub(r.w[i], 16);
    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_Q5_1>(const uint8_t* b, int, Q32& r) {
    uint32_t x[5];
    ldw<5, 4>(b + 4, x);
    nib5(r, x[0], x + 1);
    scale(r, h2f(b));
    r.m[0] = r.m[1] = h2f(b + 2);
}

template <> __device__ __forceinline__ void dec<T_Q8_0>(const uint8_t* b, int, Q32& r) {
    ldw<8>(b + 2, r.w);
    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_MXFP4>(const uint8_t* b, int, Q32& r) {
    uint32_t x[4];
    ldw<4>(b + 1, x);
    nib4(r, x, c_fp4);
    const uint32_t e = b[0];
    scale(r, __uint_as_float(e < 2 ? 0x00200000u << e : (e - 1) << 23));
}

template <> __device__ __forceinline__ void dec<T_NVFP4>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[4];
    ldw<4, 4>(b + 4 + 16 * c, x);
    const uint32_t t[4] = { c_fp4[0], c_fp4[1], c_fp4[2], c_fp4[3] };
    for (int h = 0; h < 2; h++) {   // per 16: byte j low nibble -> element j, high -> 8 + j
        r.w[4 * h] = lut16(x[2 * h] & 0x0f0f0f0f, t);
        r.w[4 * h + 1] = lut16(x[2 * h + 1] & 0x0f0f0f0f, t);
        r.w[4 * h + 2] = lut16(x[2 * h] >> 4 & 0x0f0f0f0f, t);
        r.w[4 * h + 3] = lut16(x[2 * h + 1] >> 4 & 0x0f0f0f0f, t);
        r.s[h] = ue4m3_half(b[2 * c + h]);
    }
}

template <> __device__ __forceinline__ void dec<T_Q2_K>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8];
    ldw<8, 4>(b + 16 + 32 * (c / 4), x);
    for (int i = 0; i < 8; i++)
        r.w[i] = x[i] >> 2 * (c % 4) & 0x03030303;
    const float dm = h2f(b + 82);
    for (int t = 0; t < 2; t++) {
        const int sc = b[2 * c + t];
        r.is[t] = sc & 15;
        r.m[t] = -dm * (float)(sc >> 4);
    }

    scale(r, h2f(b + 80));
}

template <> __device__ __forceinline__ void dec<T_Q3_K>(const uint8_t* b, int c, Q32& r) {
    const int h = c / 4, j = c % 4;
    uint32_t x[8], hm[8];
    ldw<8>(b + 32 + 32 * h, x);
    ldw<8>(b, hm);
    for (int i = 0; i < 8; i++)
        r.w[i] = bsub((x[i] >> 2 * j & 0x03030303) | (hm[i] >> (4 * h + j) & 0x01010101) << 2, 4);
    const uint8_t* sc = b + 96;
    for (int t = 0; t < 2; t++) {
        const int i = 2 * c + t, lo = i < 8 ? sc[i] & 15 : sc[i - 8] >> 4, hi = sc[8 + i % 4] >> 2 * (i / 4) & 3;
        r.is[t] = (lo | hi << 4) - 32;
    }

    scale(r, h2f(b + 108));
}

template <> __device__ __forceinline__ void dec<T_Q4_K>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8];
    ldw<8, 16>(b + 16 + 32 * (c / 2), x);
    for (int i = 0; i < 8; i++)
        r.w[i] = x[i] >> 4 * (c & 1) & 0x0f0f0f0f;
    int sc, mn;
    scale_min_k4(b + 4, c, sc, mn);
    scale(r, h2f(b));
    r.is[0] = r.is[1] = sc;
    r.m[0] = r.m[1] = -h2f(b + 2) * (float)mn;
}

template <> __device__ __forceinline__ void dec<T_Q5_K>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8], qh[8];
    ldw<8, 16>(b + 48 + 32 * (c / 2), x);
    ldw<8, 16>(b + 16, qh);
    for (int i = 0; i < 8; i++)
        r.w[i] = (x[i] >> 4 * (c & 1) & 0x0f0f0f0f) | (qh[i] >> c & 0x01010101) << 4;
    int sc, mn;
    scale_min_k4(b + 4, c, sc, mn);
    scale(r, h2f(b));
    r.is[0] = r.is[1] = sc;
    r.m[0] = r.m[1] = -h2f(b + 2) * (float)mn;
}

template <> __device__ __forceinline__ void dec<T_Q6_K>(const uint8_t* b, int c, Q32& r) {
    const int h = c / 4, t = c % 4;
    uint32_t pl[8], qh[8];
    ldw<8>(b + 64 * h + 32 * (t & 1), pl);
    ldw<8>(b + 128 + 32 * h, qh);
    for (int i = 0; i < 8; i++)
        r.w[i] = bsub((pl[i] >> 4 * (t >> 1) & 0x0f0f0f0f) | (qh[i] >> 2 * t & 0x03030303) << 4, 32);
    for (int u = 0; u < 2; u++)
        r.is[u] = (int8_t)b[192 + 2 * c + u];
    scale(r, h2f(b + 208));
}

// 5 trits per byte in b[0..31] (elements 0..159, 32 per power of 3) and b[32..47] (160..239, 16 per power),
// 4 per byte in b[48..51] (240..255, 4 per power)
template <> __device__ __forceinline__ void dec<T_TQ1_0>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8];
    ldw<8>(b + (c < 5 ? 0 : 32), x);
    for (int i = 0; i < 8; i++) {
        const int hw = 2 * (c - 5) + i / 4, p = c < 5 ? c : hw < 5 ? hw : i - 4;
        const uint32_t v = c < 5 ? x[i] : hw < 5 ? x[i & 3] : x[4];
        r.w[i] = bsub(trit4(v, (uint32_t)(0xf3511b090301ull >> 8 * p) & 255), 1);
    }

    scale(r, h2f(b + 52));
}

template <> __device__ __forceinline__ void dec<T_TQ2_0>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[8];
    ldw<8>(b + 32 * (c / 4), x);
    for (int i = 0; i < 8; i++)
        r.w[i] = bsub(x[i] >> 2 * (c % 4) & 0x03030303, 1);
    scale(r, h2f(b + 64));
}

template <> __device__ __forceinline__ void dec<T_IQ1_S>(const uint8_t* b, int c, Q32& r) {
    uint32_t qs;
    ldw<1>(b + 2 + 4 * c, &qs);
    const uint32_t qh = *(const uint16_t*)(b + 34 + 2 * c), dsw = qh & 0x8000 ? 0xfefefeffu : 0x01010101u;
    for (int l = 0; l < 4; l++) {
        const uint64_t g = g_iq1s[(qs >> 8 * l & 255) | (qh >> 3 * l & 7) << 8];
        r.w[2 * l] = iq1w((uint32_t)g, dsw);
        r.w[2 * l + 1] = iq1w((uint32_t)(g >> 32), dsw);
    }

    scale(r, h2f(b) * 0.125f);
    r.is[0] = r.is[1] = 2 * (qh >> 12 & 7) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ1_M>(const uint8_t* b, int c, Q32& r) {
    uint32_t qs, sc[2];
    ldw<1, 4>(b + 4 * c, &qs);
    ldw<2, 8>(b + 48, sc);
    const uint32_t qb = *(const uint16_t*)(b + 32 + 2 * c);
    for (int l = 0; l < 4; l++) {
        const uint32_t q = qb >> 4 * l;   // 3 bits grid index high, bit 3: delta sign
        const uint64_t g = g_iq1s[(qs >> 8 * l & 255) | (q & 7) << 8];
        const uint32_t dsw = q & 8 ? 0xfefefeffu : 0x01010101u;
        r.w[2 * l] = iq1w((uint32_t)g, dsw);
        r.w[2 * l + 1] = iq1w((uint32_t)(g >> 32), dsw);
    }

    const uint32_t dh = (sc[0] >> 12 & 0xf) | (sc[0] >> 24 & 0xf0) | (sc[1] >> 4 & 0xf00) | (sc[1] >> 16 & 0xf000);
    const uint32_t v = (c < 4 ? sc[0] : sc[1]) >> 16 * (c >> 1 & 1) >> 6 * (c & 1);
    scale(r, __half2float(__ushort_as_half((unsigned short)dh)) * 0.125f);
    r.is[0] = 2 * (v & 7) + 1;
    r.is[1] = 2 * (v >> 3 & 7) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ2_XXS>(const uint8_t* b, int c, Q32& r) {
    uint32_t a[2];
    ldw<2>(b + 2 + 8 * c, a);
    for (int l = 0; l < 4; l++) {
        const uint64_t g = g_iq2xxs[a[0] >> 8 * l & 255];
        const uint32_t sg = sign7(a[1] >> 7 * l & 127);
        r.w[2 * l] = sgn4((uint32_t)g, sg);
        r.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> 4);
    }

    scale(r, h2f(b) * 0.125f);
    r.is[0] = r.is[1] = 2 * (a[1] >> 28) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ2_XS>(const uint8_t* b, int c, Q32& r) {
    uint32_t a[2];
    ldw<2>(b + 2 + 8 * c, a);
    for (int l = 0; l < 4; l++) {
        const uint32_t v = a[l / 2] >> 16 * (l & 1), sg = sign7(v >> 9 & 127);
        const uint64_t g = g_iq2xs[v & 511];
        r.w[2 * l] = sgn4((uint32_t)g, sg);
        r.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> 4);
    }

    const uint32_t sc = b[66 + c];
    scale(r, h2f(b) * 0.125f);
    r.is[0] = 2 * (sc & 15) + 1;
    r.is[1] = 2 * (sc >> 4) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ2_S>(const uint8_t* b, int c, Q32& r) {
    uint32_t qs, sg;
    ldw<1>(b + 2 + 4 * c, &qs);
    ldw<1>(b + 34 + 4 * c, &sg);
    const uint32_t qh = b[66 + c];
    for (int l = 0; l < 4; l++) {
        const uint64_t g = g_iq2s[(qs >> 8 * l & 255) | (qh << (8 - 2 * l) & 0x300)];
        r.w[2 * l] = sgn4((uint32_t)g, sg >> 8 * l);
        r.w[2 * l + 1] = sgn4((uint32_t)(g >> 32), sg >> (8 * l + 4));
    }

    const uint32_t sc = b[74 + c];
    scale(r, h2f(b) * 0.125f);
    r.is[0] = 2 * (sc & 15) + 1;
    r.is[1] = 2 * (sc >> 4) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ3_XXS>(const uint8_t* b, int c, Q32& r) {
    uint32_t q[2], a;
    ldw<2>(b + 2 + 8 * c, q);
    ldw<1>(b + 66 + 4 * c, &a);
    for (int l = 0; l < 4; l++) {
        const uint32_t i = q[l / 2] >> 16 * (l & 1), sg = sign7(a >> 7 * l & 127);
        r.w[2 * l] = sgn4(g_iq3xxs[i & 255], sg);
        r.w[2 * l + 1] = sgn4(g_iq3xxs[i >> 8 & 255], sg >> 4);
    }

    scale(r, h2f(b) * 0.25f);
    r.is[0] = r.is[1] = 2 * (a >> 28) + 1;
}

template <> __device__ __forceinline__ void dec<T_IQ3_S>(const uint8_t* b, int c, Q32& r) {
    uint32_t q[2], sg;
    ldw<2>(b + 2 + 8 * c, q);
    ldw<1>(b + 74 + 4 * c, &sg);
    const uint32_t qh = b[66 + c];
    for (int l = 0; l < 4; l++) {
        const uint32_t i = q[l / 2] >> 16 * (l & 1);
        r.w[2 * l] = sgn4(g_iq3s[(i & 255) | (qh >> 2 * l & 1) << 8], sg >> 8 * l);
        r.w[2 * l + 1] = sgn4(g_iq3s[(i >> 8 & 255) | (qh >> (2 * l + 1) & 1) << 8], sg >> (8 * l + 4));
    }

    scale(r, h2f(b));
    r.is[0] = r.is[1] = 1 + 2 * (b[106 + c / 2] >> 4 * (c & 1) & 15);
}

template <> __device__ __forceinline__ void dec<T_IQ4_NL>(const uint8_t* b, int, Q32& r) {
    uint32_t x[4];
    ldw<4>(b + 2, x);
    nib4(r, x, c_iq4nl);
    scale(r, h2f(b));
}

template <> __device__ __forceinline__ void dec<T_IQ4_XS>(const uint8_t* b, int c, Q32& r) {
    uint32_t x[4];
    ldw<4, 8>(b + 8 + 16 * c, x);
    nib4(r, x, c_iq4nl);
    const int ls = (b[4 + c / 2] >> 4 * (c % 2) & 15) | (*(const uint16_t*)(b + 2) >> 2 * c & 3) << 4;
    scale(r, h2f(b));
    r.is[0] = r.is[1] = ls - 32;
}

template <int T> __device__ __forceinline__ Q32 dec_at(const uint8_t* row, int k) {
    Q32 r = {};
    dec<T>(row + (size_t)(k / Fmt<T>::QK) * Fmt<T>::BY, k % Fmt<T>::QK / 32, r);
    return r;
}

// ---------------------------------------------------------------------------------------------
// activations: int8 with scale amax / 127 per AQ elements (stored per 32), plus scale * sum per MG (formats with mins)

template <int AQ, int MG> __global__ void __launch_bounds__(256) k_quant(const float* __restrict__ A, CuAct a) {
    __shared__ float wmax[8];
    const int i = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31, w = threadIdx.x >> 5;
    const float x = A[i];
    float amax = fabsf(x);
    for (int o = 16; o; o >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffff, amax, o));
    if (AQ > 32) {
        if (lane == 0)
            wmax[w] = amax;
        __syncthreads();
        for (int j = 0; j < AQ / 32; j++)
            amax = fmaxf(amax, wmax[(w & ~(AQ / 32 - 1)) + j]);
    }

    const float s = amax / 127.0f;
    const int q = s > 0 ? __float2int_rn(x / s) : 0;
    a.q[i] = (int8_t)q;
    if (lane == 0)
        a.s[i / 32] = s;
    if (MG) {
        int sum = q;
        for (int o = MG / 2; o; o >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, o);
        if ((lane & (MG - 1)) == 0)
            a.m[i / (MG ? MG : 1)] = s * (float)sum;
    }
}

// ---------------------------------------------------------------------------------------------
// shared memory: ldmatrix, cp.async

__device__ __forceinline__ uint32_t sptr(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}

// four 8x8 b16 matrices; lanes 8j..8j+7 give the row addresses of matrix j
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(sptr(p)));
}

// cp.async (sm_80): 16 bytes, or 4 bytes; ok = false zero-fills
__device__ __forceinline__ void cp16(void* d, const void* s, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(sptr(d)), "l"(s), "r"(ok ? 16 : 0));
}

__device__ __forceinline__ void cp4(void* d, const void* s, bool ok) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(sptr(d)), "l"(s), "r"(ok ? 4 : 0));
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;");
}
template <int N = 0> __device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;" ::"n"(N) : "memory");
}

// ---------------------------------------------------------------------------------------------
// GEMV (few rows, weight streaming): one warp per output column. Per step the warp copies the next 32 chunks
// (1024 elements) of its row into shared memory with coalesced 16-byte loads, then lane l decodes chunk l.
// (Double buffering with cp.async measured slower: on power-capped GPUs energy per byte, not latency, binds.)

template <int T, int MR> __global__ void __launch_bounds__(128)
    k_gemv(const uint8_t* __restrict__ W, size_t ldw, CuAct a, float* __restrict__ C, int M, int N, int K) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;   // bytes per step, 16-byte copies with lead
    __shared__ uint4 sbuf[4][NV + 2];                                 // + decoder over-read
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5, n = blockIdx.x * 4 + wid, nc = K / 32;
    const uint8_t* src = W + (size_t)n * ldw;
    const int8_t* aq[MR];
    const float *as[MR], *am[MR];
    for (int r = 0; r < MR; r++) {
        const int rr = r < M ? r : 0;   // padding rows redo row 0, not stored
        aq[r] = a.q + (size_t)rr * K + 32 * lane;
        as[r] = a.s + (size_t)rr * nc + lane;
        am[r] = a.m + (size_t)rr * (K / F::G) + 32 / F::G * lane;
    }

    float acc[MR] = {};
    for (int c0 = 0; c0 < nc; c0 += 32, src += SEG) {
        const int nch = min(32, nc - c0), lead = (int)((uintptr_t)src & 15), nv = (F::BY * nch * 32 / F::QK + lead + 15) / 16;
        const uint4* s16 = (const uint4*)(src - lead);
        for (int j = 0; j < (NV + 31) / 32; j++)
            if (lane + 32 * j < nv)
                sbuf[wid][lane + 32 * j] = __ldg(s16 + lane + 32 * j);
        __syncwarp();
        if (lane < nch) {
            const Q32 q = dec_at<T>((const uint8_t*)sbuf[wid] + lead, 32 * lane);
            for (int r = 0; r < MR; r++) {
                const int4* ap = (const int4*)(aq[r] + 32 * c0);
                const int4 x0 = ap[0], x1 = ap[1];
                int d0 = __dp4a((int)q.w[0], x0.x, 0), d1 = __dp4a((int)q.w[4], x1.x, 0);
                d0 = __dp4a((int)q.w[1], x0.y, d0);
                d1 = __dp4a((int)q.w[5], x1.y, d1);
                d0 = __dp4a((int)q.w[2], x0.z, d0);
                d1 = __dp4a((int)q.w[6], x1.z, d1);
                d0 = __dp4a((int)q.w[3], x0.w, d0);
                d1 = __dp4a((int)q.w[7], x1.w, d1);
                float v;
                if (F::IS)
                    v = q.s[0] * (float)(F::G == 32 ? q.is[0] * (d0 + d1) : q.is[0] * d0 + q.is[1] * d1);
                else if (F::G == 32)
                    v = q.s[0] * (float)(d0 + d1);
                else
                    v = q.s[0] * (float)d0 + q.s[1] * (float)d1;
                v *= as[r][c0];
                if (F::MIN && F::G == 32)
                    v += q.m[0] * am[r][c0];
                if (F::MIN && F::G == 16)
                    v += q.m[0] * am[r][2 * c0] + q.m[1] * am[r][2 * c0 + 1];
                acc[r] += v;
            }
        }

        __syncwarp();
    }

    for (int r = 0; r < MR; r++) {
        float v = acc[r];
        for (int o = 16; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && r < M)
            C[(size_t)r * N + n] = v;
    }
}

// grouped GEMV (MoE experts): the k_gemv warp loop for W row n against m <= MR activation rows given by position
// (rows[p] or p itself), output rows p0 .. p0 + m
template <int T, int MR> __device__ __forceinline__ void gemv_rows(const uint8_t* src, uint4* sb, CuAct a, const int* rows, float* C, int N,
                                                                   int K, int n, int p0, int m) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    const int lane = threadIdx.x & 31, nc = K / 32;
    const int8_t* aq[MR];
    const float *as[MR], *am[MR];
    for (int r = 0; r < MR; r++) {
        const int p = p0 + (r < m ? r : 0), rr = rows ? rows[p] : p;
        aq[r] = a.q + (size_t)rr * K + 32 * lane;
        as[r] = a.s + (size_t)rr * nc + lane;
        am[r] = a.m + (size_t)rr * (K / F::G) + 32 / F::G * lane;
    }

    float acc[MR] = {};
    for (int c0 = 0; c0 < nc; c0 += 32, src += SEG) {
        const int nch = min(32, nc - c0), lead = (int)((uintptr_t)src & 15), nv = (F::BY * nch * 32 / F::QK + lead + 15) / 16;
        const uint4* s16 = (const uint4*)(src - lead);
        for (int j = 0; j < (NV + 31) / 32; j++)
            if (lane + 32 * j < nv)
                sb[lane + 32 * j] = __ldg(s16 + lane + 32 * j);
        __syncwarp();
        if (lane < nch) {
            const Q32 q = dec_at<T>((const uint8_t*)sb + lead, 32 * lane);
            for (int r = 0; r < MR; r++) {
                const int4* ap = (const int4*)(aq[r] + 32 * c0);
                const int4 x0 = ap[0], x1 = ap[1];
                int d0 = __dp4a((int)q.w[0], x0.x, 0), d1 = __dp4a((int)q.w[4], x1.x, 0);
                d0 = __dp4a((int)q.w[1], x0.y, d0);
                d1 = __dp4a((int)q.w[5], x1.y, d1);
                d0 = __dp4a((int)q.w[2], x0.z, d0);
                d1 = __dp4a((int)q.w[6], x1.z, d1);
                d0 = __dp4a((int)q.w[3], x0.w, d0);
                d1 = __dp4a((int)q.w[7], x1.w, d1);
                float v;
                if (F::IS)
                    v = q.s[0] * (float)(F::G == 32 ? q.is[0] * (d0 + d1) : q.is[0] * d0 + q.is[1] * d1);
                else if (F::G == 32)
                    v = q.s[0] * (float)(d0 + d1);
                else
                    v = q.s[0] * (float)d0 + q.s[1] * (float)d1;
                v *= as[r][c0];
                if (F::MIN && F::G == 32)
                    v += q.m[0] * am[r][c0];
                if (F::MIN && F::G == 16)
                    v += q.m[0] * am[r][2 * c0] + q.m[1] * am[r][2 * c0 + 1];
                acc[r] += v;
            }
        }

        __syncwarp();
    }

    for (int r = 0; r < MR; r++) {
        float v = acc[r];
        for (int o = 16; o; o >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, o);
        if (lane == 0 && r < m)
            C[(size_t)(p0 + r) * N + n] = v;
    }
}

// gemv_rows for RW consecutive W rows n .. n + RW - 1 at once: every row's segment loads are in flight before the
// decode, instead of one row's (decode-sized groups are latency-bound: at K = 640 a row is a single segment)
template <int T, int MR, int RW>
__device__ __forceinline__ void gemv_rows_w(const uint8_t* src, size_t ldw, uint4 (*sb)[(Fmt<T>::BY * 1024 / Fmt<T>::QK + 30) / 16 + 2], CuAct a,
                                            const int* rows, float* C, int N, int K, int n, int p0, int m) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    const int lane = threadIdx.x & 31, nc = K / 32;
    const int8_t* aq[MR];
    const float *as[MR], *am[MR];
    for (int r = 0; r < MR; r++) {
        const int p = p0 + (r < m ? r : 0), rr = rows ? rows[p] : p;
        aq[r] = a.q + (size_t)rr * K + 32 * lane;
        as[r] = a.s + (size_t)rr * nc + lane;
        am[r] = a.m + (size_t)rr * (K / F::G) + 32 / F::G * lane;
    }

    float acc[RW][MR] = {};
    for (int c0 = 0; c0 < nc; c0 += 32, src += SEG) {
        const int nch = min(32, nc - c0);
        int lead[RW];
#pragma unroll
        for (int i = 0; i < RW; i++) {
            const uint8_t* s = src + i * ldw;
            lead[i] = (int)((uintptr_t)s & 15);
            const int nv = (F::BY * nch * 32 / F::QK + lead[i] + 15) / 16;
            const uint4* s16 = (const uint4*)(s - lead[i]);
            for (int j = 0; j < (NV + 31) / 32; j++)
                if (lane + 32 * j < nv)
                    sb[i][lane + 32 * j] = __ldg(s16 + lane + 32 * j);
        }

        __syncwarp();
        if (lane < nch) {   // the rows decoded first, then each activation row loaded once for all of them
            Q32 qs[RW];
#pragma unroll
            for (int i = 0; i < RW; i++)
                qs[i] = dec_at<T>((const uint8_t*)sb[i] + lead[i], 32 * lane);
            for (int r = 0; r < MR; r++) {
                const int4* ap = (const int4*)(aq[r] + 32 * c0);
                const int4 x0 = ap[0], x1 = ap[1];
#pragma unroll
                for (int i = 0; i < RW; i++) {
                    const Q32& q = qs[i];
                    int d0 = __dp4a((int)q.w[0], x0.x, 0), d1 = __dp4a((int)q.w[4], x1.x, 0);
                    d0 = __dp4a((int)q.w[1], x0.y, d0);
                    d1 = __dp4a((int)q.w[5], x1.y, d1);
                    d0 = __dp4a((int)q.w[2], x0.z, d0);
                    d1 = __dp4a((int)q.w[6], x1.z, d1);
                    d0 = __dp4a((int)q.w[3], x0.w, d0);
                    d1 = __dp4a((int)q.w[7], x1.w, d1);
                    float v;
                    if (F::IS)
                        v = q.s[0] * (float)(F::G == 32 ? q.is[0] * (d0 + d1) : q.is[0] * d0 + q.is[1] * d1);
                    else if (F::G == 32)
                        v = q.s[0] * (float)(d0 + d1);
                    else
                        v = q.s[0] * (float)d0 + q.s[1] * (float)d1;
                    v *= as[r][c0];
                    if (F::MIN && F::G == 32)
                        v += q.m[0] * am[r][c0];
                    if (F::MIN && F::G == 16)
                        v += q.m[0] * am[r][2 * c0] + q.m[1] * am[r][2 * c0 + 1];
                    acc[i][r] += v;
                }
            }
        }

        __syncwarp();
    }

#pragma unroll
    for (int i = 0; i < RW; i++)
        for (int r = 0; r < MR; r++) {
            float v = acc[i][r];
            for (int o = 16; o; o >>= 1)
                v += __shfl_xor_sync(0xffffffff, v, o);
            if (lane == 0 && r < m)
                C[(size_t)(p0 + r) * N + n + i] = v;
        }
}

// RW W rows per warp: groups of up to 2 activation rows take them together (gemv_rows_w), larger ones row by row
template <int T, int RW> __global__ void __launch_bounds__(128)
    k_gemv_g(const uint8_t* __restrict__ W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
             CuAct a, float* __restrict__ C, int N, int K) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    __shared__ uint4 sbuf[4][RW][NV + 2];
    const int g = blockIdx.y;
    if (g >= *ng)
        return;

    const int wid = threadIdx.x >> 5, n0 = (blockIdx.x * 4 + wid) * RW;
    const uint8_t* src0 = W + (size_t)gslot[g] * wstride + (size_t)n0 * ldw;
    for (int p = off[g], e = off[g + 1]; p < e; p += 8) {
        const int m = min(8, e - p);
        if (m <= 1)
            gemv_rows_w<T, 1, RW>(src0, ldw, sbuf[wid], a, rows, C, N, K, n0, p, m);
        else if (m <= 2)
            gemv_rows_w<T, 2, RW>(src0, ldw, sbuf[wid], a, rows, C, N, K, n0, p, m);
        else
            for (int i = 0; i < RW; i++) {
                const uint8_t* src = src0 + i * ldw;
                if (m <= 4)
                    gemv_rows<T, 4>(src, sbuf[wid][0], a, rows, C, N, K, n0 + i, p, m);
                else
                    gemv_rows<T, 8>(src, sbuf[wid][0], a, rows, C, N, K, n0 + i, p, m);
            }
    }
}

// GEMV of 5-8 activation rows, two W rows per warp (gemv_rows_w): each activation chunk is loaded once for both, half
// the L1 traffic of k_gemv, which binds at these row counts (q6_K on the 3090 at 8 rows: ~430 GB/s)
template <int T, int MR> __global__ void __launch_bounds__(128)
    k_gemv_w(const uint8_t* __restrict__ W, size_t ldw, CuAct a, float* __restrict__ C, int M, int N, int K) {
    using F = Fmt<T>;
    constexpr int SEG = F::BY * 1024 / F::QK, NV = (SEG + 30) / 16;
    __shared__ uint4 sbuf[4][2][NV + 2];
    const int wid = threadIdx.x >> 5, n0 = (blockIdx.x * 4 + wid) * 2;
    gemv_rows_w<T, MR, 2>(W + (size_t)n0 * ldw, ldw, sbuf[wid], a, nullptr, C, N, K, n0, 0, M);
}

// ---------------------------------------------------------------------------------------------
// GEMM on int8 tensor cores (mma.sync, sm_80+). Block BMT x 128 (BMT 128, or 32 for few rows: a MoE group's), K step
// 128, 8 warps of BMT / 2 x 32. Raw weight blocks
// are staged in shared memory (cp.async, prefetched under the previous step's MMA, like the double-buffered A tile),
// then decoded there to int8 + scales. int32 sums run over each span of one float scale (up to 256, so across two
// K steps): mma accumulates directly, or with IS adds sub-scale * group sum. Each span then takes one fp32
// multiply-add per output.

constexpr int BM = 128, BN = 128, BK = 128, NT = 256, LDS = BK + 16;   // 144-byte rows: conflict-free ldmatrix

// exact int -> float for |x| < 2^22 on the int/fp32 pipes, ~13% faster than I2FP on GA10x / AD10x
__device__ __forceinline__ float i2f(int x) {
    return __int_as_float(x + 0x4B400000) - 12582912.0f;
}

__device__ __forceinline__ void mma_k32(const uint32_t* a, uint32_t b0, uint32_t b1, int* c) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_k16(uint32_t a0, uint32_t a1, uint32_t b0, int* c) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a0), "r"(a1), "r"(b0));
}

// raw weight stage: whole blocks covering at least BK elements. Rows are copied as the 16-byte pieces around them,
// keeping their alignment (decode starts at the row's offset lead; reads up to 15 bytes past the last row, so W
// needs 16 bytes of tail padding).
template <int T, int BMT = BM> struct Stage {
    using F = Fmt<T>;
    static constexpr int SK = F::QK > BK ? F::QK : BK, BYTES = F::BY * SK / F::QK;
    static constexpr bool V16 = BYTES % 16 == 0;
    static constexpr int NV = V16 ? BYTES / 16 : (BYTES + 30) / 16, LD = 16 * (NV | 1);   // odd: rows on distinct banks
    // FL: span of one fp32 step, FS: its slots per K step. Weight scales: s [BK / FS][BN], m (MIN), is (IS) [BK / G][BN]
    static constexpr int FL = F::SG, FS = FL < BK ? FL : BK;
    static constexpr int FA = BMT * BK / 32, FM = F::MIN ? BMT * BK / F::G : 0, FW = BN * (BK / FS + (F::MIN + F::IS) * BK / F::G);
    static constexpr size_t SMEM = (size_t)BN * LD + (size_t)(2 * BMT + BN) * LDS + 4 * (2 * (FA + FM) + FW);
};

// grouped (MoE experts, k_mma<T, true>): block z takes group z < *ng, its rows off[z] .. off[z + 1] (activation rows
// rows[p], or p if rows is null), weights at W + gslot[z] * wstride, output rows C[p]; no split K
struct Groups {
    const int *ng, *gslot, *off, *rows;
    size_t wstride;
};

template <int T, bool GR = false, int BMT = BM> __global__ void __launch_bounds__(NT)
    k_mma(const uint8_t* __restrict__ W, size_t ldw, CuAct a, float* __restrict__ C, int M, int N, int K, Groups gp = {}) {
    using F = Fmt<T>;
    using S = Stage<T, BMT>;
    constexpr int G = F::G, QK = F::QK, BY = F::BY, FL = S::FL, FS = S::FS;
    constexpr int WR = BMT / 2, MI = BMT / 32;   // a warp's rows, its 16-row slices
    extern __shared__ __align__(16) uint8_t smem[];
    uint8_t* sRaw = smem;
    int8_t *sA = (int8_t*)(smem + BN * S::LD), *sB = sA + 2 * BMT * LDS;
    float *sAf = (float*)(sB + BN * LDS), *sWs = sAf + 2 * (S::FA + S::FM), *sWm = sWs + BN * BK / FS;
    int* sWi = (int*)(sWm + (F::MIN ? BN * BK / G : 0));
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp >> 2, wn = warp & 3, g = lane >> 2, t = lane & 3;
    const int m0 = blockIdx.y * BMT, n0 = blockIdx.x * BN, nc = K / 32;
    int rb = 0;   // grouped: the group's first position
    if (GR) {
        const int z = blockIdx.z;
        if (z >= *gp.ng)
            return;
        rb = gp.off[z];
        M = gp.off[z + 1] - rb;
        if (m0 >= M)
            return;
        W += (size_t)gp.gslot[z] * gp.wstride;
    }
    auto arow = [&](int r) { return GR ? (gp.rows ? gp.rows[rb + r] : rb + r) : r; };

    // split-K: block z takes the whole units (raw stages and scale spans) [z nu / KS, (z + 1) nu / KS), its partial
    // sums to C + z M N
    constexpr int US = (S::SK > FL ? S::SK : FL) / BK;
    const int kz = GR ? 0 : blockIdx.z, kn = GR ? 1 : gridDim.z;
    const int nu = K / BK / US, it0 = kz * nu / kn * US, it1 = (kz + 1) * nu / kn * US;
    if (!GR && gridDim.z > 1)
        C += (size_t)blockIdx.z * M * N;
    const uint8_t* W0 = W + (size_t)n0 * ldw;
    const int wlead = (int)((uintptr_t)W0 & 15);
    auto lead = [&](int r, int ks) { return S::V16 ? 0 : (int)(((unsigned)r * (unsigned)ldw + (unsigned)(ks / QK * BY) + wlead) & 15); };
    auto load_w = [&](int ks) {
        for (int i = tid; i < BN * S::NV; i += NT) {
            const int r = i / S::NV, j = i % S::NV;
            const uint8_t* src = W0 + (size_t)r * ldw + ks / QK * BY;
            cp16(sRaw + r * S::LD + 16 * j, src - lead(r, ks) + 16 * j, true);
        }
    };

    // per thread: A pieces i = tid + NT u (row i / (BK / 16)), scales (row i / (BK / 32)), mins (row i / (BK / G))
    auto load_a = [&](int k0, int buf) {
        int8_t* dA = sA + buf * BMT * LDS;
        for (int u = 0; u < (BMT * BK / 16 + NT - 1) / NT; u++) {
            const int i = tid + NT * u, r = i / (BK / 16), cb = i % (BK / 16);
            const bool ok = m0 + r < M;
            if (i < BMT * BK / 16)
                cp16(dA + r * LDS + 16 * cb, a.q + (size_t)arow(ok ? m0 + r : 0) * K + k0 + 16 * cb, ok);
        }

        float* df = sAf + buf * (S::FA + S::FM);
        for (int u = 0; u < (BMT * BK / 32 + NT - 1) / NT; u++) {
            const int i = tid + NT * u, r = i / (BK / 32), j = i % (BK / 32);
            const bool ok = m0 + r < M;
            if (i < BMT * BK / 32)
                cp4(df + r * (BK / 32) + j, a.s + (size_t)arow(ok ? m0 + r : 0) * nc + k0 / 32 + j, ok);
        }

        if (F::MIN)
            for (int u = 0; u < (BMT * BK / G + NT - 1) / NT; u++) {
                const int i = tid + NT * u, r = i / (BK / G), j = i % (BK / G);
                const bool ok = m0 + r < M;
                if (i < BMT * BK / G)
                    cp4(df + S::FA + r * (BK / G) + j, a.m + (size_t)arow(ok ? m0 + r : 0) * (K / G) + k0 / G + j, ok);
            }
    };

    float acc[MI][4][4] = {};
    int ia[MI][4][4] = {};
    load_w(it0 * BK);
    load_a(it0 * BK, 0);
    cp_commit();
    for (int it = it0; it < it1; it++) {
        const int k0 = it * BK, ks = k0 / S::SK * S::SK, buf = (it - it0) & 1;
        cp_wait<0>();
        __syncthreads();                        // A[it] and the raw stage landed; the previous MMA is done with sB
        constexpr int ND = BN * BK / 32 / NT;   // chunks per thread, decoded together for ILP
        Q32 qd[ND];
        for (int u = 0; u < ND; u++) {
            const int i = tid + NT * u, col = i / (BK / 32), ch = i % (BK / 32);
            qd[u] = dec_at<T>(sRaw + col * S::LD + lead(col, ks), k0 - ks + 32 * ch);
        }

        for (int u = 0; u < ND; u++) {
            const int i = tid + NT * u, col = i / (BK / 32), ch = i % (BK / 32);
            const Q32& q = qd[u];
            int4* d = (int4*)(sB + col * LDS + 32 * ch);
            d[0] = make_int4(q.w[0], q.w[1], q.w[2], q.w[3]);
            d[1] = make_int4(q.w[4], q.w[5], q.w[6], q.w[7]);
            if (32 * ch % FS == 0)
                sWs[32 * ch / FS * BN + col] = q.s[0];
            if (FS == 16)
                sWs[(2 * ch + 1) * BN + col] = q.s[1];
            for (int h = 0; h < 32 / G; h++) {
                const int j = (32 * ch / G + h) * BN + col;
                if (F::MIN)
                    sWm[j] = q.m[h];
                if (F::IS)
                    sWi[j] = q.is[h];
            }
        }

        __syncthreads();      // sB ready, sRaw free after its stage's last decode
        if (it + 1 < it1) {   // prefetch under the MMA below
            if ((k0 + BK) % S::SK == 0)
                load_w(k0 + BK);
            load_a(k0 + BK, buf ^ 1);
            cp_commit();
        }

        const int8_t* cA = sA + buf * BMT * LDS;
        const float *cAs = sAf + buf * (S::FA + S::FM), *cAm = cAs + S::FA;
        const int cc = wn * 32 + 2 * t;   // + 8 nj: this thread's column pair
        auto flush = [&](int kf) {        // span done: int32 -> fp32 with the scales at kf in this step
            float sa[MI][2], sw[4][2];
            for (int mi = 0; mi < MI; mi++)
                for (int e = 0; e < 2; e++)   // constant over FL
                    sa[mi][e] = cAs[(wm * WR + mi * 16 + g + 8 * e) * (BK / 32) + kf / 32];
            for (int nj = 0; nj < 4; nj++) {
                const float2 v = *(const float2*)(sWs + kf / FS * BN + cc + 8 * nj);
                sw[nj][0] = v.x;
                sw[nj][1] = v.y;
            }

            for (int mi = 0; mi < MI; mi++)
                for (int nj = 0; nj < 4; nj++)
                    for (int e = 0; e < 4; e++) {
                        const int x = ia[mi][nj][e];
                        acc[mi][nj][e] += (FL <= 32 ? i2f(x) : __int2float_rn(x)) * (sa[mi][e >> 1] * sw[nj][e & 1]);
                        ia[mi][nj][e] = 0;
                    }
        };

        for (int ch = 0; ch < BK / 32; ch++) {
            uint32_t af[MI][4], bf[4][2];
            for (int mi = 0; mi < MI; mi++)
                ldsm4(af[mi], cA + (wm * WR + mi * 16 + (lane & 15)) * LDS + 32 * ch + (lane >> 4) * 16);
            for (int p = 0; p < 2; p++) {
                uint32_t x[4];
                ldsm4(x, sB + (wn * 32 + p * 16 + (lane >> 4) * 8 + (lane & 7)) * LDS + 32 * ch + (lane >> 3 & 1) * 16);
                bf[2 * p][0] = x[0];
                bf[2 * p][1] = x[1];
                bf[2 * p + 1][0] = x[2];
                bf[2 * p + 1][1] = x[3];
            }
#pragma unroll
            for (int h = 0; h < 32 / G; h++) {   // scale groups in this chunk
                const int gi = 32 * ch / G + h;
                int is[4][2];
                if (F::IS)
                    for (int nj = 0; nj < 4; nj++) {
                        const int2 v = *(const int2*)(sWi + gi * BN + cc + 8 * nj);
                        is[nj][0] = v.x;
                        is[nj][1] = v.y;
                    }
                for (int mi = 0; mi < MI; mi++)
                    for (int nj = 0; nj < 4; nj++) {
                        int z[4] = {}, *d = F::IS ? z : ia[mi][nj];
                        if (G == 32)
                            mma_k32(af[mi], bf[nj][0], bf[nj][1], d);
                        else
                            mma_k16(af[mi][2 * h], af[mi][2 * h + 1], bf[nj][h], d);
                        if (F::IS)
                            for (int e = 0; e < 4; e++)
                                ia[mi][nj][e] += is[nj][e & 1] * z[e];
                    }
                if (F::MIN) {   // m_w * (s_a * sum a) per group
                    float mw[4][2], am[MI][2];
                    for (int nj = 0; nj < 4; nj++) {
                        const float2 v = *(const float2*)(sWm + gi * BN + cc + 8 * nj);
                        mw[nj][0] = v.x;
                        mw[nj][1] = v.y;
                    }

                    for (int mi = 0; mi < MI; mi++)
                        for (int e = 0; e < 2; e++)
                            am[mi][e] = cAm[(wm * WR + mi * 16 + g + 8 * e) * (BK / G) + gi];
                    for (int mi = 0; mi < MI; mi++)
                        for (int nj = 0; nj < 4; nj++)
                            for (int e = 0; e < 4; e++)
                                acc[mi][nj][e] += mw[nj][e & 1] * am[mi][e >> 1];
                }

                const int ke = 32 * ch + G * (h + 1);   // spans longer than BK end with a later step
                if (FL <= BK ? ke % FL == 0 : ke == BK && (k0 + BK) % FL == 0)
                    flush(FL <= BK ? ke - FL : 0);
            }
        }
    }

    for (int mi = 0; mi < MI; mi++)
        for (int nj = 0; nj < 4; nj++) {
            const int r = m0 + wm * WR + mi * 16 + g, c = n0 + wn * 32 + nj * 8 + 2 * t;
            if (r < M)
                *(float2*)(C + (size_t)(rb + r) * N + c) = make_float2(acc[mi][nj][0], acc[mi][nj][1]);
            if (r + 8 < M)
                *(float2*)(C + (size_t)(rb + r + 8) * N + c) = make_float2(acc[mi][nj][2], acc[mi][nj][3]);
        }
}

// ---------------------------------------------------------------------------------------------

// split-K partials, per device (fbcu kernels run on one compute stream per device), and its SM count
constexpr size_t kWs = 32u << 20;
static float* g_ws[16];
static int g_sms[16];

#define CU_TYPES(X)                                                                                                                        \
    X(T_Q1_0)                                                                                                                              \
    X(T_Q2_0)                                                                                                                              \
    X(T_Q4_0) X(T_Q4_1) X(T_Q5_0) X(T_Q5_1) X(T_Q8_0) X(T_MXFP4) X(T_NVFP4) X(T_Q2_K) X(T_Q3_K) X(T_Q4_K) X(T_Q5_K) X(T_Q6_K) X(T_TQ1_0)   \
        X(T_TQ2_0) X(T_IQ1_S) X(T_IQ1_M) X(T_IQ2_XXS) X(T_IQ2_XS) X(T_IQ2_S) X(T_IQ3_XXS) X(T_IQ3_S) X(T_IQ4_NL) X(T_IQ4_XS)

bool cu_supported(int w) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return true;
    CU_TYPES(X)
#undef X
    return false;
}

void cu_init() {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (!g_ws[dev]) {
        CK(cudaDeviceGetAttribute(&g_sms[dev], cudaDevAttrMultiProcessorCount, dev));
        CK(cudaMalloc((void**)&g_ws[dev], kWs));
    }

    CK(cudaMemcpyToSymbol(g_iq2xxs, fb::iq2xxs_grid, sizeof(fb::iq2xxs_grid)));
    CK(cudaMemcpyToSymbol(g_iq2xs, fb::iq2xs_grid, sizeof(fb::iq2xs_grid)));
    CK(cudaMemcpyToSymbol(g_iq2s, fb::iq2s_grid, sizeof(fb::iq2s_grid)));
    CK(cudaMemcpyToSymbol(g_iq1s, fb::iq1s_grid, sizeof(fb::iq1s_grid)));
    CK(cudaMemcpyToSymbol(g_iq3xxs, fb::iq3xxs_grid, sizeof(fb::iq3xxs_grid)));
    CK(cudaMemcpyToSymbol(g_iq3s, fb::iq3s_grid, sizeof(fb::iq3s_grid)));
}

__global__ void k_ksum(const float* __restrict__ P, float* __restrict__ C, size_t n, int ks) {
    const size_t i = (blockIdx.x * (size_t)blockDim.x + threadIdx.x) * 4;
    if (i >= n)
        return;

    float4 s = *(const float4*)(P + i);
    for (int z = 1; z < ks; z++) {
        const float4 v = *(const float4*)(P + z * n + i);
        s.x += v.x;
        s.y += v.y;
        s.z += v.z;
        s.w += v.w;
    }

    *(float4*)(C + i) = s;
}

template <int T> static void quant(const float* A, int M, int K, CuAct a) {
    using F = Fmt<T>;
    cu_launch(k_quant < F::SG < 32 ? 32 : F::SG, F::MIN ? F::G : 0 >, M * K / 256, 256, 0, cu_default_stream, A, a);
    if (!cu_recorder)
        CK(cudaGetLastError());
}

void cu_quant(int w, const float* A, int M, int K, CuAct a) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return quant<T>(A, M, K, a);
    CU_TYPES(X)
#undef X
}

int cu_act(int w) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return (Fmt<T>::SG < 32 ? 32 : Fmt<T>::SG) << 8 | (Fmt<T>::MIN ? Fmt<T>::G : 0);
    CU_TYPES(X)
#undef X
    return -1;
}

// k_mma<T, GR, BMT>'s shared memory attribute on this device (once), and its blocks an SM
template <int T, bool GR, int BMT> static int mma_setup() {
    static int occ[16] = {};   // per device
    int dev = 0;
    CK(cudaGetDevice(&dev));
    if (!occ[dev]) {
        CK(cudaFuncSetAttribute(k_mma<T, GR, BMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Stage<T, BMT>::SMEM));
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ[dev], k_mma<T, GR, BMT>, NT, Stage<T, BMT>::SMEM));
        occ[dev] = occ[dev] < 1 ? 1 : occ[dev];
    }
    return occ[dev];
}

template <int T, int BMT> static void mma(const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K) {
    const int occ = mma_setup<T, false, BMT>();
    int dev = 0;
    CK(cudaGetDevice(&dev));

    // split K when the N x M tiles leave SMs idle (occ blocks an SM). Cost in K steps (measured: a step takes longer
    // with M; the partials' write and reduce take about 3 steps per M floats)
    constexpr int US = (Stage<T>::SK > Fmt<T>::SG ? Stage<T>::SK : Fmt<T>::SG) / BK;
    const int bxy = N / BN * ((M + BMT - 1) / BMT), nu = K / BK / US, slots = g_sms[dev] * occ;
    int ks = 1;
    double best = 1e30;
    for (int k = 1; g_ws[dev] && k <= 16 && k <= nu && (k == 1 || (size_t)k * M * N * 4 <= kWs); k++) {
        const double t = (double)((bxy * k + slots - 1) / slots) * ((nu + k - 1) / k) * US * (1 + std::min(M, BMT) / 600.0) +
                         (k > 1 ? 1 + 3e-6 * k * M * N : 0);
        if (t < best) {
            best = t;
            ks = k;
        }
    }

    cu_launch(k_mma<T, false, BMT>, dim3(N / BN, (M + BMT - 1) / BMT, ks), NT, Stage<T, BMT>::SMEM, cu_default_stream, W, ldw, a,
              ks > 1 ? g_ws[dev] : C, M, N, K, Groups{});
    if (ks > 1)
        cu_launch(k_ksum, (M * N / 4 + 255) / 256, 256, 0, cu_default_stream, g_ws[dev], C, (size_t)M * N, ks);
}

template <int T> static void launch(const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K, int path) {
    if (path == CU_GEMV || (path == CU_AUTO && M <= 8) || N % BN) {   // the MMA tiles N by BN (DSF's indexer weights: 32)
        for (int m0 = 0; m0 < M; m0 += 8) {   // up to 8 rows per pass
            const int m = M - m0 < 8 ? M - m0 : 8, nb = N / 4;
            const CuAct am = { a.q + (size_t)m0 * K, a.s + (size_t)m0 * K / 32, a.m + (size_t)m0 * (K / Fmt<T>::G) };
            float* Cm = C + (size_t)m0 * N;
            if (m > 4 && N % 8 == 0)   // (at 4 rows the 3090 measured slower: qkv 37 -> 53 us)
                cu_launch(k_gemv_w<T, 8>, N / 8, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
            else if (m <= 1)
                cu_launch(k_gemv<T, 1>, nb, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
            else if (m <= 2)
                cu_launch(k_gemv<T, 2>, nb, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
            else if (m <= 4)
                cu_launch(k_gemv<T, 4>, nb, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
            else
                cu_launch(k_gemv<T, 8>, nb, 128, 0, cu_default_stream, W, ldw, am, Cm, m, N, K);
        }
    } else if (path == CU_MMA32) {
        mma<T, 32>(W, ldw, a, C, M, N, K);
    } else {
        mma<T, BM>(W, ldw, a, C, M, N, K);
    }

    if (!cu_recorder)
        CK(cudaGetLastError());
}

void cu_gemm(int w, const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K, int path) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return launch<T>(W, ldw, a, C, M, N, K, path);
    CU_TYPES(X)
#undef X
}

template <int T> static void launch_g(const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off,
                                      const int* rows, int gmax, CuAct a, float* C, int N, int K) {
    if (N % 8 == 0)   // 2 rows a warp
        cu_launch(k_gemv_g<T, 2>, dim3(N / 8, gmax), 128, 0, cu_default_stream, W, ldw, wstride, ng, gslot, off, rows, a, C, N, K);
    else
        cu_launch(k_gemv_g<T, 1>, dim3(N / 4, gmax), 128, 0, cu_default_stream, W, ldw, wstride, ng, gslot, off, rows, a, C, N, K);
    if (!cu_recorder)
        CK(cudaGetLastError());
}

void cu_gemv_grouped(int w, const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
                     int gmax, CuAct a, float* C, int N, int K) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return launch_g<T>(W, ldw, wstride, ng, gslot, off, rows, gmax, a, C, N, K);
    CU_TYPES(X)
#undef X
}

template <int T, int BMT> static void mma_g(const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off,
                                            const int* rows, int gmax, int mmax, CuAct a, float* C, int N, int K) {
    mma_setup<T, true, BMT>();
    cu_launch(k_mma<T, true, BMT>, dim3(N / BN, (mmax + BMT - 1) / BMT, gmax), NT, Stage<T, BMT>::SMEM, cu_default_stream, W, ldw, a, C, 0,
              N, K, Groups{ ng, gslot, off, rows, wstride });
}

template <int T> static void launch_mg(const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off,
                                       const int* rows, int gmax, int mmax, CuAct a, float* C, int N, int K, int bm) {
    if (bm == 32)
        mma_g<T, 32>(W, ldw, wstride, ng, gslot, off, rows, gmax, mmax, a, C, N, K);
    else
        mma_g<T, BM>(W, ldw, wstride, ng, gslot, off, rows, gmax, mmax, a, C, N, K);
    if (!cu_recorder)
        CK(cudaGetLastError());
}

void cu_mma_grouped(int w, const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
                    int gmax, int mmax, CuAct a, float* C, int N, int K, int bm) {
#define X(T)                                                                                                                               \
    if (w == T)                                                                                                                            \
        return launch_mg<T>(W, ldw, wstride, ng, gslot, off, rows, gmax, mmax, a, C, N, K, bm);
    CU_TYPES(X)
#undef X
}
