#pragma once
#include <immintrin.h>
#include <cmath>
#include "common.h"

#ifndef FB_ISA
#error "define FB_ISA and FB_NS before including"
#endif

namespace FB_NS {
using namespace fb;

// a list of types, and f.template operator()<T>() for each
template <class... Ts> struct TL {};
template <class... Ts, class F> FB_INLINE void for_each(TL<Ts...>, F&& f) {
    (f.template operator()<Ts>(), ...);
}

FB_INLINE size_t row_bytes(int t, int n) {
    return (size_t)(n / kTypes[t].block) * kTypes[t].bytes;
}
FB_INLINE int imin(int a, int b) {
    return a < b ? a : b;
}
FB_INLINE int imax(int a, int b) {
    return a > b ? a : b;
}

// 64-byte aligned scratch, no std containers in ISA code
struct Buf {
    void* p;
    explicit Buf(size_t n) : p(fb_amalloc(n ? n : 64)) { memset(p, 0, n); }
    ~Buf() { fb_afree(p); }
    Buf(const Buf&) = delete;
    Buf& operator=(const Buf&) = delete;
    template <class T> T* as() const { return (T*)p; }
};

FB_INLINE float bits_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, 4);
    return f;
}

FB_INLINE uint32_t f32_bits(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    return u;
}

FB_INLINE float pow2(int n) {
    return bits_f32((uint32_t)(127 + n) << 23);
}

inline float f16_soft(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, e = h >> 10 & 31, m = h & 0x3ff;
    if (e == 0)
        return bits_f32(f32_bits(m * (1.0f / 16777216.0f)) | sign);

    if (e == 31)
        return bits_f32(sign | 0x7f800000 | m << 13);

    return bits_f32(sign | (e + 112) << 23 | m << 13);
}

inline uint16_t f16_from_soft(float f) {
    uint32_t x = f32_bits(f), sign = x >> 16 & 0x8000, ax = x & 0x7fffffff;
    if (ax >= 0x7f800000)
        return (uint16_t)(sign | 0x7c00 | (ax > 0x7f800000 ? 0x200 : 0));

    if (ax >= 0x477ff000)
        return (uint16_t)(sign | 0x7c00);

    if (ax < 0x38800000)
        return (uint16_t)(sign | (f32_bits(bits_f32(ax) + 0.5f) - 0x3f000000));

    ax += 0xc8000fff + (ax >> 13 & 1);
    return (uint16_t)(sign | ax >> 13);
}

#if FB_ISA >= FB_AVX2
FB_INLINE float f16(uint16_t h) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(h)));
}
FB_INLINE uint16_t to_f16(float f) {
    return (uint16_t)_mm_extract_epi16(_mm_cvtps_ph(_mm_set_ss(f), _MM_FROUND_TO_NEAREST_INT), 0);
}
#else
FB_INLINE float f16(uint16_t h) {
    return g_f16[h];
}
FB_INLINE uint16_t to_f16(float f) {
    return f16_from_soft(f);
}
#endif

FB_INLINE float bf16(uint16_t h) {
    return bits_f32((uint32_t)h << 16);
}

FB_INLINE uint16_t to_bf16(float f) {
    uint32_t u = f32_bits(f);
    u += 0x7fff + (u >> 16 & 1);
    return (uint16_t)(u >> 16);
}

FB_INLINE float e8m0_half(uint8_t e) {
    return bits_f32(e < 2 ? 0x00200000u << e : (uint32_t)(e - 1) << 23);
}

// unsigned E4M3 scale (NVFP4), times 0.5 to match the doubled E2M1 values
FB_INLINE float ue4m3_half(uint8_t x) {
    if (x == 0 || x == 0x7f)
        return 0.0f;

    int e = x >> 3 & 15, m = x & 7;
    return e ? (float)(8 + m) * pow2(e - 11) : (float)m * pow2(-10);
}

FB_INLINE float e4m3(uint8_t x) {
    int e = x >> 3 & 15, m = x & 7;
    float v = e ? (float)(8 + m) * pow2(e - 10) : (float)m * pow2(-9);
    return x & 0x80 ? -v : v;
}

// round half to even, |x| < 2^22
FB_INLINE int nearest(float x) {
    return (int)(f32_bits(x + 12582912.f) & 0x7fffff) - 0x400000;
}

// xorshift64*: the bench's random weights and activations
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567) {}

    uint64_t next() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 0x2545F4914F6CDD1Dull;
    }

    float uni() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }   // [0, 1)
    float range(float a, float b) { return a + (b - a) * uni(); }
    float gauss() { return (uni() + uni() + uni() + uni() - 2.0f) * 1.7320508f; }   // about N(0, 1)
    int below(int n) { return (int)(next() % (uint64_t)n); }

    void fill(uint8_t* p, size_t n) {
        for (size_t i = 0; i < n; i += 8) {
            uint64_t v = next();
            memcpy(p + i, &v, n - i < 8 ? n - i : 8);
        }
    }
};

// ---------------------------------------------------------------------------------------------
// Per-ISA vector layer.
// int path: a chunk of CK int8 values (vi8); vf (scales) and vi32 (dot products) lanes each cover 4 consecutive
// elements. float path: fch holds 32 floats as NV vectors of vf32.
// dec<W> decodes a chunk to int8 with per-lane scale and offset, decf<W> 32 elements to floats.

#if FB_ISA == FB_SCALAR

inline constexpr int CK = 32;
struct vi8 {
    int8_t v[32];
};
struct vi32 {
    int32_t v[8];
};
struct vf {
    float v[8];
};

FB_INLINE vf vzero() {
    vf r;
    for (float& x : r.v)
        x = 0;
    return r;
}

// scalar needs no u8 x s8 sign trick: all decoded q fit int8, so abs/sign are identities and dot is signed
FB_INLINE const vi8& abs8(const vi8& q) {
    return q;
}
FB_INLINE const vi8& sign8(const vi8& a, const vi8&) {
    return a;
}

FB_INLINE vi32 dot_us(const vi8& u, const vi8& s) {
    vi32 r;
    for (int l = 0; l < 8; l++) {
        int t = 0;
        for (int j = 0; j < 4; j++)
            t += u.v[4 * l + j] * s.v[4 * l + j];
        r.v[l] = t;
    }

    return r;
}

FB_INLINE vi32 sum4(const vi8& a) {
    vi32 r;
    for (int l = 0; l < 8; l++)
        r.v[l] = a.v[4 * l] + a.v[4 * l + 1] + a.v[4 * l + 2] + a.v[4 * l + 3];
    return r;
}

FB_INLINE vf cvt(const vi32& x) {
    vf r;
    for (int l = 0; l < 8; l++)
        r.v[l] = (float)x.v[l];
    return r;
}

FB_INLINE vf mul(const vf& a, const vf& b) {
    vf r;
    for (int l = 0; l < 8; l++)
        r.v[l] = a.v[l] * b.v[l];
    return r;
}

FB_INLINE vf fmadd(const vf& a, const vf& b, const vf& c) {
    vf r;
    for (int l = 0; l < 8; l++)
        r.v[l] = a.v[l] * b.v[l] + c.v[l];
    return r;
}

FB_INLINE float hsum(const vf& a) {
    float s = 0;
    for (float x : a.v)
        s += x;
    return s;
}

using vf32 = float;
inline constexpr int NV = 32;
struct fch {
    float v[32];
};
FB_INLINE vf32 zero32() {
    return 0.0f;
}
FB_INLINE vf32 ld32(const float* p) {
    return *p;
}
FB_INLINE vf32 bc32(float x) {
    return x;
}
FB_INLINE void st32(float* p, vf32 a) {
    *p = a;
}
FB_INLINE vf32 fma32(vf32 a, vf32 b, vf32 c) {
    return a * b + c;
}
FB_INLINE float hsum32(vf32 a) {
    return a;
}

template <class W> FB_INLINE void dec(const uint8_t* r, int k, vi8& q, vf& s, vf& m) {
    W::dec_ref(r, k, q.v, s.v, m.v);
}

template <class W> FB_INLINE void decf(const uint8_t* r, int k, fch& o) {
    if constexpr (W::kInt) {
        int8_t q[32];
        float s[8], m[8];
        W::dec_ref(r, k, q, s, m);
        for (int e = 0; e < 32; e++)
            o.v[e] = q[e] * s[e / 4] + (W::kMin ? m[e / 4] : 0.0f);
    } else {
        W::decf_ref(r, k, o.v);
    }
}

#elif FB_ISA == FB_SSE42

inline constexpr int CK = 32;
struct vi8 {
    __m128i v[2];
};
struct vi32 {
    __m128i v[2];
};
struct vf {
    __m128 v[2];
};
FB_INLINE vf vzero() {
    return { _mm_setzero_ps(), _mm_setzero_ps() };
}
FB_INLINE vi8 abs8(const vi8& q) {
    return { _mm_abs_epi8(q.v[0]), _mm_abs_epi8(q.v[1]) };
}
FB_INLINE vi8 sign8(const vi8& a, const vi8& q) {
    return { _mm_sign_epi8(a.v[0], q.v[0]), _mm_sign_epi8(a.v[1], q.v[1]) };
}

FB_INLINE vi32 dot_us(const vi8& u, const vi8& s) {
    const __m128i one = _mm_set1_epi16(1);
    return { _mm_madd_epi16(_mm_maddubs_epi16(u.v[0], s.v[0]), one), _mm_madd_epi16(_mm_maddubs_epi16(u.v[1], s.v[1]), one) };
}

FB_INLINE vi32 sum4(const vi8& a) {
    const __m128i o8 = _mm_set1_epi8(1), o16 = _mm_set1_epi16(1);
    return { _mm_madd_epi16(_mm_maddubs_epi16(o8, a.v[0]), o16), _mm_madd_epi16(_mm_maddubs_epi16(o8, a.v[1]), o16) };
}

FB_INLINE vf cvt(const vi32& x) {
    return { _mm_cvtepi32_ps(x.v[0]), _mm_cvtepi32_ps(x.v[1]) };
}
FB_INLINE vf mul(const vf& a, const vf& b) {
    return { _mm_mul_ps(a.v[0], b.v[0]), _mm_mul_ps(a.v[1], b.v[1]) };
}

FB_INLINE vf fmadd(const vf& a, const vf& b, const vf& c) {
    return { _mm_add_ps(_mm_mul_ps(a.v[0], b.v[0]), c.v[0]), _mm_add_ps(_mm_mul_ps(a.v[1], b.v[1]), c.v[1]) };
}

FB_INLINE float hsum128(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

FB_INLINE float hsum(const vf& a) {
    return hsum128(_mm_add_ps(a.v[0], a.v[1]));
}

using vf32 = __m128;
inline constexpr int NV = 8;
struct fch {
    __m128 v[8];
};
FB_INLINE vf32 zero32() {
    return _mm_setzero_ps();
}
FB_INLINE vf32 ld32(const float* p) {
    return _mm_loadu_ps(p);
}
FB_INLINE vf32 bc32(float x) {
    return _mm_set1_ps(x);
}
FB_INLINE void st32(float* p, vf32 a) {
    _mm_storeu_ps(p, a);
}
FB_INLINE vf32 fma32(vf32 a, vf32 b, vf32 c) {
    return _mm_add_ps(_mm_mul_ps(a, b), c);
}
FB_INLINE float hsum32(vf32 a) {
    return hsum128(a);
}

template <class W> FB_INLINE void dec(const uint8_t* r, int k, vi8& q, vf& s, vf& m) {
    W::dec128(r, k, q.v, s.v, m.v);
}

template <bool MIN> FB_INLINE void expand4(__m128i q, __m128 s, __m128 m, __m128* o) {
    __m128 s0 = _mm_shuffle_ps(s, s, 0x00), s1 = _mm_shuffle_ps(s, s, 0x55), s2 = _mm_shuffle_ps(s, s, 0xaa),
           s3 = _mm_shuffle_ps(s, s, 0xff);
    o[0] = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(q)), s0);
    o[1] = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q, 4))), s1);
    o[2] = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q, 8))), s2);
    o[3] = _mm_mul_ps(_mm_cvtepi32_ps(_mm_cvtepi8_epi32(_mm_srli_si128(q, 12))), s3);
    if constexpr (MIN) {
        o[0] = _mm_add_ps(o[0], _mm_shuffle_ps(m, m, 0x00));
        o[1] = _mm_add_ps(o[1], _mm_shuffle_ps(m, m, 0x55));
        o[2] = _mm_add_ps(o[2], _mm_shuffle_ps(m, m, 0xaa));
        o[3] = _mm_add_ps(o[3], _mm_shuffle_ps(m, m, 0xff));
    }
}

template <class W> FB_INLINE void decf(const uint8_t* r, int k, fch& o) {
    if constexpr (W::kInt) {
        __m128i q[2];
        __m128 s[2], m[2];
        W::dec128(r, k, q, s, m);
        expand4<W::kMin>(q[0], s[0], m[0], o.v);
        expand4<W::kMin>(q[1], s[1], m[1], o.v + 4);
    } else {
        W::decf128(r, k, o.v);
    }
}

#elif FB_ISA == FB_AVX2 || FB_ISA == FB_AVXVNNI

inline constexpr int CK = 32;
using vi8 = __m256i;
using vi32 = __m256i;
using vf = __m256;
FB_INLINE vf vzero() {
    return _mm256_setzero_ps();
}
FB_INLINE vi8 abs8(vi8 q) {
    return _mm256_abs_epi8(q);
}
FB_INLINE vi8 sign8(vi8 a, vi8 q) {
    return _mm256_sign_epi8(a, q);
}
#if FB_ISA == FB_AVXVNNI
FB_INLINE vi32 dot_us(vi8 u, vi8 s) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
}
FB_INLINE vi32 sum4(vi8 a) {
    return _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(1), a);
}
#else
FB_INLINE vi32 dot_us(vi8 u, vi8 s) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
}
FB_INLINE vi32 sum4(vi8 a) {
    return _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), a), _mm256_set1_epi16(1));
}
#endif
FB_INLINE vf cvt(vi32 x) {
    return _mm256_cvtepi32_ps(x);
}
FB_INLINE vf mul(vf a, vf b) {
    return _mm256_mul_ps(a, b);
}
FB_INLINE vf fmadd(vf a, vf b, vf c) {
    return _mm256_fmadd_ps(a, b, c);
}

FB_INLINE float hsum128(__m128 s) {
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

FB_INLINE float hsum(vf a) {
    return hsum128(_mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1)));
}

using vf32 = __m256;
inline constexpr int NV = 4;
struct fch {
    __m256 v[4];
};
FB_INLINE vf32 zero32() {
    return _mm256_setzero_ps();
}
FB_INLINE vf32 ld32(const float* p) {
    return _mm256_loadu_ps(p);
}
FB_INLINE vf32 bc32(float x) {
    return _mm256_set1_ps(x);
}
FB_INLINE void st32(float* p, vf32 a) {
    _mm256_storeu_ps(p, a);
}
FB_INLINE vf32 fma32(vf32 a, vf32 b, vf32 c) {
    return _mm256_fmadd_ps(a, b, c);
}
FB_INLINE float hsum32(vf32 a) {
    return hsum(a);
}

template <class W> FB_INLINE void dec(const uint8_t* r, int k, vi8& q, vf& s, vf& m) {
    W::dec256(r, k, q, s, m);
}

template <class W> FB_INLINE void decf(const uint8_t* r, int k, fch& o) {
    if constexpr (W::kInt) {
        __m256i q;
        __m256 s, m;
        W::dec256(r, k, q, s, m);
        __m128i lo = _mm256_castsi256_si128(q), hi = _mm256_extracti128_si256(q, 1);
        __m256i x[4] = { _mm256_cvtepi8_epi32(lo), _mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8)), _mm256_cvtepi8_epi32(hi),
                         _mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8)) };
        for (int v = 0; v < 4; v++) {
            __m256i idx = _mm256_setr_epi32(2 * v, 2 * v, 2 * v, 2 * v, 2 * v + 1, 2 * v + 1, 2 * v + 1, 2 * v + 1);
            __m256 f = _mm256_cvtepi32_ps(x[v]), sv = _mm256_permutevar8x32_ps(s, idx);
            if constexpr (W::kMin)
                o.v[v] = _mm256_fmadd_ps(f, sv, _mm256_permutevar8x32_ps(m, idx));
            else
                o.v[v] = _mm256_mul_ps(f, sv);
        }
    } else {
        W::decf256(r, k, o.v);
    }
}

#else   // AVX-512 family

inline constexpr int CK = 64;
using vi8 = __m512i;
using vi32 = __m512i;
using vf = __m512;
FB_INLINE vf vzero() {
    return _mm512_setzero_ps();
}
FB_INLINE vi8 abs8(vi8 q) {
    return _mm512_abs_epi8(q);
}
FB_INLINE vi8 sign8(vi8 a, vi8 q) {
    return _mm512_mask_sub_epi8(a, _mm512_movepi8_mask(q), _mm512_setzero_si512(), a);
}
#if FB_ISA >= FB_AVX512VNNI
FB_INLINE vi32 dot_us(vi8 u, vi8 s) {
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), u, s);
}
FB_INLINE vi32 sum4(vi8 a) {
    return _mm512_dpbusd_epi32(_mm512_setzero_si512(), _mm512_set1_epi8(1), a);
}
#else
FB_INLINE vi32 dot_us(vi8 u, vi8 s) {
    return _mm512_madd_epi16(_mm512_maddubs_epi16(u, s), _mm512_set1_epi16(1));
}
FB_INLINE vi32 sum4(vi8 a) {
    return _mm512_madd_epi16(_mm512_maddubs_epi16(_mm512_set1_epi8(1), a), _mm512_set1_epi16(1));
}
#endif
FB_INLINE vf cvt(vi32 x) {
    return _mm512_cvtepi32_ps(x);
}
FB_INLINE vf mul(vf a, vf b) {
    return _mm512_mul_ps(a, b);
}
FB_INLINE vf fmadd(vf a, vf b, vf c) {
    return _mm512_fmadd_ps(a, b, c);
}
FB_INLINE float hsum(vf a) {
    return _mm512_reduce_add_ps(a);
}

using vf32 = __m512;
inline constexpr int NV = 2;
struct fch {
    __m512 v[2];
};
FB_INLINE vf32 zero32() {
    return _mm512_setzero_ps();
}
FB_INLINE vf32 ld32(const float* p) {
    return _mm512_loadu_ps(p);
}
FB_INLINE vf32 bc32(float x) {
    return _mm512_set1_ps(x);
}
FB_INLINE void st32(float* p, vf32 a) {
    _mm512_storeu_ps(p, a);
}
FB_INLINE vf32 fma32(vf32 a, vf32 b, vf32 c) {
    return _mm512_fmadd_ps(a, b, c);
}
FB_INLINE float hsum32(vf32 a) {
    return _mm512_reduce_add_ps(a);
}

template <class W> FB_INLINE void dec(const uint8_t* r, int k, vi8& q, vf& s, vf& m) {
    __m256i q0, q1;
    __m256 s0, s1, m0, m1;
    W::dec256(r, k, q0, s0, m0);
    W::dec256(r, k + 32, q1, s1, m1);
    q = _mm512_inserti64x4(_mm512_castsi256_si512(q0), q1, 1);
    s = _mm512_insertf32x8(_mm512_castps256_ps512(s0), s1, 1);
    if constexpr (W::kMin)
        m = _mm512_insertf32x8(_mm512_castps256_ps512(m0), m1, 1);
}

template <class W> FB_INLINE void decf(const uint8_t* r, int k, fch& o) {
    if constexpr (W::kInt) {
        __m256i q;
        __m256 s, m;
        W::dec256(r, k, q, s, m);
        const __m512i i0 = _mm512_setr_epi32(0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3);
        const __m512i i1 = _mm512_setr_epi32(4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7);
        __m512 s5 = _mm512_castps256_ps512(s);
        __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_castsi256_si128(q)));
        __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm256_extracti128_si256(q, 1)));
        if constexpr (W::kMin) {
            __m512 m5 = _mm512_castps256_ps512(m);
            o.v[0] = _mm512_fmadd_ps(f0, _mm512_permutexvar_ps(i0, s5), _mm512_permutexvar_ps(i0, m5));
            o.v[1] = _mm512_fmadd_ps(f1, _mm512_permutexvar_ps(i1, s5), _mm512_permutexvar_ps(i1, m5));
        } else {
            o.v[0] = _mm512_mul_ps(f0, _mm512_permutexvar_ps(i0, s5));
            o.v[1] = _mm512_mul_ps(f1, _mm512_permutexvar_ps(i1, s5));
        }
    } else {
        W::decf512(r, k, o.v);
    }
}

#endif

inline constexpr int VW = 32 / NV;   // floats per vf32

// decode helpers of the format structs

#if FB_ISA >= FB_AVX2
FB_INLINE __m256 bcast2(float lo, float hi) {
    return _mm256_set_m128(_mm_set1_ps(hi), _mm_set1_ps(lo));
}

// 32 bits -> 32 bytes of 0x00/0xFF, bit e -> byte e
FB_INLINE __m256i bits_to_bytes(uint32_t b) {
    const __m256i shuf = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i bit = _mm256_set1_epi64x(0x8040201008040201ll);
    __m256i x = _mm256_shuffle_epi8(_mm256_set1_epi32((int)b), shuf);
    return _mm256_cmpeq_epi8(_mm256_and_si256(x, bit), bit);
}

// 16 bytes -> 32 nibbles, the low nibbles first
FB_INLINE __m256i nibbles32(const uint8_t* p) {
    __m128i x = _mm_loadu_si128((const __m128i*)p);
    return _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(x, 4), x), _mm256_set1_epi8(15));
}
#endif

#if FB_ISA == FB_SSE42
// 16 bits -> 16 bytes of 0x00/0xFF
FB_INLINE __m128i bits_to_bytes16(uint32_t b) {
    const __m128i shuf = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1);
    const __m128i bit = _mm_set1_epi64x(0x8040201008040201ll);
    __m128i x = _mm_shuffle_epi8(_mm_cvtsi32_si128((int)b), shuf);
    return _mm_cmpeq_epi8(_mm_and_si128(x, bit), bit);
}

// 16 bytes -> their low nibbles (q[0]) and high nibbles (q[1])
FB_INLINE void nibbles16x2(const uint8_t* p, __m128i* q) {
    __m128i x = _mm_loadu_si128((const __m128i*)p), m = _mm_set1_epi8(15);
    q[0] = _mm_and_si128(x, m);
    q[1] = _mm_and_si128(_mm_srli_epi16(x, 4), m);
}
#endif

}
