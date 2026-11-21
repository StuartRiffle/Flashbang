#pragma once
#include "../simd.h"

namespace fb {

struct blk_q2_0 {
    uint16_t d;       // scale (f16)
    uint8_t qs[16];   // 64 2-bit quants
};
static_assert(sizeof(blk_q2_0) == 18);

}

namespace FB_NS {

// 64 elements, x = d * (q - 1), q = bits 2(e%4)..2(e%4)+1 of qs[e/4]
struct Q2_0 {
    using B = blk_q2_0;
    static constexpr Type id = T_Q2_0;
    static constexpr int QK = 64, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(0.02f, 0.04f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int e0 = k % QK;
        for (int e = 0; e < 32; e++)
            q[e] = (int8_t)((b.qs[(e0 + e) / 4] >> 2 * ((e0 + e) % 4) & 3) - 1);
        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d);
    }

#if FB_ISA >= FB_SSE42
    // 8 bytes -> 32 two-bit codes in element order
    static FB_INLINE void codes(const uint8_t* p, __m128i& lo, __m128i& hi) {
        __m128i x = _mm_loadl_epi64((const __m128i*)p), m = _mm_set1_epi8(3);
        __m128i v0 = _mm_and_si128(x, m), v1 = _mm_and_si128(_mm_srli_epi16(x, 2), m);
        __m128i v2 = _mm_and_si128(_mm_srli_epi16(x, 4), m), v3 = _mm_and_si128(_mm_srli_epi16(x, 6), m);
        __m128i a = _mm_unpacklo_epi8(v0, v1), b = _mm_unpacklo_epi8(v2, v3);
        lo = _mm_unpacklo_epi16(a, b);
        hi = _mm_unpackhi_epi16(a, b);
    }

    // the values: the codes minus one
    static FB_INLINE void unpack(const uint8_t* p, __m128i& lo, __m128i& hi) {
        const __m128i one = _mm_set1_epi8(1);
        codes(p, lo, hi);
        lo = _mm_sub_epi8(lo, one);
        hi = _mm_sub_epi8(hi, one);
    }
#endif
    static constexpr int kOff = 1;   // x = d * (code - kOff)
#if FB_ISA == FB_SSE42
    // gemm.h mk_i8c: the unsigned codes of the 32 at k and the scale
    static FB_INLINE void dec128c(const uint8_t* row, int k, __m128i* c, float& d) {
        const B& b = blk(row, k);
        codes(b.qs + k % QK / 4, c[0], c[1]);
        d = f16(b.d);
    }
#endif
#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        unpack(b.qs + k % QK / 4, q[0], q[1]);
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        __m128i lo, hi;
        unpack(b.qs + k % QK / 4, lo, hi);
        q = _mm256_set_m128i(hi, lo);
        s = _mm256_set1_ps(f16(b.d));
    }

    static FB_INLINE void dec256c(const uint8_t* row, int k, __m256i& c, float& d) {   // gemm.h mk_i8c (AVX2)
        const B& b = blk(row, k);
        __m128i lo, hi;
        codes(b.qs + k % QK / 4, lo, hi);
        c = _mm256_set_m128i(hi, lo);
        d = f16(b.d);
    }
#endif
};

}
