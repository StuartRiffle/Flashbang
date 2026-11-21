#pragma once
#include "../simd.h"

namespace fb {

struct blk_tq1_0 {
    uint8_t qs[48];   // ternary digits, 5 per byte (elements 0 .. 239)
    uint8_t qh[4];    // 4 per byte (elements 240 .. 255)
    uint16_t d;       // scale (f16)
};
static_assert(sizeof(blk_tq1_0) == 54);

// base-3 digit n of a byte b is ((uint8_t)(b * 3^n) * 3) >> 8
// elements 0..159: digit e/32 of qs[e%32]; 160..239: digit (e-160)/16 of qs[32 + e%16];
// 240..255: digit (e-240)/4 of qh[e%4]. Per 32-element group: multiplier for each element.
struct TQ1Mul {
    uint16_t v[8][32];
};

consteval TQ1Mul make_tq1_mul() {
    const uint16_t p3[6] = { 1, 3, 9, 27, 81, 243 };
    TQ1Mul t{};
    for (int c = 0; c < 8; c++)
        for (int e = 0; e < 32; e++) {
            int i = 32 * c + e;
            t.v[c][e] = i < 160 ? p3[i / 32] : i < 240 ? p3[(i - 160) / 16] : p3[(i - 240) / 4];
        }
    return t;
}
inline constexpr auto kTQ1Mul = make_tq1_mul();
}

namespace FB_NS {

struct TQ1_0 {
    using B = blk_tq1_0;
    static constexpr Type id = T_TQ1_0;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }
    static FB_INLINE uint8_t src(const B& b, int i) { return i < 160 ? b.qs[i % 32] : i < 240 ? b.qs[32 + i % 16] : b.qh[i % 4]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(0.03f, 0.06f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        for (int e = 0; e < 32; e++) {
            uint8_t v = (uint8_t)(src(b, 32 * c + e) * kTQ1Mul.v[c][e]);
            q[e] = (int8_t)((v * 3 >> 8) - 1);
        }

        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d);
    }

#if FB_ISA >= FB_SSE42
    // the two 16-byte source halves of group c
    static FB_INLINE void sources(const B& b, int c, __m128i& lo, __m128i& hi) {
        if (c < 5) {
            lo = _mm_loadu_si128((const __m128i*)b.qs);
            hi = _mm_loadu_si128((const __m128i*)(b.qs + 16));
        } else {
            lo = _mm_loadu_si128((const __m128i*)(b.qs + 32));
            if (c < 7) {
                hi = lo;
            } else {
                int h;
                memcpy(&h, b.qh, 4);
                hi = _mm_set1_epi32(h);
            }
        }
    }
#endif
#if FB_ISA == FB_SSE42
    static FB_INLINE __m128i digits8(__m128i x, const uint16_t* mul) {
        __m128i p = _mm_and_si128(_mm_mullo_epi16(_mm_cvtepu8_epi16(x), _mm_loadu_si128((const __m128i*)mul)), _mm_set1_epi16(255));
        return _mm_srli_epi16(_mm_mullo_epi16(p, _mm_set1_epi16(3)), 8);
    }

    static FB_INLINE __m128i digits16(__m128i x, const uint16_t* mul) {
        return _mm_sub_epi8(_mm_packus_epi16(digits8(x, mul), digits8(_mm_srli_si128(x, 8), mul + 8)), _mm_set1_epi8(1));
    }

    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        __m128i lo, hi;
        sources(b, c, lo, hi);
        q[0] = digits16(lo, kTQ1Mul.v[c]);
        q[1] = digits16(hi, kTQ1Mul.v[c] + 16);
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE __m128i digits16(__m128i x, const uint16_t* mul) {
        __m256i p =
            _mm256_and_si256(_mm256_mullo_epi16(_mm256_cvtepu8_epi16(x), _mm256_loadu_si256((const __m256i*)mul)), _mm256_set1_epi16(255));
        __m256i d = _mm256_srli_epi16(_mm256_mullo_epi16(p, _mm256_set1_epi16(3)), 8);
        return _mm_packus_epi16(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
    }

    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        __m128i lo, hi;
        sources(b, c, lo, hi);
        q = _mm256_sub_epi8(_mm256_set_m128i(digits16(hi, kTQ1Mul.v[c] + 16), digits16(lo, kTQ1Mul.v[c])), _mm256_set1_epi8(1));
        s = _mm256_set1_ps(f16(b.d));
    }
#endif
};

}
