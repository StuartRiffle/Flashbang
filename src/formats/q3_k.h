#pragma once
#include "../simd.h"

namespace fb {

struct blk_q3_K {
    uint8_t hmask[32];    // the quants' high bits
    uint8_t qs[64];       // their low 2 bits
    uint8_t scales[12];   // 16 6-bit scales
    uint16_t d;           // super-block scale (f16)
};
static_assert(sizeof(blk_q3_K) == 110);

}

namespace FB_NS {

// 256 elements, 16 groups of 16 with signed 6-bit scales: x = d * (sc - 32) * q
// element e: h = e/128, j = e%128/32, l = e%32 -> q = (qs[32h + l] >> 2j & 3) - (hmask[l] bit 4h+j ? 0 : 4)
// scale i: low 4 bits from scales[i] (i < 8) or scales[i-8] >> 4, high 2 bits from scales[8 + i%4] >> 2(i/4)
struct Q3_K {
    using B = blk_q3_K;
    static constexpr Type id = T_Q3_K;
    static constexpr int QK = 256, G = 16;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static FB_INLINE int scale(const B& b, int i) {
        int lo = i < 8 ? b.scales[i] & 15 : b.scales[i - 8] >> 4;
        int hi = b.scales[8 + i % 4] >> 2 * (i / 4) & 3;
        return (lo | hi << 4) - 32;
    }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(0.0002f, 0.0005f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, j = c % 4;
        for (int l = 0; l < 32; l++)
            q[l] = (int8_t)((b.qs[32 * h + l] >> 2 * j & 3) - (b.hmask[l] >> (4 * h + j) & 1 ? 0 : 4));
        float d = f16(b.d);
        for (int l = 0; l < 8; l++)
            s[l] = d * (float)scale(b, 2 * c + l / 4);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, j = c % 4;
        const __m128i sl = _mm_cvtsi32_si128(2 * j), sh = _mm_cvtsi32_si128(4 * h + j);
        const __m128i m3 = _mm_set1_epi8(3), one = _mm_set1_epi8(1), four = _mm_set1_epi8(4);
        for (int t = 0; t < 2; t++) {
            __m128i lo = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(b.qs + 32 * h + 16 * t)), sl), m3);
            __m128i hb = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(b.hmask + 16 * t)), sh), one);
            q[t] = _mm_sub_epi8(_mm_or_si128(lo, _mm_slli_epi16(hb, 2)), four);
        }

        float d = f16(b.d);
        s[0] = _mm_set1_ps(d * (float)scale(b, 2 * c));
        s[1] = _mm_set1_ps(d * (float)scale(b, 2 * c + 1));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, j = c % 4;
        __m256i lo = _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)(b.qs + 32 * h)), _mm_cvtsi32_si128(2 * j)),
                                      _mm256_set1_epi8(3));
        __m256i hb = _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)b.hmask), _mm_cvtsi32_si128(4 * h + j)),
                                      _mm256_set1_epi8(1));
        q = _mm256_sub_epi8(_mm256_or_si256(lo, _mm256_slli_epi16(hb, 2)), _mm256_set1_epi8(4));
        float d = f16(b.d);
        s = bcast2(d * (float)scale(b, 2 * c), d * (float)scale(b, 2 * c + 1));
    }
#endif
};

}
