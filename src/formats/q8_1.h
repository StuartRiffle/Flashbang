#pragma once
#include "q8_0.h"

namespace fb {

struct blk_q8_1 {
    uint16_t d, s;   // scale, and d * sum(qs) (f16)
    int8_t qs[32];   // 8-bit quants
};
static_assert(sizeof(blk_q8_1) == 36);

}

namespace FB_NS {

// like Q8_0, plus s = d * sum(qs)
struct Q8_1 {
    using B = blk_q8_1;
    static constexpr Type id = T_Q8_1;
    static constexpr int QK = 32, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        memcpy(q, b.qs, 32);
        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d);
    }

    static void quant_ref(const float* x, uint8_t* dst, int n) {
        for (B* b = (B*)dst; b < (B*)dst + n / QK; b++, x += QK) {
            float amax = 0;
            for (int j = 0; j < QK; j++)
                amax = fmaxf(amax, fabsf(x[j]));
            float d = amax / 127, id = d ? 1 / d : 0;
            int sum = 0;
            for (int j = 0; j < QK; j++)
                sum += b->qs[j] = (int8_t)nearest(x[j] * id);
            b->d = to_f16(d);
            b->s = to_f16(d * sum);
        }
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        q[0] = _mm_loadu_si128((const __m128i*)b.qs);
        q[1] = _mm_loadu_si128((const __m128i*)(b.qs + 16));
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        q = _mm256_loadu_si256((const __m256i*)b.qs);
        s = _mm256_set1_ps(f16(b.d));
    }

    static void quant256(const float* x, uint8_t* dst, int n) {
        for (B* b = (B*)dst; b < (B*)dst + n / QK; b++, x += QK) {
            float d = Q8_0::amax32(x) / 127, id = d ? 1 / d : 0;
            __m256i q = Q8_0::q32(x, id);
            __m256i s4 = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), q), _mm256_set1_epi16(1));
            __m128i s = _mm_add_epi32(_mm256_castsi256_si128(s4), _mm256_extracti128_si256(s4, 1));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
            s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
            _mm256_storeu_si256((__m256i*)b->qs, q);
            b->d = to_f16(d);
            b->s = to_f16(d * _mm_cvtsi128_si32(s));
        }
    }
#endif
};

}
