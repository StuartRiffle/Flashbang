#pragma once
#include "../simd.h"

namespace fb {

struct blk_tq2_0 {
    uint8_t qs[64];   // 2-bit ternary quants
    uint16_t d;       // scale (f16)
};
static_assert(sizeof(blk_tq2_0) == 66);

}

namespace FB_NS {

// ternary, 2 bits each: x = d * (q - 1); group c (32 elements) is qs[32(c/4) .. +31] >> 2(c%4) & 3
struct TQ2_0 {
    using B = blk_tq2_0;
    static constexpr Type id = T_TQ2_0;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(0.03f, 0.06f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const uint8_t* p = b.qs + 32 * (c / 4);
        for (int l = 0; l < 32; l++)
            q[l] = (int8_t)((p[l] >> 2 * (c % 4) & 3) - 1);
        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const uint8_t* p = b.qs + 32 * (c / 4);
        const __m128i sh = _mm_cvtsi32_si128(2 * (c % 4)), m3 = _mm_set1_epi8(3), one = _mm_set1_epi8(1);
        q[0] = _mm_sub_epi8(_mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)p), sh), m3), one);
        q[1] = _mm_sub_epi8(_mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(p + 16)), sh), m3), one);
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        __m256i x = _mm256_loadu_si256((const __m256i*)(b.qs + 32 * (c / 4)));
        q = _mm256_sub_epi8(_mm256_and_si256(_mm256_srl_epi16(x, _mm_cvtsi32_si128(2 * (c % 4))), _mm256_set1_epi8(3)),
                            _mm256_set1_epi8(1));
        s = _mm256_set1_ps(f16(b.d));
    }
#endif
};

}
