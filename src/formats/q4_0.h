#pragma once
#include "../simd.h"

namespace fb {

struct blk_q4_0 {
    uint16_t d;       // scale (f16)
    uint8_t qs[16];   // 32 4-bit quants
};
static_assert(sizeof(blk_q4_0) == 18);

}

namespace FB_NS {

// x = d * (q - 8); element j < 16 is the low nibble of qs[j], j >= 16 the high nibble of qs[j - 16]
struct Q4_0 {
    using B = blk_q4_0;
    static constexpr Type id = T_Q4_0;
    static constexpr int QK = 32, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(0.003f, 0.009f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        for (int j = 0; j < 16; j++) {
            q[j] = (int8_t)((b.qs[j] & 15) - 8);
            q[j + 16] = (int8_t)((b.qs[j] >> 4) - 8);
        }

        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        nibbles16x2(b.qs, q);
        q[0] = _mm_sub_epi8(q[0], _mm_set1_epi8(8));
        q[1] = _mm_sub_epi8(q[1], _mm_set1_epi8(8));
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        q = _mm256_sub_epi8(nibbles32(b.qs), _mm256_set1_epi8(8));
        s = _mm256_set1_ps(f16(b.d));
    }
#endif
};

}
