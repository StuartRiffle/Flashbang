#pragma once
#include "../simd.h"

namespace fb {

struct blk_q4_1 {
    uint16_t d, m;    // scale and min (f16)
    uint8_t qs[16];   // 32 4-bit quants
};
static_assert(sizeof(blk_q4_1) == 20);

}

namespace FB_NS {

// x = d * q + m, nibble layout as Q4_0
struct Q4_1 {
    using B = blk_q4_1;
    static constexpr Type id = T_Q4_1;
    static constexpr int QK = 32, G = 32;
    static constexpr bool kInt = true, kSigned = false, kMin = true;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++) {
            b->d = to_f16(r.range(0.004f, 0.008f));
            b->m = to_f16(-r.range(0.03f, 0.05f));
        }
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float* m) {
        const B& b = blk(row, k);
        for (int j = 0; j < 16; j++) {
            q[j] = (int8_t)(b.qs[j] & 15);
            q[j + 16] = (int8_t)(b.qs[j] >> 4);
        }

        for (int l = 0; l < 8; l++) {
            s[l] = f16(b.d);
            m[l] = f16(b.m);
        }
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128* m) {
        const B& b = blk(row, k);
        nibbles16x2(b.qs, q);
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
        m[0] = m[1] = _mm_set1_ps(f16(b.m));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256& m) {
        const B& b = blk(row, k);
        q = nibbles32(b.qs);
        s = _mm256_set1_ps(f16(b.d));
        m = _mm256_set1_ps(f16(b.m));
    }
#endif
};

}
