#pragma once
#include "../simd.h"

namespace fb {

struct blk_q5_1 {
    uint16_t d, m;    // scale and min (f16)
    uint8_t qh[4];    // the quants' fifth bits
    uint8_t qs[16];   // their low 4 bits
};
static_assert(sizeof(blk_q5_1) == 24);

}

namespace FB_NS {

// x = d * q + m, bit layout as Q5_0
struct Q5_1 {
    using B = blk_q5_1;
    static constexpr Type id = T_Q5_1;
    static constexpr int QK = 32, G = 32;
    static constexpr bool kInt = true, kSigned = false, kMin = true;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++) {
            b->d = to_f16(r.range(0.002f, 0.004f));
            b->m = to_f16(-r.range(0.03f, 0.05f));
        }
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float* m) {
        const B& b = blk(row, k);
        uint32_t qh;
        memcpy(&qh, b.qh, 4);
        for (int j = 0; j < 16; j++) {
            q[j] = (int8_t)((b.qs[j] & 15) | (qh >> j & 1) << 4);
            q[j + 16] = (int8_t)((b.qs[j] >> 4) | (qh >> (j + 16) & 1) << 4);
        }

        for (int l = 0; l < 8; l++) {
            s[l] = f16(b.d);
            m[l] = f16(b.m);
        }
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128* m) {
        const B& b = blk(row, k);
        uint32_t qh;
        memcpy(&qh, b.qh, 4);
        const __m128i h = _mm_set1_epi8(16);
        nibbles16x2(b.qs, q);
        q[0] = _mm_or_si128(q[0], _mm_and_si128(bits_to_bytes16(qh & 0xffff), h));
        q[1] = _mm_or_si128(q[1], _mm_and_si128(bits_to_bytes16(qh >> 16), h));
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
        m[0] = m[1] = _mm_set1_ps(f16(b.m));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256& m) {
        const B& b = blk(row, k);
        uint32_t qh;
        memcpy(&qh, b.qh, 4);
        q = _mm256_or_si256(nibbles32(b.qs), _mm256_and_si256(bits_to_bytes(qh), _mm256_set1_epi8(16)));
        s = _mm256_set1_ps(f16(b.d));
        m = _mm256_set1_ps(f16(b.m));
    }
#endif
};

}
