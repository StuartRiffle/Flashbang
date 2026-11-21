#pragma once
#include "../simd.h"

namespace fb {

struct blk_iq4_nl {
    uint16_t d;       // scale (f16)
    uint8_t qs[16];   // 32 4-bit indices into kValuesIQ4NL
};
static_assert(sizeof(blk_iq4_nl) == 18);

}

namespace FB_NS {

// non-linear 4-bit: x = d * kValuesIQ4NL[nibble], nibble layout as Q4_0
struct IQ4_NL {
    using B = blk_iq4_nl;
    static constexpr Type id = T_IQ4_NL;
    static constexpr int QK = 32, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(0.0003f, 0.0006f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        for (int j = 0; j < 16; j++) {
            q[j] = kValuesIQ4NL[b.qs[j] & 15];
            q[j + 16] = kValuesIQ4NL[b.qs[j] >> 4];
        }

        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        const __m128i t = _mm_loadu_si128((const __m128i*)kValuesIQ4NL);
        nibbles16x2(b.qs, q);
        q[0] = _mm_shuffle_epi8(t, q[0]);
        q[1] = _mm_shuffle_epi8(t, q[1]);
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        const __m256i t = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kValuesIQ4NL));
        q = _mm256_shuffle_epi8(t, nibbles32(b.qs));
        s = _mm256_set1_ps(f16(b.d));
    }
#endif
};

}
