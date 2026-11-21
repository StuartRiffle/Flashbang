#pragma once
#include "../simd.h"

namespace fb {

struct blk_mxfp4 {
    uint8_t e;        // shared E8M0 exponent
    uint8_t qs[16];   // 32 E2M1 values
};
static_assert(sizeof(blk_mxfp4) == 17);

}

namespace FB_NS {

// OCP MX: E2M1 elements (stored doubled as int) with an E8M0 shared scale (halved), nibble layout as Q4_0
struct MXFP4 {
    using B = blk_mxfp4;
    static constexpr Type id = T_MXFP4;
    static constexpr int QK = 32, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->e = (uint8_t)(119 + r.below(3));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        for (int j = 0; j < 16; j++) {
            q[j] = kValuesFP4[b.qs[j] & 15];
            q[j + 16] = kValuesFP4[b.qs[j] >> 4];
        }

        for (int l = 0; l < 8; l++)
            s[l] = e8m0_half(b.e);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        const __m128i t = _mm_loadu_si128((const __m128i*)kValuesFP4);
        nibbles16x2(b.qs, q);
        q[0] = _mm_shuffle_epi8(t, q[0]);
        q[1] = _mm_shuffle_epi8(t, q[1]);
        s[0] = s[1] = _mm_set1_ps(e8m0_half(b.e));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        const __m256i t = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kValuesFP4));
        q = _mm256_shuffle_epi8(t, nibbles32(b.qs));
        s = _mm256_set1_ps(e8m0_half(b.e));
    }
#endif
};

}
