#pragma once
#include "../simd.h"

namespace fb {

struct blk_q1_0 {
    uint16_t d;       // scale (f16)
    uint8_t qs[16];   // 128 sign bits
};
static_assert(sizeof(blk_q1_0) == 18);

}

namespace FB_NS {

// 128 elements, x = bit ? +d : -d, element e is bit e%8 of qs[e/8]
struct Q1_0 {
    using B = blk_q1_0;
    static constexpr Type id = T_Q1_0;
    static constexpr int QK = 128, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(0.02f, 0.06f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int e0 = k % QK;
        for (int e = 0; e < 32; e++)
            q[e] = b.qs[(e0 + e) / 8] >> ((e0 + e) % 8) & 1 ? 1 : -1;
        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        uint32_t bits;
        memcpy(&bits, b.qs + k % QK / 8, 4);
        const __m128i two = _mm_set1_epi8(2), one = _mm_set1_epi8(1);
        q[0] = _mm_sub_epi8(_mm_and_si128(bits_to_bytes16(bits & 0xffff), two), one);
        q[1] = _mm_sub_epi8(_mm_and_si128(bits_to_bytes16(bits >> 16), two), one);
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        uint32_t bits;
        memcpy(&bits, b.qs + k % QK / 8, 4);
        q = _mm256_sub_epi8(_mm256_and_si256(bits_to_bytes(bits), _mm256_set1_epi8(2)), _mm256_set1_epi8(1));
        s = _mm256_set1_ps(f16(b.d));
    }
#endif
};

}
