#pragma once
#include "../simd.h"

namespace fb {

struct blk_nvfp4 {
    uint8_t d[4];     // a UE4M3 scale per 16
    uint8_t qs[32];   // 64 E2M1 values
};
static_assert(sizeof(blk_nvfp4) == 36);

}

namespace FB_NS {

// 64 elements in 4 sub-blocks of 16, each with an unsigned E4M3 scale; sub-block s uses qs[8s..8s+7],
// element j < 8 is the low nibble of qs[8s+j], j >= 8 the high nibble of qs[8s+j-8]
struct NVFP4 {
    using B = blk_nvfp4;
    static constexpr Type id = T_NVFP4;
    static constexpr int QK = 64, G = 16;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            for (uint8_t& d : b->d)
                d = (uint8_t)((1 + r.below(3)) << 3 | r.below(8));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int h = k % QK / 32;
        for (int t = 0; t < 2; t++) {
            const uint8_t* p = b.qs + 8 * (2 * h + t);
            for (int j = 0; j < 8; j++) {
                q[16 * t + j] = kValuesFP4[p[j] & 15];
                q[16 * t + 8 + j] = kValuesFP4[p[j] >> 4];
            }

            for (int l = 0; l < 4; l++)
                s[4 * t + l] = ue4m3_half(b.d[2 * h + t]);
        }
    }

#if FB_ISA >= FB_SSE42
    static FB_INLINE void unpack(const uint8_t* p, __m128i& lo, __m128i& hi) {
        const __m128i t = _mm_loadu_si128((const __m128i*)kValuesFP4), m = _mm_set1_epi8(15);
        __m128i x = _mm_loadu_si128((const __m128i*)p);
        __m128i a = _mm_and_si128(x, m), b = _mm_and_si128(_mm_srli_epi16(x, 4), m);
        lo = _mm_shuffle_epi8(t, _mm_unpacklo_epi64(a, b));
        hi = _mm_shuffle_epi8(t, _mm_unpackhi_epi64(a, b));
    }
#endif
#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int h = k % QK / 32;
        unpack(b.qs + 16 * h, q[0], q[1]);
        s[0] = _mm_set1_ps(ue4m3_half(b.d[2 * h]));
        s[1] = _mm_set1_ps(ue4m3_half(b.d[2 * h + 1]));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int h = k % QK / 32;
        __m128i lo, hi;
        unpack(b.qs + 16 * h, lo, hi);
        q = _mm256_set_m128i(hi, lo);
        s = bcast2(ue4m3_half(b.d[2 * h]), ue4m3_half(b.d[2 * h + 1]));
    }
#endif
};

}
