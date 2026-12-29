#pragma once
#include "../simd.h"
#include "iq_grids.h"

namespace fb {

struct blk_iq2_xs {
    uint16_t d;          // super-block scale (f16)
    uint16_t qs[32];     // per 8 elements: 9-bit grid index, 7-bit sign index
    uint8_t scales[8];   // a 4-bit scale per 16
};
static_assert(sizeof(blk_iq2_xs) == 74);

}

namespace FB_NS {

// each u16 of qs: 9-bit grid index + 7-bit sign index for 8 elements; one 4-bit scale per 16 elements:
// x = d * (0.5 + sc) / 4 * grid * sign
struct IQ2_XS {
    using B = blk_iq2_xs;
    static constexpr Type id = T_IQ2_XS;
    static constexpr int QK = 256, G = 16;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(4e-4f, 8e-4f));
    }

    static FB_INLINE void scales(const B& b, int c, float& d0, float& d1) {
        float d = f16(b.d) * 0.25f;
        d0 = d * (0.5f + (float)(b.scales[c] & 15));
        d1 = d * (0.5f + (float)(b.scales[c] >> 4));
    }

    // the float of a block that its integer sub-block scales multiply (gemm.h mk_i8b)
    static FB_INLINE float dsb(const B& b) { return f16(b.d) * 0.125f; }

    static FB_INLINE uint64_t group(const B& b, int c, int l, uint64_t& sg) {
        uint16_t v = b.qs[4 * c + l];
        sg = kSignBytes7.v[v >> 9];
        return iq2xs_grid[v & 511];
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        for (int l = 0; l < 4; l++) {
            uint64_t sg, g = group(b, c, l, sg);
            for (int j = 0; j < 8; j++) {
                int v = (int)(g >> 8 * j & 255);
                q[8 * l + j] = (int8_t)(sg >> 8 * j & 1 ? -v : v);
            }
        }

        float d0, d1;
        scales(b, c, d0, d1);
        for (int l = 0; l < 8; l++)
            s[l] = l < 4 ? d0 : d1;
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        uint64_t s0, s1, s2, s3;
        uint64_t g0 = group(b, c, 0, s0), g1 = group(b, c, 1, s1), g2 = group(b, c, 2, s2), g3 = group(b, c, 3, s3);
        __m128i x0 = _mm_set_epi64x(s1, s0), x1 = _mm_set_epi64x(s3, s2);
        q[0] = _mm_sub_epi8(_mm_xor_si128(_mm_set_epi64x(g1, g0), x0), x0);
        q[1] = _mm_sub_epi8(_mm_xor_si128(_mm_set_epi64x(g3, g2), x1), x1);
        float d0, d1;
        scales(b, c, d0, d1);
        s[0] = _mm_set1_ps(d0);
        s[1] = _mm_set1_ps(d1);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        uint64_t s0, s1, s2, s3;
        uint64_t g0 = group(b, c, 0, s0), g1 = group(b, c, 1, s1), g2 = group(b, c, 2, s2), g3 = group(b, c, 3, s3);
        __m256i x = _mm256_set_epi64x(s3, s2, s1, s0);
        q = _mm256_sub_epi8(_mm256_xor_si256(_mm256_set_epi64x(g3, g2, g1, g0), x), x);
        float d0, d1;
        scales(b, c, d0, d1);
        s = bcast2(d0, d1);
    }

    // gemm.h mk_i8b (AVX2): |q| (the grid), +-1 signs, the integer scales 2 sc + 1 of each 16 (x = dsb * that * grid * sign)
    static FB_INLINE void dec256u(const B& b, int c, __m256i& u, __m256i& g, __m256i& sc) {
        uint64_t s0, s1, s2, s3;
        const uint64_t g0 = group(b, c, 0, s0), g1 = group(b, c, 1, s1), g2 = group(b, c, 2, s2), g3 = group(b, c, 3, s3);
        u = _mm256_set_epi64x(g3, g2, g1, g0);
        g = _mm256_or_si256(_mm256_set_epi64x(s3, s2, s1, s0), _mm256_set1_epi8(1));
        sc = _mm256_set_m128i(_mm_load_si128((const __m128i*)kOdd16.v[b.scales[c] >> 4]),
                              _mm_load_si128((const __m128i*)kOdd16.v[b.scales[c] & 15]));
    }
#endif
};

}
