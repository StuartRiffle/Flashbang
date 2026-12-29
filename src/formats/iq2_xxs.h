#pragma once
#include "../simd.h"
#include "iq_grids.h"

namespace fb {

struct blk_iq2_xxs {
    uint16_t d;        // super-block scale (f16)
    uint16_t qs[32];   // per group of 32: 4 grid indices (u32), 4 sign indices + scale (u32)
};
static_assert(sizeof(blk_iq2_xxs) == 66);

}

namespace FB_NS {

// 256 elements, groups of 32 described by 8 bytes: 4 grid indices (u32 a0), then a1 = 4 x 7-bit sign
// indices (parity gives the 8th sign) + 4-bit scale in the top bits. x = d * (0.5 + a1>>28) / 4 * grid * sign
struct IQ2_XXS {
    using B = blk_iq2_xxs;
    static constexpr Type id = T_IQ2_XXS;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(4e-4f, 8e-4f));
    }

    static FB_INLINE void parts(const B& b, int c, uint32_t& a0, uint32_t& a1, float& db) {
        memcpy(&a0, b.qs + 4 * c, 4);
        memcpy(&a1, b.qs + 4 * c + 2, 4);
        db = f16(b.d) * (0.5f + (float)(a1 >> 28)) * 0.25f;
    }

    // the float of a block that its integer sub-block scales multiply (gemm.h mk_i8b)
    static FB_INLINE float dsb(const B& b) { return f16(b.d) * 0.125f; }

    static FB_INLINE uint64_t group(uint32_t a0, uint32_t a1, int l, uint64_t& sg) {
        sg = kSignBytes7.v[a1 >> 7 * l & 127];
        return iq2xxs_grid[a0 >> 8 * l & 255];
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        uint32_t a0, a1;
        float db;
        parts(blk(row, k), k % QK / 32, a0, a1, db);
        for (int l = 0; l < 4; l++) {
            uint64_t sg, g = group(a0, a1, l, sg);
            for (int j = 0; j < 8; j++) {
                int v = (int)(g >> 8 * j & 255);
                q[8 * l + j] = (int8_t)(sg >> 8 * j & 1 ? -v : v);
            }
        }

        for (int l = 0; l < 8; l++)
            s[l] = db;
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        uint32_t a0, a1;
        float db;
        uint64_t s0, s1, s2, s3;
        parts(blk(row, k), k % QK / 32, a0, a1, db);
        uint64_t g0 = group(a0, a1, 0, s0), g1 = group(a0, a1, 1, s1), g2 = group(a0, a1, 2, s2), g3 = group(a0, a1, 3, s3);
        __m128i x0 = _mm_set_epi64x(s1, s0), x1 = _mm_set_epi64x(s3, s2);
        q[0] = _mm_sub_epi8(_mm_xor_si128(_mm_set_epi64x(g1, g0), x0), x0);
        q[1] = _mm_sub_epi8(_mm_xor_si128(_mm_set_epi64x(g3, g2), x1), x1);
        s[0] = s[1] = _mm_set1_ps(db);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        uint32_t a0, a1;
        float db;
        uint64_t s0, s1, s2, s3;
        parts(blk(row, k), k % QK / 32, a0, a1, db);
        uint64_t g0 = group(a0, a1, 0, s0), g1 = group(a0, a1, 1, s1), g2 = group(a0, a1, 2, s2), g3 = group(a0, a1, 3, s3);
        __m256i x = _mm256_set_epi64x(s3, s2, s1, s0);
        q = _mm256_sub_epi8(_mm256_xor_si256(_mm256_set_epi64x(g3, g2, g1, g0), x), x);
        s = _mm256_set1_ps(db);
    }

    // gemm.h mk_i8b (AVX2): |q| (the grid), +-1 signs, the integer scale 2 (a1 >> 28) + 1 (x = dsb * that * grid * sign)
    static FB_INLINE void dec256u(const B& b, int c, __m256i& u, __m256i& g, __m256i& sc) {
        uint32_t a0, a1;
        memcpy(&a0, b.qs + 4 * c, 4);
        memcpy(&a1, b.qs + 4 * c + 2, 4);
        uint64_t s0, s1, s2, s3;
        const uint64_t g0 = group(a0, a1, 0, s0), g1 = group(a0, a1, 1, s1), g2 = group(a0, a1, 2, s2), g3 = group(a0, a1, 3, s3);
        u = _mm256_set_epi64x(g3, g2, g1, g0);
        g = _mm256_or_si256(_mm256_set_epi64x(s3, s2, s1, s0), _mm256_set1_epi8(1));
        sc = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kOdd16.v[a1 >> 28]));
    }
#endif
};

}
