#pragma once
#include "../simd.h"
#include "iq_grids.h"

namespace fb {

struct blk_iq3_xxs {
    uint16_t d;       // super-block scale (f16)
    uint8_t qs[96];   // grid indices (64 bytes), then per 32 4 sign indices + scale (u32)
};
static_assert(sizeof(blk_iq3_xxs) == 98);

}

namespace FB_NS {

// qs[0..63]: 8-bit indices into a 4-value grid (8 per group of 32); qs[64 + 4c]: u32 with 4 x 7-bit sign
// indices and a 4-bit scale on top: x = d * (0.5 + a>>28) / 2 * grid * sign
struct IQ3_XXS {
    using B = blk_iq3_xxs;
    static constexpr Type id = T_IQ3_XXS;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(1.5e-4f, 3e-4f));
    }

    static FB_INLINE uint32_t aux(const B& b, int c, float& db) {
        uint32_t a;
        memcpy(&a, b.qs + 64 + 4 * c, 4);
        db = f16(b.d) * (0.5f + (float)(a >> 28)) * 0.5f;
        return a;
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        float db;
        uint32_t a = aux(b, c, db);
        for (int l = 0; l < 4; l++) {
            uint64_t g = iq3xxs_grid[b.qs[8 * c + 2 * l]] | (uint64_t)iq3xxs_grid[b.qs[8 * c + 2 * l + 1]] << 32;
            uint64_t sg = kSignBytes7.v[a >> 7 * l & 127];
            for (int j = 0; j < 8; j++) {
                int v = (int)(g >> 8 * j & 255);
                q[8 * l + j] = (int8_t)(sg >> 8 * j & 1 ? -v : v);
            }
        }

        for (int l = 0; l < 8; l++)
            s[l] = db;
    }

    // the float of a block that its integer sub-block scales multiply (gemm.h mk_i8b)
    static FB_INLINE float dsb(const B& b) { return f16(b.d) * 0.25f; }
#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        float db;
        uint32_t a = aux(b, c, db);
        const uint8_t* p = b.qs + 8 * c;
        __m128i g0 = _mm_setr_epi32(iq3xxs_grid[p[0]], iq3xxs_grid[p[1]], iq3xxs_grid[p[2]], iq3xxs_grid[p[3]]);
        __m128i g1 = _mm_setr_epi32(iq3xxs_grid[p[4]], iq3xxs_grid[p[5]], iq3xxs_grid[p[6]], iq3xxs_grid[p[7]]);
        __m128i x0 = _mm_set_epi64x(kSignBytes7.v[a >> 7 & 127], kSignBytes7.v[a & 127]);
        __m128i x1 = _mm_set_epi64x(kSignBytes7.v[a >> 21 & 127], kSignBytes7.v[a >> 14 & 127]);
        q[0] = _mm_sub_epi8(_mm_xor_si128(g0, x0), x0);
        q[1] = _mm_sub_epi8(_mm_xor_si128(g1, x1), x1);
        s[0] = s[1] = _mm_set1_ps(db);
    }

    // gemm.h mk_i8b: |q| (the grid), +-1 signs, the integer scale 2 (a >> 28) + 1 (x = dsb * that * grid * sign)
    static FB_INLINE void dec128u(const B& b, int c, __m128i* u, __m128i* g, __m128i* sc) {   // group c of 32
        uint32_t a;
        memcpy(&a, b.qs + 64 + 4 * c, 4);
        const uint8_t* p = b.qs + 8 * c;   // byte loads: one 64-bit load and shifts measured slower on Westmere
        const __m128i one = _mm_set1_epi8(1);
        u[0] = _mm_setr_epi32(iq3xxs_grid[p[0]], iq3xxs_grid[p[1]], iq3xxs_grid[p[2]], iq3xxs_grid[p[3]]);
        u[1] = _mm_setr_epi32(iq3xxs_grid[p[4]], iq3xxs_grid[p[5]], iq3xxs_grid[p[6]], iq3xxs_grid[p[7]]);
        g[0] = _mm_or_si128(_mm_set_epi64x(kSignBytes7.v[a >> 7 & 127], kSignBytes7.v[a & 127]), one);
        g[1] = _mm_or_si128(_mm_set_epi64x(kSignBytes7.v[a >> 21 & 127], kSignBytes7.v[a >> 14 & 127]), one);
        sc[0] = sc[1] = _mm_load_si128((const __m128i*)kOdd16.v[a >> 28]);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        float db;
        uint32_t a = aux(b, c, db);
        const uint8_t* p = b.qs + 8 * c;
        __m256i g = _mm256_setr_epi32(iq3xxs_grid[p[0]], iq3xxs_grid[p[1]], iq3xxs_grid[p[2]], iq3xxs_grid[p[3]], iq3xxs_grid[p[4]],
                                      iq3xxs_grid[p[5]], iq3xxs_grid[p[6]], iq3xxs_grid[p[7]]);
        __m256i x = _mm256_set_epi64x(kSignBytes7.v[a >> 21 & 127], kSignBytes7.v[a >> 14 & 127], kSignBytes7.v[a >> 7 & 127],
                                      kSignBytes7.v[a & 127]);
        q = _mm256_sub_epi8(_mm256_xor_si256(g, x), x);
        s = _mm256_set1_ps(db);
    }

    // gemm.h mk_i8b (AVX2): as dec128u
    static FB_INLINE void dec256u(const B& b, int c, __m256i& u, __m256i& g, __m256i& sc) {
        uint32_t a;
        memcpy(&a, b.qs + 64 + 4 * c, 4);
        const uint8_t* p = b.qs + 8 * c;
        u = _mm256_setr_epi32(iq3xxs_grid[p[0]], iq3xxs_grid[p[1]], iq3xxs_grid[p[2]], iq3xxs_grid[p[3]], iq3xxs_grid[p[4]],
                              iq3xxs_grid[p[5]], iq3xxs_grid[p[6]], iq3xxs_grid[p[7]]);
        g = _mm256_or_si256(_mm256_set_epi64x(kSignBytes7.v[a >> 21 & 127], kSignBytes7.v[a >> 14 & 127], kSignBytes7.v[a >> 7 & 127],
                                              kSignBytes7.v[a & 127]),
                            _mm256_set1_epi8(1));
        sc = _mm256_broadcastsi128_si256(_mm_load_si128((const __m128i*)kOdd16.v[a >> 28]));
    }
#endif
};

}
