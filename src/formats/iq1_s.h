#pragma once
#include "../simd.h"
#include "iq_grids.h"

namespace fb {

struct blk_iq1_s {
    uint16_t d;       // super-block scale (f16)
    uint8_t qs[32];   // low 8 bits of the grid indices
    uint16_t qh[8];   // per group of 32: 4 x 3 high index bits, 3-bit scale, delta sign
};
static_assert(sizeof(blk_iq1_s) == 50);

}

namespace FB_NS {

// group of 32 c: 4 x 11-bit indices (qs[4c+l] + 3 bits of qh[c]) into a {-1,0,1} grid,
// scale d * (2 * (qh>>12 & 7) + 1), offset +-1/8 from bit 15: x = dl * (grid + delta).
// Stored here as q = 8 * grid + sign(delta), s = dl / 8 (exact, no offset term).
struct IQ1_S {
    using B = blk_iq1_s;
    static constexpr Type id = T_IQ1_S;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }
    static FB_INLINE uint64_t grid(const B& b, int c, int l) { return iq1s_grid[b.qs[4 * c + l] | (b.qh[c] >> 3 * l & 7) << 8]; }
    static FB_INLINE float scale(const B& b, int c) { return f16(b.d) * (float)(2 * (b.qh[c] >> 12 & 7) + 1) * 0.125f; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(0.004f, 0.008f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32, ds = b.qh[c] & 0x8000 ? -1 : 1;
        for (int l = 0; l < 4; l++) {
            uint64_t g = grid(b, c, l);
            for (int j = 0; j < 8; j++)
                q[8 * l + j] = (int8_t)(8 * (int8_t)(g >> 8 * j & 255) + ds);
        }

        for (int l = 0; l < 8; l++)
            s[l] = scale(b, c);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const __m128i eight = _mm_set1_epi8(8), ds = _mm_set1_epi8(b.qh[c] & 0x8000 ? -1 : 1);
        q[0] = _mm_add_epi8(_mm_sign_epi8(eight, _mm_set_epi64x(grid(b, c, 1), grid(b, c, 0))), ds);
        q[1] = _mm_add_epi8(_mm_sign_epi8(eight, _mm_set_epi64x(grid(b, c, 3), grid(b, c, 2))), ds);
        s[0] = s[1] = _mm_set1_ps(scale(b, c));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        __m256i g = _mm256_set_epi64x(grid(b, c, 3), grid(b, c, 2), grid(b, c, 1), grid(b, c, 0));
        q = _mm256_add_epi8(_mm256_sign_epi8(_mm256_set1_epi8(8), g), _mm256_set1_epi8(b.qh[c] & 0x8000 ? -1 : 1));
        s = _mm256_set1_ps(scale(b, c));
    }
#endif
};

}
