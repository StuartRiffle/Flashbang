#pragma once
#include "../simd.h"
#include "iq_grids.h"

namespace fb {

struct blk_iq1_m {
    uint8_t qs[32];      // low 8 bits of the grid indices
    uint8_t qh[16];      // 3 high index bits and a delta sign per 8
    uint8_t scales[8];   // 3-bit scales per 16; the f16 super-block scale in the top nibbles
};
static_assert(sizeof(blk_iq1_m) == 56);

}

namespace FB_NS {

// no stored d: the fp16 super scale is spread over the top nibbles of the 4 u16 scale words.
// group of 32 c: 4 x 11-bit indices (qs[4c+l] + 3 bits of qh[2c + l/2]), per-8 delta sign (bit 3/7 of qh),
// 3-bit scales per 16: x = d * (2 sc + 1) * (grid +- 1/8). Stored as q = 8 * grid +- 1, s = d * (2 sc + 1) / 8.
struct IQ1_M {
    using B = blk_iq1_m;
    static constexpr Type id = T_IQ1_M;
    static constexpr int QK = 256, G = 16;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static FB_INLINE uint64_t grid(const B& b, int c, int l) {
        return iq1s_grid[b.qs[4 * c + l] | (b.qh[2 * c + l / 2] >> 4 * (l & 1) & 7) << 8];
    }

    static FB_INLINE int dsign(const B& b, int c, int l) { return b.qh[2 * c + l / 2] & (8 << 4 * (l & 1)) ? -1 : 1; }

    static FB_INLINE void scales(const B& b, int c, float& d0, float& d1) {
        uint16_t sc[4];
        memcpy(sc, b.scales, 8);
        float d = f16((uint16_t)((sc[0] >> 12) | (sc[1] >> 8 & 0xf0) | (sc[2] >> 4 & 0xf00) | (sc[3] & 0xf000))) * 0.125f;
        int v = sc[c / 2] >> 6 * (c % 2);
        d0 = d * (float)(2 * (v & 7) + 1);
        d1 = d * (float)(2 * (v >> 3 & 7) + 1);
    }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++) {
            uint16_t sc[4], hd = to_f16(r.range(0.004f, 0.008f));
            memcpy(sc, b->scales, 8);
            for (int i = 0; i < 4; i++)
                sc[i] = (uint16_t)((sc[i] & 0x0fff) | (hd >> 4 * i & 15) << 12);
            memcpy(b->scales, sc, 8);
        }
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        for (int l = 0; l < 4; l++) {
            uint64_t g = grid(b, c, l);
            int ds = dsign(b, c, l);
            for (int j = 0; j < 8; j++)
                q[8 * l + j] = (int8_t)(8 * (int8_t)(g >> 8 * j & 255) + ds);
        }

        float d0, d1;
        scales(b, c, d0, d1);
        for (int l = 0; l < 8; l++)
            s[l] = l < 4 ? d0 : d1;
    }

    static FB_INLINE int64_t dbytes(const B& b, int c, int l) { return dsign(b, c, l) < 0 ? -1ll : 0x0101010101010101ll; }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const __m128i eight = _mm_set1_epi8(8);
        q[0] = _mm_add_epi8(_mm_sign_epi8(eight, _mm_set_epi64x(grid(b, c, 1), grid(b, c, 0))),
                            _mm_set_epi64x(dbytes(b, c, 1), dbytes(b, c, 0)));
        q[1] = _mm_add_epi8(_mm_sign_epi8(eight, _mm_set_epi64x(grid(b, c, 3), grid(b, c, 2))),
                            _mm_set_epi64x(dbytes(b, c, 3), dbytes(b, c, 2)));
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
        __m256i g = _mm256_set_epi64x(grid(b, c, 3), grid(b, c, 2), grid(b, c, 1), grid(b, c, 0));
        __m256i ds = _mm256_set_epi64x(dbytes(b, c, 3), dbytes(b, c, 2), dbytes(b, c, 1), dbytes(b, c, 0));
        q = _mm256_add_epi8(_mm256_sign_epi8(_mm256_set1_epi8(8), g), ds);
        float d0, d1;
        scales(b, c, d0, d1);
        s = bcast2(d0, d1);
    }
#endif
};

}
