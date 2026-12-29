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

// 8 * grid + delta + 9 (0 .. 18) of 8 elements by the 11-bit grid index and, above it, the delta's sign
struct Iq1Codes {
    alignas(64) uint64_t v[4096];
};
inline constexpr Iq1Codes make_iq1_codes() {
    Iq1Codes t{};
    for (int i = 0; i < 4096; i++)
        for (int j = 0; j < 8; j++)
            t.v[i] |= (uint64_t)(8 * (int8_t)(iq1s_grid[i & 2047] >> 8 * j & 255) + (i & 2048 ? -1 : 1) + 9) << 8 * j;
    return t;
}
inline constexpr auto kIq1Codes = make_iq1_codes();

// vpshufb patterns: word 2 i of a lane into every word of the low lane, word 2 i + 1 into the high one's
struct WordPairs {
    alignas(32) uint8_t v[4][32];
};
inline constexpr WordPairs make_word_pairs() {
    WordPairs t{};
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < 32; k++)
            t.v[i][k] = (uint8_t)(4 * i + k / 16 * 2 + k % 2);
    return t;
}
inline constexpr auto kWordPairs = make_word_pairs();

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

    // the float of a block that its integer sub-block scales multiply (gemm.h mk_i8b)
    static FB_INLINE float dsb(const B& b) {
        uint16_t sc[4];
        memcpy(sc, b.scales, 8);
        return f16((uint16_t)((sc[0] >> 12) | (sc[1] >> 8 & 0xf0) | (sc[2] >> 4 & 0xf00) | (sc[3] & 0xf000))) * 0.125f;
    }

    static FB_INLINE void scales(const B& b, int c, float& d0, float& d1) {
        uint16_t sc[4];
        memcpy(sc, b.scales, 8);
        float d = dsb(b);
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

    // gemm.h mk_i8b (AVX2): a block's 32 indices into kIq1Codes and integer scales 2 sc + 1, for its groups
    struct Open {
        alignas(16) uint16_t at[32];
        __m256i sc[2];   // of the first and the last 8 groups of 16, in both lanes
        __m256i bias;    // 9 times the 16 scales
    };

    static FB_INLINE void open(const B& b, Open& o) {
        const __m128i low = _mm_set1_epi8(15);
        for (int i = 0; i < 2; i++) {
            const __m128i q = _mm_loadu_si128((const __m128i*)(b.qs + 16 * i)), h = _mm_loadl_epi64((const __m128i*)(b.qh + 8 * i));
            const __m128i n = _mm_unpacklo_epi8(_mm_and_si128(h, low), _mm_and_si128(_mm_srli_epi16(h, 4), low));
            _mm_store_si128((__m128i*)(o.at + 16 * i), _mm_unpacklo_epi8(q, n));
            _mm_store_si128((__m128i*)(o.at + 16 * i + 8), _mm_unpackhi_epi8(q, n));
        }

        const __m256i w = _mm256_shuffle_epi8(_mm256_broadcastq_epi64(_mm_loadl_epi64((const __m128i*)b.scales)),
                                              _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 4, 5, 4, 5, 4, 5, 4, 5,
                                                               6, 7, 6, 7, 6, 7, 6, 7));
        const __m256i v = _mm256_srli_epi16(_mm256_mullo_epi16(w, _mm256_set1_epi64x(0x0010008004002000)), 13);
        const __m256i s = _mm256_add_epi16(_mm256_add_epi16(v, v), _mm256_set1_epi16(1));
        o.sc[0] = _mm256_permute4x64_epi64(s, 0x44);
        o.sc[1] = _mm256_permute4x64_epi64(s, 0xee);
        o.bias = _mm256_add_epi16(_mm256_slli_epi16(s, 3), s);
    }

    // group c of 32: q + 9 (unsigned, so no signs; bias256 takes the 9s off again) and its scales (x = dsb * that * q)
    static FB_INLINE void dec256u(const Open& o, int c, __m256i& u, __m256i& sc) {
        const uint16_t* p = o.at + 4 * c;
        u = _mm256_set_epi64x(kIq1Codes.v[p[3]], kIq1Codes.v[p[2]], kIq1Codes.v[p[1]], kIq1Codes.v[p[0]]);
        sc = _mm256_shuffle_epi8(o.sc[c / 4], _mm256_load_si256((const __m256i*)kWordPairs.v[c % 4]));
    }

    // 9 * sum(scale * a) of a block, from the activations' 16 group sums (Q8_K bsums)
    static FB_INLINE __m256i bias256(const Open& o, const int16_t* bsums) {
        return _mm256_madd_epi16(o.bias, _mm256_loadu_si256((const __m256i*)bsums));
    }
#endif
};

}
