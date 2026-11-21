#pragma once
#include "../simd.h"

namespace fb {

struct blk_iq4_xs {
    uint16_t d, scales_h;   // super-block scale (f16); the 2 high bits of each 6-bit scale
    uint8_t scales_l[4];    // their low 4 bits
    uint8_t qs[128];        // 4-bit indices into kValuesIQ4NL
};
static_assert(sizeof(blk_iq4_xs) == 136);

}

namespace FB_NS {

// 256 elements, 8 groups of 32 with 6-bit scales (low nibble in scales_l, 2 high bits in scales_h),
// x = d * (ls - 32) * kValuesIQ4NL[nibble], group c uses qs[16c..16c+15] with Q4_0 nibble layout
struct IQ4_XS {
    using B = blk_iq4_xs;
    static constexpr Type id = T_IQ4_XS;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static FB_INLINE float scale(const B& b, int c) {
        int ls = (b.scales_l[c / 2] >> 4 * (c % 2) & 15) | (b.scales_h >> 2 * c & 3) << 4;
        return f16(b.d) * (float)(ls - 32);
    }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++)
            b->d = to_f16(r.range(1.5e-5f, 3e-5f));
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const uint8_t* p = b.qs + 16 * c;
        for (int j = 0; j < 16; j++) {
            q[j] = kValuesIQ4NL[p[j] & 15];
            q[j + 16] = kValuesIQ4NL[p[j] >> 4];
        }

        for (int l = 0; l < 8; l++)
            s[l] = scale(b, c);
    }

    // the float of a block that its integer sub-block scales multiply (gemm.h mk_i8b)
    static FB_INLINE float dsb(const B& b) { return f16(b.d); }
#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const __m128i t = _mm_loadu_si128((const __m128i*)kValuesIQ4NL);
        nibbles16x2(b.qs + 16 * c, q);
        q[0] = _mm_shuffle_epi8(t, q[0]);
        q[1] = _mm_shuffle_epi8(t, q[1]);
        s[0] = s[1] = _mm_set1_ps(scale(b, c));
    }

    // gemm.h mk_i8b: |q|, q as its signs (never 0), the integer scale ls - 32 (x = dsb * that * q)
    static FB_INLINE void dec128u(const B& b, int c, __m128i* u, __m128i* g, __m128i* sc) {   // group c of 32
        const __m128i t = _mm_loadu_si128((const __m128i*)kValuesIQ4NL);
        nibbles16x2(b.qs + 16 * c, g);
        g[0] = _mm_shuffle_epi8(t, g[0]);
        g[1] = _mm_shuffle_epi8(t, g[1]);
        u[0] = _mm_abs_epi8(g[0]);
        u[1] = _mm_abs_epi8(g[1]);
        sc[0] = sc[1] = _mm_load_si128((const __m128i*)kLs32.v[(b.scales_l[c / 2] >> 4 * (c % 2) & 15) | (b.scales_h >> 2 * c & 3) << 4]);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        int c = k % QK / 32;
        const __m256i t = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kValuesIQ4NL));
        q = _mm256_shuffle_epi8(t, nibbles32(b.qs + 16 * c));
        s = _mm256_set1_ps(scale(b, c));
    }

    // gemm.h mk_i8b (AVX2): as dec128u
    static FB_INLINE void dec256u(const B& b, int c, __m256i& u, __m256i& g, __m256i& sc) {
        const __m256i t = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*)kValuesIQ4NL));
        g = _mm256_shuffle_epi8(t, nibbles32(b.qs + 16 * c));
        u = _mm256_abs_epi8(g);
        sc = _mm256_broadcastsi128_si256(
            _mm_load_si128((const __m128i*)kLs32.v[(b.scales_l[c / 2] >> 4 * (c % 2) & 15) | (b.scales_h >> 2 * c & 3) << 4]));
    }
#endif
};

}
