#pragma once
#include "../simd.h"

namespace fb {

struct blk_q2_K {
    uint8_t scales[16];   // per group of 16: 4-bit scale, 4-bit min << 4
    uint8_t qs[64];       // 2-bit quants
    uint16_t d, dmin;     // super-block scale and min scale (f16)
};
static_assert(sizeof(blk_q2_K) == 84);

}

namespace FB_NS {

// 256 elements, 16 groups of 16: x = d * (sc & 15) * q - dmin * (sc >> 4)
// element e: half h = e/128, j = e%128/32, l = e%32 -> q = qs[32h + l] >> 2j & 3, group e/16
struct Q2_K {
    using B = blk_q2_K;
    static constexpr Type id = T_Q2_K;
    static constexpr int QK = 256, G = 16;
    static constexpr bool kInt = true, kSigned = false, kMin = true;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++) {
            b->d = to_f16(r.range(0.0008f, 0.0015f));
            b->dmin = to_f16(r.range(0.002f, 0.004f));
        }
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float* m) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, j = c % 4;
        float d = f16(b.d), dm = f16(b.dmin);
        for (int l = 0; l < 32; l++)
            q[l] = (int8_t)(b.qs[32 * h + l] >> 2 * j & 3);
        for (int l = 0; l < 8; l++) {
            uint8_t sc = b.scales[2 * c + l / 4];
            s[l] = d * (sc & 15);
            m[l] = -dm * (sc >> 4);
        }
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128* m) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, j = c % 4;
        const __m128i sh = _mm_cvtsi32_si128(2 * j), m3 = _mm_set1_epi8(3);
        q[0] = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(b.qs + 32 * h)), sh), m3);
        q[1] = _mm_and_si128(_mm_srl_epi16(_mm_loadu_si128((const __m128i*)(b.qs + 32 * h + 16)), sh), m3);
        float d = f16(b.d), dm = f16(b.dmin);
        uint8_t s0 = b.scales[2 * c], s1 = b.scales[2 * c + 1];
        s[0] = _mm_set1_ps(d * (s0 & 15));
        s[1] = _mm_set1_ps(d * (s1 & 15));
        m[0] = _mm_set1_ps(-dm * (s0 >> 4));
        m[1] = _mm_set1_ps(-dm * (s1 >> 4));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256& m) {
        const B& b = blk(row, k);
        int c = k % QK / 32, h = c / 4, j = c % 4;
        q = _mm256_and_si256(_mm256_srl_epi16(_mm256_loadu_si256((const __m256i*)(b.qs + 32 * h)), _mm_cvtsi32_si128(2 * j)),
                             _mm256_set1_epi8(3));
        float d = f16(b.d), dm = f16(b.dmin);
        uint8_t s0 = b.scales[2 * c], s1 = b.scales[2 * c + 1];
        s = bcast2(d * (s0 & 15), d * (s1 & 15));
        m = bcast2(-dm * (s0 >> 4), -dm * (s1 >> 4));
    }
#endif
};

}
