#pragma once
#include "q8_0.h"

namespace fb {

struct blk_q8_K {
    float d;             // scale (f32)
    int8_t qs[256];      // 8-bit quants
    int16_t bsums[16];   // the sum of each 16 quants
};
static_assert(sizeof(blk_q8_K) == 292);

}

namespace FB_NS {

// activation-side super-block format: fp32 scale, bsums = sums of 16 quants
struct Q8_K {
    using B = blk_q8_K;
    static constexpr Type id = T_Q8_K;
    static constexpr int QK = 256, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        memcpy(q, b.qs + k % QK, 32);
        for (int l = 0; l < 8; l++)
            s[l] = b.d;
    }

    static void sums(B* b) {
        for (int j = 0; j < 16; j++) {
            int s = 0;
            for (int i = 0; i < 16; i++)
                s += b->qs[16 * j + i];
            b->bsums[j] = (int16_t)s;
        }
    }

    static void quant_ref(const float* x, uint8_t* dst, int n) {
        for (B* b = (B*)dst; b < (B*)dst + n / QK; b++, x += QK) {
            float amax = 0, mx = 0;
            for (int j = 0; j < QK; j++)
                if (fabsf(x[j]) > amax) {
                    amax = fabsf(x[j]);
                    mx = x[j];
                }
            if (amax == 0) {
                memset(b, 0, sizeof(B));
                continue;
            }

            float is = -127 / mx;
            for (int j = 0; j < QK; j++)
                b->qs[j] = (int8_t)imin(127, nearest(is * x[j]));
            sums(b);
            b->d = 1 / is;
        }
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        q[0] = _mm_loadu_si128((const __m128i*)(b.qs + k % QK));
        q[1] = _mm_loadu_si128((const __m128i*)(b.qs + k % QK + 16));
        s[0] = s[1] = _mm_set1_ps(b.d);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        q = _mm256_loadu_si256((const __m256i*)(b.qs + k % QK));
        s = _mm256_set1_ps(b.d);
    }

    static void quant256(const float* x, uint8_t* dst, int n) {
        for (B* b = (B*)dst; b < (B*)dst + n / QK; b++, x += QK) {
            __m256 vmax = _mm256_set1_ps(-INFINITY), vmin = _mm256_set1_ps(INFINITY);
            for (int j = 0; j < QK; j += 8) {
                __m256 v = _mm256_loadu_ps(x + j);
                vmax = _mm256_max_ps(vmax, v);
                vmin = _mm256_min_ps(vmin, v);
            }

            alignas(32) float a[8], c[8];
            _mm256_store_ps(a, vmax);
            _mm256_store_ps(c, vmin);
            float mx = a[0], mn = c[0];
            for (int i = 1; i < 8; i++) {
                mx = a[i] > mx ? a[i] : mx;
                mn = c[i] < mn ? c[i] : mn;
            }

            float m = -mn > mx ? mn : mx;
            if (m == 0) {
                memset(b, 0, sizeof(B));
                continue;
            }

            float is = -127 / m;
            const __m256i lim = _mm256_set1_epi8(127);
            for (int j = 0; j < QK; j += 32)
                _mm256_storeu_si256((__m256i*)(b->qs + j), _mm256_min_epi8(Q8_0::q32(x + j, is), lim));
            sums(b);
            b->d = 1 / is;
        }
    }
#endif
};

}
