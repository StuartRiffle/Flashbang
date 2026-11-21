#pragma once
#include "../simd.h"

namespace fb {

struct blk_q8_0 {
    uint16_t d;      // scale (f16)
    int8_t qs[32];   // 8-bit quants
};
static_assert(sizeof(blk_q8_0) == 34);

}

namespace FB_NS {

struct Q8_0 {
    using B = blk_q8_0;
    static constexpr Type id = T_Q8_0;
    static constexpr int QK = 32, G = 32;
    static constexpr bool kInt = true, kSigned = true, kMin = false;
    static FB_INLINE const B& blk(const uint8_t* row, int k) { return ((const B*)row)[k / QK]; }

    static void gen(uint8_t* row, int K, Rng& r) {
        r.fill(row, row_bytes(id, K));
        for (B* b = (B*)row; b < (B*)row + K / QK; b++) {
            b->d = to_f16(r.range(0.0002f, 0.0006f));
            for (int8_t& q : b->qs)
                if (q == -128)
                    q = -127;
        }
    }

    static void dec_ref(const uint8_t* row, int k, int8_t* q, float* s, float*) {
        const B& b = blk(row, k);
        memcpy(q, b.qs, 32);
        for (int l = 0; l < 8; l++)
            s[l] = f16(b.d);
    }

    static void quant_ref(const float* x, uint8_t* dst, int n) {
        for (B* b = (B*)dst; b < (B*)dst + n / QK; b++, x += QK) {
            float amax = 0;
            for (int j = 0; j < QK; j++)
                amax = fmaxf(amax, fabsf(x[j]));
            float d = amax / 127, id = d ? 1 / d : 0;
            b->d = to_f16(d);
            for (int j = 0; j < QK; j++)
                b->qs[j] = (int8_t)nearest(x[j] * id);
        }
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void dec128(const uint8_t* row, int k, __m128i* q, __m128* s, __m128*) {
        const B& b = blk(row, k);
        q[0] = _mm_loadu_si128((const __m128i*)b.qs);
        q[1] = _mm_loadu_si128((const __m128i*)(b.qs + 16));
        s[0] = s[1] = _mm_set1_ps(f16(b.d));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void dec256(const uint8_t* row, int k, __m256i& q, __m256& s, __m256&) {
        const B& b = blk(row, k);
        q = _mm256_loadu_si256((const __m256i*)b.qs);
        s = _mm256_set1_ps(f16(b.d));
    }

    // 32 floats -> 32 int8 with scale 1/id, round half even
    static FB_INLINE __m256i q32(const float* x, float id) {
        __m256 m = _mm256_set1_ps(id);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x), m));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 8), m));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 16), m));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x + 24), m));
        __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        return _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    }

    static FB_INLINE float amax32(const float* x) {
        __m256 sm = _mm256_set1_ps(-0.0f);
        __m256 a = _mm256_max_ps(_mm256_andnot_ps(sm, _mm256_loadu_ps(x)), _mm256_andnot_ps(sm, _mm256_loadu_ps(x + 8)));
        __m256 b = _mm256_max_ps(_mm256_andnot_ps(sm, _mm256_loadu_ps(x + 16)), _mm256_andnot_ps(sm, _mm256_loadu_ps(x + 24)));
        a = _mm256_max_ps(a, b);
        __m128 h = _mm_max_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        h = _mm_max_ps(h, _mm_movehl_ps(h, h));
        h = _mm_max_ss(h, _mm_movehdup_ps(h));
        return _mm_cvtss_f32(h);
    }

    static void quant256(const float* x, uint8_t* dst, int n) {
        for (B* b = (B*)dst; b < (B*)dst + n / QK; b++, x += QK) {
            float d = amax32(x) / 127, id = d ? 1 / d : 0;
            b->d = to_f16(d);
            _mm256_storeu_si256((__m256i*)b->qs, q32(x, id));
        }
    }
#endif
};

}
