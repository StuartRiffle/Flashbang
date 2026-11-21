#pragma once
#include "../simd.h"

namespace FB_NS {

struct F16 {
    static constexpr Type id = T_F16;
    static constexpr bool kInt = false;

    static void gen(uint8_t* row, int K, Rng& r) {
        uint16_t* x = (uint16_t*)row;
        for (int i = 0; i < K; i++)
            x[i] = to_f16(r.gauss() * 0.05f);
    }

    static void decf_ref(const uint8_t* row, int k, float* o) {
        const uint16_t* p = (const uint16_t*)row + k;
        for (int i = 0; i < 32; i++)
            o[i] = f16(p[i]);
    }

    static void quant_ref(const float* x, uint8_t* dst, int n) {
        uint16_t* d = (uint16_t*)dst;
        for (int i = 0; i < n; i++)
            d[i] = to_f16(x[i]);
    }

#if FB_ISA == FB_SSE42
    // no F16C: rebias normals, scale subnormals; inf/nan not handled
    static FB_INLINE __m128 h2f(__m128i h) {
        __m128i x = _mm_cvtepu16_epi32(h);
        __m128i sign = _mm_slli_epi32(_mm_and_si128(x, _mm_set1_epi32(0x8000)), 16);
        __m128i em = _mm_and_si128(x, _mm_set1_epi32(0x7fff));
        __m128 norm = _mm_castsi128_ps(_mm_add_epi32(_mm_slli_epi32(em, 13), _mm_set1_epi32(112 << 23)));
        __m128 sub = _mm_mul_ps(_mm_cvtepi32_ps(em), _mm_set1_ps(1.0f / 16777216.0f));
        __m128 r = _mm_blendv_ps(norm, sub, _mm_castsi128_ps(_mm_cmplt_epi32(em, _mm_set1_epi32(0x400))));
        return _mm_or_ps(r, _mm_castsi128_ps(sign));
    }

    static FB_INLINE void decf128(const uint8_t* row, int k, __m128* o) {
        const uint8_t* p = row + 2 * (size_t)k;
        for (int v = 0; v < 8; v++)
            o[v] = h2f(_mm_loadl_epi64((const __m128i*)(p + 8 * v)));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void decf256(const uint8_t* row, int k, __m256* o) {
        const uint8_t* p = row + 2 * (size_t)k;
        for (int v = 0; v < 4; v++)
            o[v] = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(p + 16 * v)));
    }

    static void quant256(const float* x, uint8_t* dst, int n) {
        for (int i = 0; i < n; i += 8)
            _mm_storeu_si128((__m128i*)(dst + 2 * i), _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT));
    }
#endif
#if FB_ISA >= FB_AVX512
    static FB_INLINE void decf512(const uint8_t* row, int k, __m512* o) {
        const uint8_t* p = row + 2 * (size_t)k;
        o[0] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)p));
        o[1] = _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(p + 32)));
    }
#endif
};

}
