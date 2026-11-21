#pragma once
#include "../simd.h"

// OCP FP8 E4M3: s.eeee.mmm, bias 7, no infinities, 0x7f/0xff are NaN (not generated)

namespace FB_NS {

struct E4M3 {
    static constexpr Type id = T_E4M3;
    static constexpr bool kInt = false;

    static void gen(uint8_t* row, int K, Rng& r) {
        for (int i = 0; i < K; i++)
            row[i] = (uint8_t)((r.next() & 0x87) | r.below(5) << 3);
    }

    static void decf_ref(const uint8_t* row, int k, float* o) {
        for (int i = 0; i < 32; i++)
            o[i] = e4m3(row[k + i]);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE __m128 cvt4(__m128i b) {
        __m128i x = _mm_cvtepu8_epi32(b);
        __m128i sign = _mm_slli_epi32(_mm_and_si128(x, _mm_set1_epi32(0x80)), 24);
        __m128i ax = _mm_and_si128(x, _mm_set1_epi32(0x7f));
        __m128 norm = _mm_castsi128_ps(_mm_add_epi32(_mm_slli_epi32(ax, 20), _mm_set1_epi32(120 << 23)));
        __m128 sub = _mm_mul_ps(_mm_cvtepi32_ps(ax), _mm_set1_ps(1.0f / 512));
        __m128 r = _mm_blendv_ps(norm, sub, _mm_castsi128_ps(_mm_cmplt_epi32(ax, _mm_set1_epi32(8))));
        return _mm_or_ps(r, _mm_castsi128_ps(sign));
    }

    static FB_INLINE void decf128(const uint8_t* row, int k, __m128* o) {
        for (int v = 0; v < 8; v++)
            o[v] = cvt4(_mm_cvtsi32_si128(*(const int*)(row + k + 4 * v)));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE __m256 cvt8(__m128i b) {
        __m256i x = _mm256_cvtepu8_epi32(b);
        __m256i sign = _mm256_slli_epi32(_mm256_and_si256(x, _mm256_set1_epi32(0x80)), 24);
        __m256i ax = _mm256_and_si256(x, _mm256_set1_epi32(0x7f));
        __m256 norm = _mm256_castsi256_ps(_mm256_add_epi32(_mm256_slli_epi32(ax, 20), _mm256_set1_epi32(120 << 23)));
        __m256 sub = _mm256_mul_ps(_mm256_cvtepi32_ps(ax), _mm256_set1_ps(1.0f / 512));
        __m256 r = _mm256_blendv_ps(norm, sub, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(8), ax)));
        return _mm256_or_ps(r, _mm256_castsi256_ps(sign));
    }

    static FB_INLINE void decf256(const uint8_t* row, int k, __m256* o) {
        for (int v = 0; v < 4; v++)
            o[v] = cvt8(_mm_loadl_epi64((const __m128i*)(row + k + 8 * v)));
    }
#endif
#if FB_ISA >= FB_AVX512
    static FB_INLINE __m512 cvt16(__m128i b) {
        __m512i x = _mm512_cvtepu8_epi32(b);
        __m512i sign = _mm512_slli_epi32(_mm512_and_si512(x, _mm512_set1_epi32(0x80)), 24);
        __m512i ax = _mm512_and_si512(x, _mm512_set1_epi32(0x7f));
        __m512 norm = _mm512_castsi512_ps(_mm512_add_epi32(_mm512_slli_epi32(ax, 20), _mm512_set1_epi32(120 << 23)));
        __m512 sub = _mm512_mul_ps(_mm512_cvtepi32_ps(ax), _mm512_set1_ps(1.0f / 512));
        __m512 r = _mm512_mask_blend_ps(_mm512_cmplt_epi32_mask(ax, _mm512_set1_epi32(8)), norm, sub);
        return _mm512_or_ps(r, _mm512_castsi512_ps(sign));
    }

    static FB_INLINE void decf512(const uint8_t* row, int k, __m512* o) {
        o[0] = cvt16(_mm_loadu_si128((const __m128i*)(row + k)));
        o[1] = cvt16(_mm_loadu_si128((const __m128i*)(row + k + 16)));
    }
#endif
};

}
