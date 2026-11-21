#pragma once
#include "../simd.h"

namespace FB_NS {

struct BF16 {
    static constexpr Type id = T_BF16;
    static constexpr bool kInt = false;

    static void gen(uint8_t* row, int K, Rng& r) {
        uint16_t* x = (uint16_t*)row;
        for (int i = 0; i < K; i++)
            x[i] = to_bf16(r.gauss() * 0.05f);
    }

    static void decf_ref(const uint8_t* row, int k, float* o) {
        const uint16_t* p = (const uint16_t*)row + k;
        for (int i = 0; i < 32; i++)
            o[i] = bf16(p[i]);
    }

    static void quant_ref(const float* x, uint8_t* dst, int n) {
        uint16_t* d = (uint16_t*)dst;
        for (int i = 0; i < n; i++)
            d[i] = to_bf16(x[i]);
    }

#if FB_ISA == FB_SSE42
    static FB_INLINE void decf128(const uint8_t* row, int k, __m128* o) {
        const uint8_t* p = row + 2 * (size_t)k;
        for (int v = 0; v < 8; v++)
            o[v] = _mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(_mm_loadl_epi64((const __m128i*)(p + 8 * v))), 16));
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void decf256(const uint8_t* row, int k, __m256* o) {
        const uint8_t* p = row + 2 * (size_t)k;
        for (int v = 0; v < 4; v++)
            o[v] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(p + 16 * v))), 16));
    }

    static FB_INLINE __m256i rne(__m256 x) {
        __m256i u = _mm256_castps_si256(x);
        __m256i odd = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
        return _mm256_srli_epi32(_mm256_add_epi32(u, _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff))), 16);
    }

    static void quant256(const float* x, uint8_t* dst, int n) {
        for (int i = 0; i < n; i += 16) {
            __m256i p = _mm256_packus_epi32(rne(_mm256_loadu_ps(x + i)), rne(_mm256_loadu_ps(x + i + 8)));
            _mm256_storeu_si256((__m256i*)(dst + 2 * i), _mm256_permute4x64_epi64(p, 0xd8));
        }
    }
#endif
#if FB_ISA >= FB_AVX512
    static FB_INLINE void decf512(const uint8_t* row, int k, __m512* o) {
        const uint8_t* p = row + 2 * (size_t)k;
        o[0] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
        o[1] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(p + 32))), 16));
    }
#endif
};

}
