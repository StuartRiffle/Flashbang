#pragma once
#include "../simd.h"

namespace FB_NS {

struct F32 {
    static constexpr Type id = T_F32;
    static constexpr bool kInt = false;

    static void gen(uint8_t* row, int K, Rng& r) {
        float* x = (float*)row;
        for (int i = 0; i < K; i++)
            x[i] = r.gauss() * 0.05f;
    }

    static FB_INLINE void decf_ref(const uint8_t* row, int k, float* o) { memcpy(o, row + 4 * (size_t)k, 128); }
    static void quant_ref(const float* x, uint8_t* dst, int n) { memcpy(dst, x, 4 * (size_t)n); }

#if FB_ISA == FB_SSE42
    static FB_INLINE void decf128(const uint8_t* row, int k, __m128* o) {
        const float* p = (const float*)row + k;
        for (int v = 0; v < 8; v++)
            o[v] = _mm_loadu_ps(p + 4 * v);
    }
#endif
#if FB_ISA >= FB_AVX2
    static FB_INLINE void decf256(const uint8_t* row, int k, __m256* o) {
        const float* p = (const float*)row + k;
        for (int v = 0; v < 4; v++)
            o[v] = _mm256_loadu_ps(p + 8 * v);
    }

    static void quant256(const float* x, uint8_t* dst, int n) { memcpy(dst, x, 4 * (size_t)n); }
#endif
#if FB_ISA >= FB_AVX512
    static FB_INLINE void decf512(const uint8_t* row, int k, __m512* o) {
        const float* p = (const float*)row + k;
        o[0] = _mm512_loadu_ps(p);
        o[1] = _mm512_loadu_ps(p + 16);
    }
#endif
};

}
