#pragma once
#include "f32.h"
#include "f16.h"
#include "bf16.h"
#include "e4m3.h"
#include "q1_0.h"
#include "q2_0.h"
#include "q4_0.h"
#include "q4_1.h"
#include "q5_0.h"
#include "q5_1.h"
#include "q8_0.h"
#include "q8_1.h"
#include "q8_k.h"
#include "mxfp4.h"
#include "nvfp4.h"
#include "q2_k.h"
#include "q3_k.h"
#include "q4_k.h"
#include "q5_k.h"
#include "q6_k.h"
#include "tq1_0.h"
#include "tq2_0.h"
#include "iq1_s.h"
#include "iq1_m.h"
#include "iq2_xxs.h"
#include "iq2_xs.h"
#include "iq2_s.h"
#include "iq3_xxs.h"
#include "iq3_s.h"
#include "iq4_nl.h"
#include "iq4_xs.h"

// Each format is a struct: B its block, id its Type, QK elements per block, G elements per scale group; kInt
// (decodes to int8 quants with per-group scales s and offsets m, x = q * s + m), kSigned (q may be negative), kMin
// (it has offsets); blk(row, k) the block of element k. gen(row, K, rng) fills a row with random valid blocks;
// dec_ref (scalar) and dec128 / dec256 (SSE4.2 / AVX2) decode 32 elements to int8 and scales, decf_* to floats; the
// activation formats also quantize (quant_ref, quant256). Some have decoders for gemm.h's direct paths: dec128u /
// dec256u (|q|, signs, integer sub-block scales), dec128c / dec256c (unsigned codes).
namespace FB_NS {

using WeightTypes = TL<F32, F16, BF16, E4M3, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, MXFP4, NVFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, TQ1_0,
                       TQ2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS>;
using FloatActs = TL<F32, F16, BF16>;
using IntActs = TL<Q8_0, Q8_1, Q8_K>;
using OutTypes = TL<F32, F16, BF16, Q8_0, Q8_1, Q8_K>;
using AllTypes = TL<F32, F16, BF16, E4M3, Q1_0, Q2_0, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q8_1, MXFP4, NVFP4, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_K,
                    TQ1_0, TQ2_0, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS>;

// call f.template operator()<T>() for the format struct with id t
template <class F> FB_INLINE void with_type(Type t, F&& f) {
    for_each(AllTypes{}, [&]<class T>() {
        if (T::id == t)
            f.template operator()<T>();
    });
}

}
