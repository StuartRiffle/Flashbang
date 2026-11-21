#define FB_ISA FB_AVX512
#define FB_NS isa_avx512
#include "../gemm.h"

int fb::reg_avx512(fb::Kernel* ks) {
    return isa_avx512::reg_generic<true, true, false>(ks, ISA_AVX512, F_SSE42 | F_AVX2 | F_AVX512);
}
