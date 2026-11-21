#define FB_ISA FB_AVX2
#define FB_NS isa_avx2
#include "../gemm.h"

int fb::reg_avx2(fb::Kernel* ks) {
    return isa_avx2::reg_generic<true, true, false>(ks, ISA_AVX2, F_SSE42 | F_AVX2);
}
