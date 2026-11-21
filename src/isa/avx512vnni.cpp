#define FB_ISA FB_AVX512VNNI
#define FB_NS isa_avx512vnni
#include "../gemm.h"

int fb::reg_avx512vnni(fb::Kernel* ks) {
    return isa_avx512vnni::reg_generic<false, true, true>(ks, ISA_AVX512VNNI, F_SSE42 | F_AVX2 | F_AVX512 | F_AVX512VNNI);
}
