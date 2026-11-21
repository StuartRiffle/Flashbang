#define FB_ISA FB_AVXVNNI
#define FB_NS isa_avxvnni
#include "../gemm.h"

int fb::reg_avxvnni(fb::Kernel* ks) {
    return isa_avxvnni::reg_generic<false, true, false>(ks, ISA_AVXVNNI, F_SSE42 | F_AVX2 | F_AVXVNNI);
}
