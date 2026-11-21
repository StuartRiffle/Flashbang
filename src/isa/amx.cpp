#define FB_ISA FB_AMX
#define FB_NS isa_amx
#include "../amx.h"

int fb::reg_amx(fb::Kernel* ks) {
    return isa_amx::reg_amx_kernels(ks, ISA_AMX, F_SSE42 | F_AVX2 | F_AVX512 | F_AMX);
}
