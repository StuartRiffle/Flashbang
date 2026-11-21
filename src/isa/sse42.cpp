#define FB_ISA FB_SSE42
#define FB_NS isa_sse42
#include "../gemm.h"

int fb::reg_sse42(fb::Kernel* ks) {
    return isa_sse42::reg_generic<true, true, false>(ks, ISA_SSE42, F_SSE42);
}
