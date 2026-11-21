#define FB_ISA FB_SCALAR
#define FB_NS isa_scalar
#include "../gemm.h"

int fb::reg_scalar(fb::Kernel* ks) {
    return isa_scalar::reg_generic<true, true, false>(ks, ISA_SCALAR, 0);
}
