#pragma once
#include <string>
#include "common.h"
#ifdef _MSC_VER
#include <intrin.h>
inline uint64_t fb_xgetbv0() {
    return _xgetbv(0);
}
#else
#include <cpuid.h>
#include <sys/syscall.h>
#include <unistd.h>
inline uint64_t fb_xgetbv0() {
    unsigned a, d;
    __asm__("xgetbv" : "=a"(a), "=d"(d) : "c"(0));
    return (uint64_t)d << 32 | a;
}
#endif

// Linux traps the first AMX tile use unless the process asked for the tile data state (ARCH_REQ_XCOMP_PERM)
inline bool fb_amx_perm() {
#ifdef __linux__
    return syscall(SYS_arch_prctl, 0x1023, 18) == 0;
#else
    return true;
#endif
}

namespace fb {

struct CpuInfo {
    string brand;
    uint32_t feats = 0;                           // the kernel tiers it runs (F_*)
    bool fma = false, f16c = false;               // part of the AVX2 tier
    bool avx512_fp16 = false, amx_fp16 = false;   // detected; no kernel uses them
};

inline CpuInfo detect_cpu() {
    CpuInfo ci;
    int r[4];
    __cpuidex(r, 0x80000000, 0);
    if ((unsigned)r[0] >= 0x80000004) {
        char b[49] = {};
        for (int i = 0; i < 3; i++)
            __cpuidex((int*)(b + 16 * i), 0x80000002 + i, 0);
        ci.brand = b;
        while (!ci.brand.empty() && ci.brand.back() == ' ')
            ci.brand.pop_back();
    }

    __cpuidex(r, 0, 0);
    int maxleaf = r[0];
    __cpuidex(r, 1, 0);
    uint32_t ecx1 = r[2];
    bool ssse3 = ecx1 >> 9 & 1, sse41 = ecx1 >> 19 & 1, sse42 = ecx1 >> 20 & 1, popcnt = ecx1 >> 23 & 1;
    bool osxsave = ecx1 >> 27 & 1, avx = ecx1 >> 28 & 1;
    ci.fma = ecx1 >> 12 & 1;
    ci.f16c = ecx1 >> 29 & 1;
    uint64_t xcr0 = osxsave ? fb_xgetbv0() : 0;
    bool os_avx = (xcr0 & 6) == 6, os_avx512 = (xcr0 & 0xe6) == 0xe6, os_amx = (xcr0 & 0x60000) == 0x60000;
    uint32_t ebx7 = 0, ecx7 = 0, edx7 = 0, eax71 = 0;
    if (maxleaf >= 7) {
        __cpuidex(r, 7, 0);
        ebx7 = r[1];
        ecx7 = r[2];
        edx7 = r[3];
        __cpuidex(r, 7, 1);
        eax71 = r[0];
    }

    bool avx2 = ebx7 >> 5 & 1, bmi2 = ebx7 >> 8 & 1;
    bool avx512 = (ebx7 >> 16 & 1) && (ebx7 >> 17 & 1) && (ebx7 >> 30 & 1) && (ebx7 >> 31 & 1);   // F DQ BW VL
    bool avx512vnni = ecx7 >> 11 & 1, avxvnni = eax71 >> 4 & 1, avx512bf16 = eax71 >> 5 & 1;
    bool amx_bf16 = edx7 >> 22 & 1, amx_tile = edx7 >> 24 & 1, amx_int8 = edx7 >> 25 & 1;
    ci.avx512_fp16 = edx7 >> 23 & 1;
    ci.amx_fp16 = eax71 >> 21 & 1;

    if (ssse3 && sse41 && sse42 && popcnt)
        ci.feats |= F_SSE42;
    if (os_avx && avx && avx2 && ci.fma && ci.f16c && bmi2)
        ci.feats |= F_AVX2;
    if ((ci.feats & F_AVX2) && avxvnni)
        ci.feats |= F_AVXVNNI;
    if ((ci.feats & F_AVX2) && os_avx512 && avx512)
        ci.feats |= F_AVX512;
    if ((ci.feats & F_AVX512) && avx512vnni)
        ci.feats |= F_AVX512VNNI;
    if ((ci.feats & F_AVX512) && avx512bf16)
        ci.feats |= F_AVX512BF16;
    if ((ci.feats & F_AVX512) && os_amx && amx_tile && amx_int8 && amx_bf16 && fb_amx_perm())
        ci.feats |= F_AMX;
    return ci;
}

inline string feat_string(uint32_t f) {
    static const char* names[] = { "sse4.2", "avx2", "avx-vnni", "avx512", "avx512-vnni", "avx512-bf16", "amx" };
    string s;
    for (int i = 0; i < 7; i++)
        if (f >> i & 1)
            s += (s.empty() ? "" : " ") + string(names[i]);
    return s.empty() ? "(none)" : s;
}

}
