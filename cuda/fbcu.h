#pragma once
// CUDA GEMM over GGUF-style weights: C[M x N] (f32) = A[M x K] * W[N x K]^T. C++17 (nvcc 11.2 host side).
// A is f32, quantized on the GPU to int8 for weight type w (cu_quant: one scale per 32, or per span of one float
// weight scale, up to 256 for K-quants / IQ), then cu_gemm multiplies it with the raw weight blocks.
// Type ids are fb::Type values (src/common.h).
#include "../src/std.h"
#include <cstddef>
#include <cstdint>

// q [M][K], s [M][K/32] (repeated over a scale group), m [M][K/G]: s * sum of q per min group G (16 or 32, types with mins)
struct CuAct {
    int8_t* q;
    float* s;
    float* m;
};

enum CuPath { CU_AUTO, CU_MMA, CU_GEMV, CU_MMA32 };   // CU_MMA32: the MMA in tiles of 32 rows (few rows)

bool cu_supported(int w);                                      // weight type w has a GPU kernel
void cu_init();                                                // on each device before use: the IQ codebooks, the split-K workspace
void cu_quant(int w, const float* A, int M, int K, CuAct a);   // M * K % 256 == 0
int cu_act(int w);   // the activation format cu_quant writes for w: types with equal values can share one cu_quant
// path CU_AUTO: GEMV for M <= 8, else tensor-core MMA. W: 16-byte aligned, 16 bytes of readable tail padding.
void cu_gemm(int w, const uint8_t* W, size_t ldw, CuAct a, float* C, int M, int N, int K, int path);
// grouped GEMV (MoE): group g < *ng (device; launched for gmax groups) multiplies W + gslot[g] * wstride (N rows of
// ldw bytes) with the activation rows of positions off[g] .. off[g + 1] (rows[p], or p if rows is null) into C[p][N]
void cu_gemv_grouped(int w, const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
                     int gmax, CuAct a, float* C, int N, int K);
// the same on the tensor cores (k_mma, for groups of many rows): up to mmax rows a group, N % 128 == 0; tiles of bm
// rows, 128 or 32 (groups of a few dozen rows: less padding, two blocks an SM)
void cu_mma_grouped(int w, const uint8_t* W, size_t ldw, size_t wstride, const int* ng, const int* gslot, const int* off, const int* rows,
                    int gmax, int mmax, CuAct a, float* C, int N, int K, int bm);
