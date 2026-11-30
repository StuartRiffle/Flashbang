#pragma once
#include <cuda_runtime.h>

struct CuLaunchRecorder {
    void* context;
    void (*kernel)(void*, const cudaKernelNodeParams&, const size_t*, int);
    void (*mark)(void*, int) = nullptr;   // cu_mark's markers
};
inline thread_local CuLaunchRecorder* cu_recorder = nullptr;

// Recording a graph, the kernels after CU_FORK up to CU_JOIN form branches that may run concurrently: each starts at
// the fork (CU_BRANCH starts the next), and the kernel after CU_JOIN waits for all of them. Branches must not share
// any memory one of them writes. Direct launches ignore the markers (stream order).
enum { CU_FORK, CU_BRANCH, CU_JOIN };
inline void cu_mark(int m) {
    if (cu_recorder && cu_recorder->mark)
        cu_recorder->mark(cu_recorder->context, m);
}

// Convert arguments using the kernel signature before passing their addresses to CUDA.
template <class T> struct CuArg {
    using type = T;
};

template <class... A>
inline void cu_launch(void (*fn)(A...), dim3 grid, dim3 block, size_t shared, cudaStream_t stream, typename CuArg<A>::type... args) {
    void* values[] = { (void*)&args... };
    if (cu_recorder) {
        const size_t sizes[] = { sizeof(A)... };
        cudaKernelNodeParams p{};
        p.func = (void*)fn;
        p.gridDim = grid;
        p.blockDim = block;
        p.sharedMemBytes = (unsigned)shared;
        p.kernelParams = values;
        cu_recorder->kernel(cu_recorder->context, p, sizes, sizeof...(A));
    } else {
        cudaLaunchKernel((const void*)fn, grid, block, values, shared, stream);
    }
}
