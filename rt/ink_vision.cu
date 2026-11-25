// Inkling 2's vision encoder kernels (rt/ink_vision.h): f16 activations, f32 sums and residual
#include "ink_vision.h"
#include <cuda_fp16.h>

namespace {

constexpr int VP = 20, VD = 1024, VK = 1216, SIDE = 32;   // patch side, width, a patch's values padded to 32, position grid

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

__device__ float block_sum(float v) {
    __shared__ float s[32];
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if (!(threadIdx.x & 31))
        s[threadIdx.x >> 5] = v;
    __syncthreads();
    float t = 0;
    for (int i = 0; i < (int)(blockDim.x >> 5); i++)
        t += s[i];
    __syncthreads();
    return t;
}

// a block per patch
__global__ void k_patches(const uint8_t* img, int h, int w, int px, __half* out) {
    const int y = blockIdx.x / px, x = blockIdx.x % px;
    for (int f = threadIdx.x; f < VK; f += blockDim.x) {
        float v = 0;
        if (f < 3 * VP * VP) {
            const int c = f / (VP * VP), yy = y * VP + f / VP % VP, xx = x * VP + f % VP;
            v = ((yy < h && xx < w ? (float)img[((size_t)yy * w + xx) * 3 + c] : -1.f) - 127.5f) / 127.5f;
        }
        out[(size_t)blockIdx.x * VK + f] = __float2half(v);
    }
}

// a block of 256 per row, 4 values a thread
__global__ void __launch_bounds__(256)
    k_embed(float* X, const float* pos, const float* cls, const float* w, const float* b, int px, int py, float eps) {
    float* xr = X + (size_t)blockIdx.x * VD;
    float v[4], s = 0, q = 0;
    if (!blockIdx.x) {
        for (int k = 0; k < 4; k++)
            v[k] = cls[threadIdx.x + k * 256];
    } else {   // as ggml_interpolate (bilinear, half-pixel centers): source coordinate (i + 0.5) / sf - 0.5
        const int x = (blockIdx.x - 1) % px, y = (blockIdx.x - 1) / px;
        const float fx = ((float)x + 0.5f) / ((float)px / SIDE) - 0.5f, fy = ((float)y + 0.5f) / ((float)py / SIDE) - 0.5f;
        const int x0 = min(max((int)floorf(fx), 0), SIDE - 1), x1 = min(max((int)floorf(fx) + 1, 0), SIDE - 1);
        const int y0 = min(max((int)floorf(fy), 0), SIDE - 1), y1 = min(max((int)floorf(fy) + 1, 0), SIDE - 1);
        const float dx = fminf(fmaxf(fx - x0, 0.f), 1.f), dy = fminf(fmaxf(fy - y0, 0.f), 1.f);
        const float *pa = pos + (size_t)(y0 * SIDE + x0) * VD, *pb = pos + (size_t)(y0 * SIDE + x1) * VD;
        const float *pc = pos + (size_t)(y1 * SIDE + x0) * VD, *pd = pos + (size_t)(y1 * SIDE + x1) * VD;
        for (int k = 0; k < 4; k++) {
            const int i = threadIdx.x + k * 256;
            v[k] = xr[i] + (pa[i] * (1 - dx) * (1 - dy) + pb[i] * dx * (1 - dy) + pc[i] * (1 - dx) * dy + pd[i] * dx * dy);
        }
    }

    for (int k = 0; k < 4; k++)
        s += v[k];
    const float mean = block_sum(s) / VD;
    for (int k = 0; k < 4; k++)
        q += (v[k] - mean) * (v[k] - mean);
    const float r = rsqrtf(block_sum(q) / VD + eps);
    for (int k = 0; k < 4; k++) {
        const int i = threadIdx.x + k * 256;
        xr[i] = (v[k] - mean) * r * w[i] + b[i];
    }
}

__global__ void k_scale_add(float* X, const float* y, const float* s, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n)
        X[i] += s[i % VD] * y[i];
}

// a block per merged token
__global__ void k_merge(const float* X, int px, __half* out) {
    const int a = blockIdx.x % (px / 2), b = blockIdx.x / (px / 2);
    for (int f = threadIdx.x; f < 4 * VD; f += blockDim.x) {
        const int k = f / VD, x = 2 * a + (k & 1), y = 2 * b + (k >> 1);
        out[(size_t)blockIdx.x * 4 * VD + f] = __float2half(X[((size_t)y * px + x) * VD + f % VD]);
    }
}

}   // namespace

void ink_vis_patches(const uint8_t* img, int h, int w, int px, int py, void* out, cudaStream_t st) {
    k_patches<<<px * py, 256, 0, st>>>(img, h, w, px, (__half*)out);
}

void ink_vis_embed(float* X, const float* pos, const float* cls, const float* w, const float* b, int px, int py, float eps,
                   cudaStream_t st) {
    k_embed<<<px * py + 1, 256, 0, st>>>(X, pos, cls, w, b, px, py, eps);
}

void ink_vis_scale_add(float* X, const float* y, const float* s, int rows, cudaStream_t st) {
    k_scale_add<<<blocks((size_t)rows * VD, 256), 256, 0, st>>>(X, y, s, (size_t)rows * VD);
}

void ink_vis_merge(const float* X, int px, int py, void* out, cudaStream_t st) {
    k_merge<<<px * py / 4, 256, 0, st>>>(X, px, (__half*)out);
}
