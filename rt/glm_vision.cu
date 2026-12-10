// GLM 5.3's vision encoder kernels (rt/glm_vision.h): f16 activations, f32 sums and residual
#include "glm_vision.h"
#include <cuda_fp16.h>

namespace {

constexpr int VP = 14, VD = 1024, VK = 608;   // patch side, width, a patch's values padded to 32

struct Clip {   // the pixels' normalization per channel
    float mean[3], sd[3];
};

unsigned blocks(size_t n, int b) {
    return (unsigned)((n + b - 1) / b);
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ float block_sum(float v) {
    __shared__ float s[32];
    v = warp_sum(v);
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

// patch i in merge order: its row and column
__device__ __forceinline__ void at(int i, int px, int& y, int& x) {
    const int g = i / 4, r = i % 4;
    y = g / (px / 2) * 2 + r / 2;
    x = g % (px / 2) * 2 + r % 2;
}

// a block per patch
__global__ void k_patches(const uint8_t* img, int w, Clip c, __half* out) {
    int y, x;
    at(blockIdx.x, w / VP, y, x);
    for (int f = threadIdx.x; f < VK; f += blockDim.x) {
        float v = 0;
        if (f < 3 * VP * VP) {
            const int ch = f / (VP * VP), ky = f / VP % VP, kx = f % VP;
            v = ((float)img[((size_t)(y * VP + ky) * w + x * VP + kx) * 3 + ch] / 255.f - c.mean[ch]) / c.sd[ch];
        }
        out[(size_t)blockIdx.x * 2 * VK + f] = out[(size_t)blockIdx.x * 2 * VK + VK + f] = __float2half(v);
    }
}

// a block of 256 per patch, a warp per head (16 of q, then 16 of k); lane l holds the rotary pair (l, l + 32)
__global__ void __launch_bounds__(256) k_qk(__half* qkv, const float* qn, const float* kn, int px, float eps) {
    int y, x;
    at(blockIdx.x, px, y, x);
    const int l = threadIdx.x & 31;
    float sn, cs;
    sincosf((l < 16 ? y : x) * powf(10000.f, -2.f * (l % 16) / 32), &sn, &cs);
    for (int h = threadIdx.x >> 5; h < 32; h += 8) {
        __half* v = qkv + (size_t)blockIdx.x * 3 * VD + h * 64;
        const float* w = h < 16 ? qn : kn;
        const float a = __half2float(v[l]), b = __half2float(v[l + 32]);
        const float r = rsqrtf(warp_sum(a * a + b * b) / 64 + eps), a1 = a * r * w[l], b1 = b * r * w[l + 32];
        v[l] = __float2half(a1 * cs - b1 * sn);
        v[l + 32] = __float2half(a1 * sn + b1 * cs);
    }
}

__global__ void k_swiglu(const __half* gu, __half* h, int f, float c, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const size_t r = i / f, j = i % f;
        const float g = fminf(__half2float(gu[r * 2 * f + j]), c), u = fminf(fmaxf(__half2float(gu[r * 2 * f + f + j]), -c), c);
        h[i] = __float2half(g / (1.f + expf(-g)) * u);
    }
}

// a block of 256 per row, up to 16 values a thread
__global__ void __launch_bounds__(256) k_ln_gelu(const float* x, const float* w, const float* b, __half* y, int n, float eps) {
    const float* xr = x + (size_t)blockIdx.x * n;
    const int k_n = n / 256;
    float v[16], s = 0, q = 0;
#pragma unroll
    for (int k = 0; k < 16; k++)
        if (k < k_n) {
            v[k] = xr[threadIdx.x + k * 256];
            s += v[k];
        }

    const float mean = block_sum(s) / n;
#pragma unroll
    for (int k = 0; k < 16; k++)
        if (k < k_n)
            q += (v[k] - mean) * (v[k] - mean);
    const float r = rsqrtf(block_sum(q) / n + eps);
#pragma unroll
    for (int k = 0; k < 16; k++)
        if (k < k_n) {
            const int i = threadIdx.x + k * 256;
            const float t = (v[k] - mean) * r * w[i] + b[i];
            y[(size_t)blockIdx.x * n + i] = __float2half(0.5f * t * (1.f + erff(t * 0.70710678f)));
        }
}

// blocks of 34 bytes: an f16 scale, 32 int8
__global__ void k_q8(const uint8_t* q, __half* out, size_t n) {
    const size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
    if (i < n) {
        const uint8_t* b = q + i / 32 * 34;
        out[i] = __float2half(__half2float(*(const __half*)b) * (float)(int8_t)b[2 + i % 32]);
    }
}

}   // namespace

void glm_vis_patches(const uint8_t* img, int h, int w, const float* mean, const float* sd, void* out, cudaStream_t st) {
    Clip c;
    for (int i = 0; i < 3; i++) {
        c.mean[i] = mean[i];
        c.sd[i] = sd[i];
    }
    k_patches<<<(h / VP) * (w / VP), 256, 0, st>>>(img, w, c, (__half*)out);
}

void glm_vis_qk(void* qkv, const float* qn, const float* kn, int n, int px, float eps, cudaStream_t st) {
    k_qk<<<n, 256, 0, st>>>((__half*)qkv, qn, kn, px, eps);
}

void glm_vis_swiglu(const void* gu, void* h, int rows, int f, float c, cudaStream_t st) {
    k_swiglu<<<blocks((size_t)rows * f, 256), 256, 0, st>>>((const __half*)gu, (__half*)h, f, c, (size_t)rows * f);
}

void glm_vis_ln_gelu(const float* x, const float* w, const float* b, void* y, int rows, int n, float eps, cudaStream_t st) {
    k_ln_gelu<<<rows, 256, 0, st>>>(x, w, b, (__half*)y, n, eps);
}

void glm_vis_q8(const void* q, void* out, size_t n, cudaStream_t st) {
    k_q8<<<blocks(n, 256), 256, 0, st>>>((const uint8_t*)q, (__half*)out, n);
}
