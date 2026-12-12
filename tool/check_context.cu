// Standalone GPU checks for paged attention, QSA selection and YaRN, including million-token positions.
#include "../rt/ops.h"
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <vector>

#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        auto e = (x);                                                                                                                      \
        if (e != cudaSuccess) {                                                                                                            \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                                                                        \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)
constexpr int N = 1000064, W = 256, NH = 2, NT = 19;
int failures = 0;

template <class T> T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    return p;
}
__host__ __device__ float kval(int p, int i) {
    return ((p % 257 * 3 + i * 7) % 5 - 2) * .5f;
}
__host__ __device__ float vval(int p, int i) {
    return ((p % 257 * 7 + i * 3) % 5 - 2) * .5f;
}

__device__ void put(void* p, size_t i, float v, int fmt) {
    if (fmt == KV_F32)
        ((float*)p)[i] = v;
    else if (fmt == KV_F16)
        ((__half*)p)[i] = __float2half(v);
    else if (fmt == KV_BF16)
        ((__nv_bfloat16*)p)[i] = __float2bfloat16(v);
    else
        ((unsigned char*)p)[i] = v == 0 ? 0 : (v < 0 ? 128 : 0) | (fabsf(v) == 1 ? 56 : 48);
}

__global__ void fill_kv(void* k, void* v, int fmt) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)N * W)
        return;

    const int row = (int)(i / W), p = (N / KP - 1 - row / KP) * KP + row % KP, d = i % W;
    put(k, i, kval(p, d), fmt);
    put(v, i, vval(p, d), fmt);
}

__global__ void fill_index(float* ic) {
    const int b = blockIdx.x, page = N / KP - 1 - b / (KP / IBLK);
    ic[(size_t)page * IPAGE + KP * IDIM + b % (KP / IBLK) * IDIM + threadIdx.x] = (b * 7919 % 1024) / 1024.f;
}

void result(const char* name, int n, double err, double tol) {
    printf("%s %d: error %.8g %s\n", name, n, err, err <= tol ? "ok" : "FAIL");
    failures += !(err <= tol);
}

double attention_error(int tokens, const Meta& m, const vector<float>& q, const vector<float>& y, const vector<int>* selected = nullptr) {
    double err = 0;
    for (int t = 0; t < tokens; t++)
        for (int h = 0; h < NH; h++) {
            double sum = 0, ref[W] = {};
            int counts[257] = {};
            if (selected) {
                for (int i = 0; i < ITOP; i++)
                    for (int j = 0; j < IBLK; j++)
                        counts[((*selected)[t * ITOP + i] * IBLK + j) % 257]++;
                for (int p = (m.pos[t] + 1) / IBLK * IBLK; p <= m.pos[t]; p++)
                    counts[p % 257]++;
            }

            for (int p = 0; p < 257; p++) {
                const int count = selected ? counts[p] : (m.pos[t] + 1 + 256 - p) / 257;
                double dot = 0;
                for (int d = 0; d < W; d++)
                    dot += q[(t * NH + h) * W + d] * kval(p, d) / 16.;
                const double e = exp(dot) * count;
                sum += e;
                for (int d = 0; d < W; d++)
                    ref[d] += e * vval(p, d);
            }

            for (int d = 0; d < W; d++)
                err = std::max(err, fabs(y[(t * NH + h) * W + d] - ref[d] / sum * .5));
        }
    return err;
}

int main() {
    auto hm = make_unique<Meta>();
    Meta& m = *hm;
    meta_init(m);
    m.T = 2;
    m.nseg = 2;
    m.npages = 2 * N / KP;
    for (int t = 0; t < 2; t++) {
        m.tseg[t] = m.s0[t] = t;
        m.sn[t] = 1;
        m.poff[t] = t * N / KP;
        for (int i = 0; i < N / KP; i++)
            m.page[m.poff[t] + i] = N / KP - 1 - i;
    }

    Meta* dm = alloc<Meta>(1);
    float *dq = alloc<float>(NT * NH * W), *dg = alloc<float>(NT * NH * 2 * W), *dy = alloc<float>(NT * NH * W);
    float* tmp = alloc<float>(MT * NH * 8 * (W + 2));
    int* sel = alloc<int>(NT * ITOP);
    float* sets = alloc<float>(3 * 3 * idx_stride(N));   // 3 tiles at most
    vector<float> q(NT * NH * W), y(q.size());
    for (size_t i = 0; i < q.size(); i++)
        q[i] = ((i * 13 + i / W * 7) % 19 - 9.) * .02;
    CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dg, 0, NT * NH * 2 * W * 4));
    for (int fmt = 0; fmt < 4; fmt++) {
        void *k = alloc<unsigned char>((size_t)N * W * kv_bytes(fmt)), *v = alloc<unsigned char>((size_t)N * W * kv_bytes(fmt));
        fill_kv<<<(N * (size_t)W + 255) / 256, 256>>>(k, v, fmt);
        for (int n : { 2048, 4096, 8193, 65537, 262145, 1000000 }) {
            m.pos[0] = n - 1;
            m.pos[1] = n / 2 - 1;
            CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
            op_attn(dq, k, v, KP * W, fmt, NH, 1, dg, dy, 2, 2, N, dm, nullptr, 0, tmp);
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            double err = attention_error(2, m, q, y);
            char label[40];
            snprintf(label, sizeof(label), "attention format %d", fmt);
            result(label, n, err, 1e-4);   // (16-bit q and weights)
            if (n >= 8193) {
                vector<int> selected(2 * ITOP);
                for (int t = 0; t < 2; t++)
                    for (int i = 0; i < ITOP; i++)
                        selected[t * ITOP + i] = i * ((m.pos[t] + 1) / IBLK - 1) / (ITOP - 1);
                CK(cudaMemcpy(sel, selected.data(), selected.size() * 4, cudaMemcpyHostToDevice));
                op_attn(dq, k, v, KP * W, fmt, NH, 1, dg, dy, 2, 2, N, dm, sel, 0, tmp, sets);
                CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
                snprintf(label, sizeof(label), "sparse format %d", fmt);
                result(label, n, attention_error(2, m, q, y, &selected), 1e-4);
            }
        }

        m.T = NT;
        m.s0[0] = 0;
        m.sn[0] = 17;
        m.s0[1] = 17;
        m.sn[1] = 2;
        for (int n : { 17, 8193, 1000000 }) {
            for (int t = 0; t < NT; t++) {
                m.tseg[t] = t < 17 ? 0 : 1;
                m.pos[t] = t < 17 ? n - 17 + t : n / 2 - NT + t;
            }

            CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
            op_attn(dq, k, v, KP * W, fmt, NH, 1, dg, dy, NT, 2, N, dm, nullptr, 0, tmp);
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            char label[40];
            snprintf(label, sizeof(label), "prefill format %d", fmt);
            result(label, n, attention_error(NT, m, q, y), 1e-4);
            if (n < 8193)
                continue;

            vector<int> selected(NT * ITOP);   // each query its own blocks
            for (int t = 0; t < NT; t++)
                for (int i = 0; i < ITOP; i++)
                    selected[t * ITOP + i] = (long long)i * ((m.pos[t] + 1) / IBLK - 1 - t % 5 * 3) / (ITOP - 1) + t % 5;
            CK(cudaMemcpy(sel, selected.data(), selected.size() * 4, cudaMemcpyHostToDevice));
            op_attn(dq, k, v, KP * W, fmt, NH, 1, dg, dy, NT, 2, N, dm, sel, 0, tmp, sets);
            CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost));
            snprintf(label, sizeof(label), "sparse prefill format %d", fmt);
            result(label, n, attention_error(NT, m, q, y, &selected), 1e-4);
        }

        m.T = 2;
        for (int t = 0; t < 2; t++) {
            m.tseg[t] = m.s0[t] = t;
            m.sn[t] = 1;
        }
        CK(cudaFree(k));
        CK(cudaFree(v));
    }

    float* ic = alloc<float>((size_t)(N / KP) * IPAGE);
    float* scores = alloc<float>(NT * idx_stride(N));
    float* qi = alloc<float>(NT * IHEADS * IDIM);
    vector<float> iq(NT * IHEADS * IDIM, 1.f);
    CK(cudaMemcpy(qi, iq.data(), iq.size() * 4, cudaMemcpyHostToDevice));
    fill_index<<<N / IBLK, IDIM>>>(ic);
    for (int n : { 2048, 2052, 4096, 8193, 65537, 262145, 1000000, -2060, -8193, -1000000 }) {
        const int T = n < 0 ? NT : 2;   // decode, or prompt rows in two segments
        n = abs(n);
        m.s0[1] = T == 2 ? 1 : 17;
        m.sn[0] = T == 2 ? 1 : 17;
        m.sn[1] = T - m.sn[0];
        for (int t = 0; t < T; t++) {
            m.tseg[t] = T == 2 ? t : t >= 17;
            m.pos[t] = T == 2 ? (t ? n / 2 : n) - 1 : t < 17 ? n - 17 + t : n / 2 - NT + t;
        }
        CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
        op_idx_select(qi, ic, sel, T, 2, N, dm, 0, scores);
        vector<int> actual(T * ITOP);
        CK(cudaMemcpy(actual.data(), sel, actual.size() * 4, cudaMemcpyDeviceToHost));
        int bad = 0;
        for (int t = 0; t < T; t++) {
            const int nb = (m.pos[t] + 1) / IBLK;
            if (nb <= ITOP) {
                bad += actual[t * ITOP] != -1;
                continue;
            }

            vector<int> ref(nb);
            std::iota(ref.begin(), ref.end(), 0);
            std::sort(ref.begin(), ref.end(), [](int a, int b) {
                int x = a * 7919 % 1024, y = b * 7919 % 1024;
                return x != y ? x > y : a < b;
            });

            std::sort(ref.begin(), ref.begin() + ITOP);
            for (int i = 0; i < ITOP; i++)
                bad += actual[t * ITOP + i] != ref[i];
        }

        result("indexer", n, bad, 0);
    }

    CK(cudaFree(ic));
    CK(cudaFree(scores));
    CK(cudaFree(sel));
    CK(cudaFree(qi));
    for (float factor : { 1.f, 2.f, 4.f }) {
        m.rope_factor = factor;
        for (int n : { 0, 262144, 1000000 }) {
            for (int t = 0; t < 2; t++)
                for (int i = 0; i < 3; i++)
                    m.rp[t][i] = n + t * 23 + i * 7;
            CK(cudaMemcpy(dm, &m, meta_bytes(m), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dq, q.data(), q.size() * 4, cudaMemcpyHostToDevice));
            op_rope(dq, 2 * NH, W, NH, 64, 1e7f, dm, 0);
            CK(cudaMemcpy(y.data(), dq, y.size() * 4, cudaMemcpyDeviceToHost));
            // against the exact angle, less what a float one may be off by however it rounds: the position times an ulp of the
            // frequency (powf's error) and half an ulp of the angle (at 1M positions up to 0.06, compilers differing)
            double err = 0;
            for (int row = 0; row < 2 * NH; row++)
                for (int i = 0; i < 32; i++) {
                    const double pos = m.rp[row / NH][i % 3], f = pow(1e7, -2. * i / 64);
                    const float ff = (float)f, fth = (float)(pos * f);
                    const double slack = pos * (nextafterf(ff, 2.f) - ff) + (nextafterf(fth, 2e9f) - fth) / 2;
                    double th = pos * f, mag = 1;
                    if (factor != 1) {
                        const double lo = floor(64 * log(262144. / (32 * 2 * 3.14159265358979323846)) / (2 * log(1e7)));
                        const double hi = ceil(64 * log(262144. / (2 * 3.14159265358979323846)) / (2 * log(1e7)));
                        const double ramp = 1 - std::min(1., std::max(0., (i - lo) / (hi - lo)));
                        th = th / factor * (1 - ramp) + th * ramp;
                        mag = 1 + .1 * log(factor);
                    }

                    const double a = q[row * W + i], b = q[row * W + i + 32], off = (fabs(a) + fabs(b)) * mag * slack;
                    err = std::max(err, fabs(y[row * W + i] - (a * cos(th) - b * sin(th)) * mag) - off);
                    err = std::max(err, fabs(y[row * W + i + 32] - (b * cos(th) + a * sin(th)) * mag) - off);
                }
            char label[40];
            snprintf(label, sizeof(label), "RoPE factor %.0f", factor);
            result(label, n, err, .004);
        }
    }

    printf("failures: %d\n", failures);
    return failures != 0;
}
