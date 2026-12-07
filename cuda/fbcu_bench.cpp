// fbcu - CUDA GEMM bench over GGUF-style weights (kernels in fbcu.cu). Weights and the fp64 reference come
// from the scalar fb-op formats; activations are quantized on the GPU and read back for the reference.
#define FB_ISA FB_SCALAR
#define FB_NS fbh
#include "../src/formats/all.h"
#include "fbcu.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <string>
#include <vector>
#include <cstdio>
#include <cstdlib>

using namespace fbh;

// a CUDA call that must succeed
#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        cudaError_t e_ = (x);                                                                                                              \
        if (e_ != cudaSuccess) {                                                                                                           \
            printf("CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__);                                                      \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

static void gen_weights(Type t, uint8_t* p, int rows, int K, uint64_t seed) {
    with_type(t, [&]<class T>() {
        if constexpr (requires(uint8_t * r, int k, Rng& g) { T::gen(r, k, g); })
            for (int i = 0; i < rows; i++) {
                Rng r(seed * 1000003 + i);
                T::gen(p + i * row_bytes(t, K), K, r);
            }
    });
}

static void deq_row(Type t, const uint8_t* row, int K, float* out) {
    with_type(t, [&]<class T>() {
        for (int k = 0; k < K; k += 32) {
            if constexpr (T::kInt) {
                int8_t q[32];
                float s[8], m[8];
                T::dec_ref(row, k, q, s, m);
                for (int e = 0; e < 32; e++)
                    out[k + e] = q[e] * s[e / 4] + (T::kMin ? m[e / 4] : 0.0f);
            } else {
                T::decf_ref(row, k, out + k);
            }
        }
    });
}

static int few_pos(int i) {   // fbcu.cu's
    return (i & ~63) + i % 16 / 4 * 16 + i % 64 / 16 * 4 + i % 4;
}

static vector<string> split(const string& s) {
    vector<string> r;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(',', a);
        if (b == string::npos)
            b = s.size();
        if (b > a)
            r.push_back(s.substr(a, b - a));
        a = b + 1;
    }

    return r;
}

int main(int argc, char** argv) {
    vector<int> Ms = { 1, 8, 512 };
    int N = 4096, K = 4096, dev = 0, path = CU_AUTO;
    double min_time = 0.3;
    vector<string> wsel;
    for (int i = 1; i < argc; i++) {
        string s = argv[i];
        auto next = [&]() { return string(i + 1 < argc ? argv[++i] : ""); };
        if (s == "-m") {
            Ms.clear();
            for (auto& v : split(next()))
                Ms.push_back(atoi(v.c_str()));
        } else if (s == "-n")
            N = atoi(next().c_str());
        else if (s == "-k")
            K = atoi(next().c_str());
        else if (s == "-w")
            wsel = split(next());
        else if (s == "-d")
            dev = atoi(next().c_str());
        else if (s == "-s")
            min_time = atof(next().c_str());
        else if (s == "-p") {
            string p = next();
            path = p == "mma" ? CU_MMA : p == "gemv" ? CU_GEMV : p == "mma32" ? CU_MMA32 : p == "few" ? CU_FEW : CU_AUTO;
        } else {
            printf("fbcu: C[MxN] = A[MxK] * W[NxK]^T on the GPU\n"
                   "  -m M,M,..  rows (default 1,8,512)   -n N -k K (default 4096; N %% 128, K %% 256)\n"
                   "  -w types   weight types (default all supported)   -d device   -s sec min timing (0.3)\n"
                   "  -p path    auto (gemv for M <= 8, else mma), mma, mma32, gemv, few (M <= 64)\n");
            return 1;
        }
    }

    for (int i = 0; i < 65536; i++)
        g_f16[i] = f16_soft((uint16_t)i);
    CK(cudaSetDevice(dev));
    cudaDeviceProp pr;
    CK(cudaGetDeviceProperties(&pr, dev));
    int clk = 0, mclk = 0;
    cudaDeviceGetAttribute(&clk, cudaDevAttrClockRate, dev);
    cudaDeviceGetAttribute(&mclk, cudaDevAttrMemoryClockRate, dev);
    printf("device %d: %s, sm_%d%d, %d SMs, %.0f MHz, %.0f GB/s peak\n", dev, pr.name, pr.major, pr.minor, pr.multiProcessorCount,
           clk * 1e-3, 2.0 * mclk * 1e3 * (pr.memoryBusWidth / 8) * 1e-9);
    cu_init();

    const int Mmax = *std::max_element(Ms.begin(), Ms.end());
    vector<float> A((size_t)Mmax * K);
    Rng r(42);
    for (float& x : A)
        x = r.gauss();
    float *dA, *dC;
    CuAct act;
    CK(cudaMalloc((void**)&dA, A.size() * 4));
    CK(cudaMalloc((void**)&dC, (size_t)Mmax * N * 4));
    CK(cudaMalloc((void**)&act.q, A.size()));
    CK(cudaMalloc((void**)&act.s, A.size() / 32 * 4));
    CK(cudaMalloc((void**)&act.m, A.size() / 16 * 4));
    CK(cudaMemcpy(dA, A.data(), A.size() * 4, cudaMemcpyHostToDevice));
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    printf("N=%d K=%d\n%-8s %5s %10s %9s %9s %9s\n", N, K, "weights", "M", "us", "TOPS", "W GB/s", "err");
    int fails = 0;
    for_each(WeightTypes{}, [&]<class W>() {
        if (!cu_supported(W::id) || (path == CU_FEW && !cu_few(W::id, 32, K)))
            return;

        if (!wsel.empty() && std::find(wsel.begin(), wsel.end(), kTypes[W::id].name) == wsel.end())
            return;

        const size_t ldw = row_bytes(W::id, K);
        vector<uint8_t> Wh(ldw * N);
        gen_weights(W::id, Wh.data(), N, K, 7 + W::id);
        uint8_t* dW;
        CK(cudaMalloc((void**)&dW, Wh.size() + 16));   // cu_gemm may read a few bytes past the last row
        CK(cudaMemcpy(dW, Wh.data(), Wh.size(), cudaMemcpyHostToDevice));

        // sampled reference columns, dequantized once
        const int ns = 16;
        vector<int> cols(ns);
        vector<vector<float>> wf(ns, vector<float>(K));
        for (int i = 0; i < ns; i++) {
            cols[i] = i == ns - 1 ? N - 1 : (int)(r.next() % N);
            deq_row(W::id, Wh.data() + cols[i] * ldw, K, wf[i].data());
        }

        auto mul = [&](int M) {
            if (path == CU_FEW)
                cu_gemm_few(W::id, CuMats{ { dW }, { dC }, { N } }, ldw, act, M, K);
            else
                cu_gemm(W::id, dW, ldw, act, dC, M, N, K, path);
        };
        for (int M : Ms) {
            cu_quant(W::id, dA, M, K, act, path);
            mul(M);
            CK(cudaDeviceSynchronize());
            vector<int8_t> q((size_t)M * K);
            vector<float> s((size_t)M * K / 32), C((size_t)M * N);
            CK(cudaMemcpy(q.data(), act.q, q.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(s.data(), act.s, s.size() * 4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(C.data(), dC, C.size() * 4, cudaMemcpyDeviceToHost));
            double emax = 0, rmax = 0;
            for (int i = 0; i < ns; i++)
                for (int m : { 0, M / 2, M - 1, (int)(r.next() % M) }) {
                    double ref = 0;
                    for (int k = 0; k < K; k++)
                        ref += (double)wf[i][k] * q[(size_t)m * K + (path == CU_FEW ? few_pos(k) : k)] * s[((size_t)m * K + k) / 32];
                    rmax = std::max(rmax, fabs(ref));
                    emax = std::max(emax, fabs(ref - C[(size_t)m * N + cols[i]]));
                }
            const double err = emax / (rmax > 0 ? rmax : 1);
            int reps = 1;
            double dt;
            for (;;) {
                cudaEventRecord(e0);
                for (int i = 0; i < reps; i++)
                    mul(M);
                cudaEventRecord(e1);
                CK(cudaEventSynchronize(e1));
                float ms;
                cudaEventElapsedTime(&ms, e0, e1);
                dt = ms * 1e-3 / reps;
                if (ms * 1e-3 >= min_time)
                    break;

                reps = std::max(reps * 2, (int)(min_time / std::max(dt, 1e-7)) + 1);
            }

            const bool ok = err <= 1e-4;
            fails += !ok;
            printf("%-8s %5d %10.1f %9.2f %9.1f %9.1e%s\n", kTypes[W::id].name, M, dt * 1e6, 2.0 * M * N * K / dt * 1e-12,
                   Wh.size() / dt * 1e-9, err, ok ? "" : " FAIL");
            fflush(stdout);
        }

        CK(cudaFree(dW));
    });

    if (fails)
        printf("%d FAILED\n", fails);
    return fails ? 2 : 0;
}
