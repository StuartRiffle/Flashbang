#include "../rt/ops.h"
#include "../model/qwen-3.8-flash-next.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x)                                                                                                                              \
    do {                                                                                                                                   \
        auto e = (x);                                                                                                                      \
        if (e != cudaSuccess) {                                                                                                            \
            fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e));                                                                        \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)
#define CHECK(x)                                                                                                                           \
    do {                                                                                                                                   \
        if (!(x)) {                                                                                                                        \
            fprintf(stderr, "failed: %s, line %d\n", #x, __LINE__);                                                                        \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)
using S = qfn::Flash;   // the shape the QFN ops are checked at
constexpr int D = S::D, DR = S::DR, NE = S::NE;
vector<void*> allocations;
template <class T> T* alloc(size_t n) {
    T* p;
    CK(cudaMalloc(&p, n * sizeof(T)));
    allocations.push_back(p);
    return p;
}
template <class T> vector<T> read(const T* p, size_t n) {
    vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}
template <class T> void equal(const T* a, const T* b, size_t n) {
    auto x = read(a, n), y = read(b, n);
    CHECK(!memcmp(x.data(), y.data(), n * sizeof(T)));
}
void fill(float* p, size_t n) {
    vector<float> v(n);
    for (size_t i = 0; i < n; i++)
        v[i] = (int((i * 17 + i / 13) % 293) - 146) / 32.f;
    CK(cudaMemcpy(p, v.data(), n * 4, cudaMemcpyHostToDevice));
}
template <class F> float time_graph(cudaStream_t st, F f) {
    cudaGraph_t graph;
    cudaGraphExec_t ex;
    cudaEvent_t a, b;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < 32; i++)
        f();
    CK(cudaStreamEndCapture(st, &graph));
    CK(cudaGraphInstantiate(&ex, graph, nullptr, nullptr, 0));
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
    for (int i = 0; i < 5; i++)
        CK(cudaGraphLaunch(ex, st));
    float best = 1e9;
    for (int trial = 0; trial < 3; trial++) {
        CK(cudaEventRecord(a, st));
        for (int i = 0; i < 30; i++)
            CK(cudaGraphLaunch(ex, st));
        CK(cudaEventRecord(b, st));
        CK(cudaEventSynchronize(b));
        float ms;
        CK(cudaEventElapsedTime(&ms, a, b));
        best = std::min(best, ms * 1000 / (30 * 32));
    }

    CK(cudaGraphExecDestroy(ex));
    CK(cudaGraphDestroy(graph));
    CK(cudaEventDestroy(a));
    CK(cudaEventDestroy(b));
    return best;
}

int main() {
    int devices;
    CK(cudaGetDeviceCount(&devices));
    for (int device = 0; device < devices; device++) {
        CK(cudaSetDevice(device));
        cudaStream_t st;
        CK(cudaStreamCreate(&st));
        for (int T : { 1, 2, 4, 8, 16, 17, 64, 256 }) {
            const int A = T * 10;
            auto lg = alloc<float>(T * NE), weights = alloc<float>(A), weights2 = alloc<float>(A);
            auto ids = alloc<int>(A), ids2 = alloc<int>(A), slot = alloc<int>(NE);
            auto ng = alloc<int>(1), ng2 = alloc<int>(1), gs = alloc<int>(NE), gs2 = alloc<int>(NE);
            auto off = alloc<int>(NE + 1), off2 = alloc<int>(NE + 1), rows = alloc<int>(A), rows2 = alloc<int>(A);
            auto pos = alloc<int>(A), pos2 = alloc<int>(A), miss = alloc<int>(1), miss2 = alloc<int>(1);
            auto route_old = [&] {
                op_topk<S>(lg, T, ids, weights, st);
                op_moe_plan<S>(ids, slot, T, ng, gs, off, rows, pos, miss, st);
            };

            auto route_new = [&] { op_route<S>(lg, T, ids2, weights2, slot, ng2, gs2, off2, rows2, pos2, miss2, st); };
            for (int pattern = 0; pattern < 3; pattern++) {
                vector<int> slots(NE);
                for (int e = 0; e < NE; e++)
                    slots[e] = pattern == 0 || (pattern == 1 && e % 3 == 0) ? -1 : NE - 1 - e;
                CK(cudaMemcpy(slot, slots.data(), NE * 4, cudaMemcpyHostToDevice));
                if (pattern == 0)
                    CK(cudaMemset(lg, 0, T * NE * 4));
                else
                    fill(lg, T * NE);
                route_old();
                route_new();
                CK(cudaStreamSynchronize(st));
                equal(ids, ids2, A);
                equal(weights, weights2, A);
                equal(ng, ng2, 1);
                equal(miss, miss2, 1);
                int groups = read(ng, 1)[0];
                equal(gs, gs2, groups);
                equal(off, off2, groups + 1);
                auto ii = read(ids2, A), pp = read(pos2, A), rr = read(rows2, A), oo = read(off2, groups + 1), gg = read(gs2, groups);
                vector<int> used(A);
                for (int i = 0; i < A; i++) {
                    if (slots[ii[i]] < 0) {
                        CHECK(pp[i] == -1);
                        continue;
                    }

                    CHECK(pp[i] >= 0 && pp[i] < oo.back() && !used[pp[i]]++);
                    CHECK(rr[pp[i]] == i / 10);
                    int g = int(std::upper_bound(oo.begin(), oo.end(), pp[i]) - oo.begin()) - 1;
                    CHECK(gg[g] == slots[ii[i]]);
                }
            }

            float route_a = time_graph(st, route_old), route_b = time_graph(st, route_new);
            auto raw = alloc<float>(T * 4), gate = alloc<float>(T * 4), y = alloc<float>(T * D), x = alloc<float>(T * D);
            auto G = alloc<float>(T * DR), Rh = alloc<float>(T * DR);
            auto residual = alloc<float>(T * DR), result = alloc<float>(T * DR);
            auto yr = alloc<float>(T * D), yg = alloc<float>(T * D), ys = alloc<float>(T * D), shared = alloc<float>(T);
            auto half = alloc<uint16_t>(T * D);
            fill(raw, T * 4);
            fill(y, T * D);
            fill(yr, T * D);
            fill(yg, T * D);
            fill(ys, T * D);
            fill(shared, T);
            fill(G, T * DR);
            fill(Rh, T * DR);
            CK(cudaMemcpy(gate, raw, T * 4 * 4, cudaMemcpyDeviceToDevice));
            auto mix_old = [&] {
                op_gr_mix<S>(G, Rh, y, T, st);
                op_gr_inject<S>(gate, T, st);
            };

            auto mix_new = [&] { op_gr_mix<S>(G, Rh, x, T, st, raw); };
            mix_old();
            mix_new();
            CK(cudaStreamSynchronize(st));
            equal(x, y, T * D);
            equal(raw, gate, T * 4);
            float mix_a = time_graph(st, mix_old), mix_b = time_graph(st, mix_new);
            fill(raw, T * 4);
            for (int format : { 0, 1, 2 })
                for (int cpu : { 0, 1 })
                    for (int gpu : { 0, 1 }) {
                        CK(cudaMemcpy(miss, &cpu, 4, cudaMemcpyHostToDevice));
                        const void* host = yr;
                        if (format) {
                            op_to_half(yr, half, T * D, format == 2, st);
                            host = half;
                        }

                        fill(residual, T * DR);
                        fill(result, T * DR);
                        CK(cudaMemcpy(gate, raw, T * 4 * 4, cudaMemcpyDeviceToDevice));
                        op_gr_inject<S>(gate, T, st);
                        op_moe_combine<S>(y, host, format, miss, gpu ? yg : nullptr, ys, shared, T, st);
                        op_gr_write<S>(residual, gate, y, T, st);
                        op_moe_combine<S>(nullptr, host, format, miss, gpu ? yg : nullptr, ys, shared, T, st, result, gate);
                        CK(cudaStreamSynchronize(st));
                        equal(residual, result, T * DR);
                    }
            auto combine_old = [&] {
                op_moe_combine<S>(y, yr, 0, miss, yg, ys, shared, T, st);
                op_gr_write<S>(residual, gate, y, T, st);
            };

            auto combine_new = [&] { op_moe_combine<S>(nullptr, yr, 0, miss, yg, ys, shared, T, st, result, gate); };
            float combine_a = time_graph(st, combine_old), combine_b = time_graph(st, combine_new);
            printf("GPU%d T=%3d exact; route %.2f -> %.2f us; mix/inject %.2f -> %.2f us; combine/write %.2f -> %.2f us\n", device, T,
                   route_a, route_b, mix_a, mix_b, combine_a, combine_b);
            fflush(stdout);
            for (void* p : allocations)
                CK(cudaFree(p));
            allocations.clear();
        }

        CK(cudaStreamDestroy(st));
    }
}
