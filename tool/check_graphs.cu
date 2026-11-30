#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#define CK(expr)                                                                                                                           \
    do {                                                                                                                                   \
        cudaError_t e = (expr);                                                                                                            \
        if (e != cudaSuccess) {                                                                                                            \
            fprintf(stderr, "%s\n", cudaGetErrorString(e));                                                                                \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)
static bool fail_create = false, fail_node = false, fail_instantiate = false, fail_upload = false, low_memory = false;
static int fail_update_at = 0, updates = 0;
static int creates = 0, uploads = 0;
static cudaError_t update(cudaGraphExec_t ex, cudaGraphNode_t node, const cudaKernelNodeParams* p) {
    return ++updates == fail_update_at ? cudaErrorMemoryAllocation : cudaGraphExecKernelNodeSetParams(ex, node, p);
}
static cudaError_t create(cudaGraph_t* graph, unsigned flags) {
    creates++;
    return fail_create ? cudaErrorMemoryAllocation : cudaGraphCreate(graph, flags);
}
static cudaError_t add_node(cudaGraphNode_t* node, cudaGraph_t graph, const cudaGraphNode_t* deps, size_t count,
                            const cudaKernelNodeParams* params) {
    return fail_node ? cudaErrorMemoryAllocation : cudaGraphAddKernelNode(node, graph, deps, count, params);
}
#if CUDART_VERSION >= 12000
static cudaError_t instantiate(cudaGraphExec_t* ex, cudaGraph_t g, unsigned long long flags) {
    return fail_instantiate ? cudaErrorMemoryAllocation : cudaGraphInstantiate(ex, g, flags);
}
#else
static cudaError_t instantiate(cudaGraphExec_t* ex, cudaGraph_t g, cudaGraphNode_t* node, char* log, size_t n) {
    return fail_instantiate ? cudaErrorMemoryAllocation : cudaGraphInstantiate(ex, g, node, log, n);
}
#endif
static cudaError_t upload(cudaGraphExec_t ex, cudaStream_t st) {
    uploads++;
    return fail_upload ? cudaErrorMemoryAllocation : cudaGraphUpload(ex, st);
}
static cudaError_t meminfo(size_t* free, size_t* total) {
    cudaError_t err = cudaMemGetInfo(free, total);
    if (low_memory)
        *free = 64u << 20;
    return err;
}
#define cudaGraphInstantiate instantiate
#define cudaGraphUpload upload
#define cudaMemGetInfo meminfo
#define cudaGraphCreate create
#define cudaGraphAddKernelNode add_node
#define cudaGraphExecKernelNodeSetParams update
#include "../rt/graphs.h"
#undef cudaGraphInstantiate
#undef cudaGraphUpload
#undef cudaMemGetInfo
#undef cudaGraphCreate
#undef cudaGraphAddKernelNode
#undef cudaGraphExecKernelNodeSetParams

__global__ void bump(int* p) {
    atomicAdd(p, 1);
}
__global__ void double_value(int* p) {
    *p *= 2;
}
__global__ void add_value(int* p, int n) {
    atomicAdd(p, n);
}
__global__ void scale_value(int* p, int n) {
    *p *= n;
}
__global__ void sum_values(int* out, const int* a, const int* b) {
    *out = *a + *b;
}

int main() {
    Space space;
    space.device = 0;
    GraphMemory memory;
    memory.space = &space;
    GraphCache cache;
    cache.memory = &memory;
    int* value;
    CK(cudaMalloc(&value, sizeof(int)));
    CK(cudaMemset(value, 0, sizeof(int)));
    cudaStream_t st;
    CK(cudaStreamCreate(&st));
    auto f = [&](cudaStream_t s) { cu_launch(bump, 1, 1, 0, s, value); };
    int expected = 0, actual;
    auto run = [&](uint64_t key) {
        cache.run(key << 16 | 1, st, f);
        CK(cudaStreamSynchronize(st));
        int actual;
        CK(cudaMemcpy(&actual, value, sizeof(int), cudaMemcpyDeviceToHost));
        if (actual != ++expected) {
            fprintf(stderr, "executed %d times, expected %d\n", actual, expected);
            exit(1);
        }
    };

    run(1);
    run(1);
    if (memory.captured != 1)
        return 1;

    for (bool* flag : { &fail_create, &fail_node, &fail_instantiate, &fail_upload, &low_memory }) {
        *flag = true;
        run(2);
        if (!memory.blocked || memory.captured != 1)
            return 1;

        run(1);
        run(3);
        if (memory.bypassed != 2)
            return 1;

        *flag = false;
        cache.clear();
        memory.reset();
        run(1);
        if (memory.captured != 1 || memory.blocked)
            return 1;
    }

    cache.clear();
    memory.reset();
    int* pair;
    CK(cudaMalloc(&pair, 2 * sizeof(int)));
    CK(cudaMemsetAsync(pair, 0, 2 * sizeof(int), st));
    for (int j = 0; j < 10; j++)
        for (int t = 1; t <= 2; t++)
            cache.run((7 << 16) | t, st, [&](cudaStream_t s) {
                cu_launch(add_value, t, 1, 0, s, pair + t - 1, t);
                cu_launch(double_value, 1, 1, 0, s, pair + t - 1);
            });
    CK(cudaStreamSynchronize(st));
    int actual_pair[2];
    CK(cudaMemcpy(actual_pair, pair, sizeof(actual_pair), cudaMemcpyDeviceToHost));
    if (actual_pair[0] != 2046 || actual_pair[1] != 8184 || memory.captured != 1)
        return 1;

    cache.clear();
    memory.reset();
    CK(cudaFree(pair));

    CK(cudaMemsetAsync(value, 0, sizeof(int), st));
    auto change = [&](int n) {
        cache.run((7 << 16) | n, st, [&](cudaStream_t s) {
            cu_launch(add_value, 1, 1, 0, s, value, n);
            cu_launch(scale_value, 1, 1, 0, s, value, n + 1);
        });
    };

    change(1);
    updates = 0;
    fail_update_at = 2;
    change(3);
    change(1);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(&actual, value, sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != 42 || !memory.blocked || memory.bypassed != 2)
        return 1;

    fail_update_at = 0;
    cache.clear();
    memory.reset();
    change(1);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(&actual, value, sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != 86 || memory.blocked)
        return 1;

    cache.clear();
    memory.reset();
    CK(cudaMemsetAsync(value, 0, sizeof(int), st));
    auto chain = [&](cudaStream_t s) {
        cu_launch(bump, 1, 1, 0, s, value);
        cu_launch(double_value, 1, 1, 0, s, value);
    };

    cache.run(7, st, chain);
    cache.run(7, st, chain);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(&actual, value, sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != 6)
        return 1;

    cache.clear();
    memory.reset();
    CK(cudaMemsetAsync(value, 0, sizeof(int), st));
    cache.preparing = true;
    cache.run((10 << 16) | 2, st, chain, 10);
    cache.run((11 << 16) | 1, st, chain, 10);
    cache.preparing = false;
    memory.sealed = true;
    CK(cudaMemcpy(&actual, value, sizeof(int), cudaMemcpyDeviceToHost));
    if (actual || memory.captured != 1 || cache.plans.size() != 2)
        return 1;

    int nc = creates, nu = uploads;
    cache.run((10 << 16) | 2, st, chain, 10);
    cache.run((11 << 16) | 1, st, chain, 10);
    cache.run((12 << 16) | 3, st, chain, 10);   // unknown shapes cannot allocate after sealing
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(&actual, value, sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != 14 || memory.bypassed != 1 || creates != nc || uploads != nu || cache.plans.size() != 2)
        return 1;

    cache.clear();
    memory.reset();
    cache.preparing = true;
    fail_upload = true;
    cache.run(1, st, f);
    fail_upload = false;
    cache.preparing = false;
    memory.sealed = true;
    CK(cudaMemcpy(&actual, value, sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != 14 || !memory.blocked || memory.captured)
        return 1;

    cache.run(1, st, f);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(&actual, value, sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != 15 || memory.bypassed != 1)
        return 1;

    // branches (cu_mark): two kernels from the fork, the one after the join waits for both; the same kernels in a chain
    // do not share its executable; direct launches ignore the markers
    cache.clear();
    memory.reset();
    int* v3;
    CK(cudaMalloc(&v3, 3 * sizeof(int)));
    CK(cudaMemsetAsync(v3, 0, 3 * sizeof(int), st));
    auto body = [&](cudaStream_t s, bool marks) {
        cu_launch(add_value, 1, 1, 0, s, v3, 5);
        if (marks)
            cu_mark(CU_FORK);
        cu_launch(sum_values, 1, 1, 0, s, v3 + 1, (const int*)v3, (const int*)v3);
        if (marks)
            cu_mark(CU_BRANCH);
        cu_launch(sum_values, 1, 1, 0, s, v3 + 2, (const int*)v3, (const int*)v3);
        if (marks)
            cu_mark(CU_JOIN);
        cu_launch(sum_values, 1, 1, 0, s, v3, (const int*)(v3 + 1), (const int*)(v3 + 2));
    };
    cache.run(20, st, [&](cudaStream_t s) { body(s, true); });
    cache.run(20, st, [&](cudaStream_t s) { body(s, true); });   // ((0 + 5) 4 + 5) 4
    const vector<vector<int>> deps = { {}, { 0 }, { 0 }, { 1, 2 } };
    if (cache.plans[20].deps != deps)
        return 1;
    cache.run(21, st, [&](cudaStream_t s) { body(s, false); });   // (100 + 5) 4
    body(st, true);                                               // (420 + 5) 4, launched directly
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(&actual, v3, sizeof(int), cudaMemcpyDeviceToHost));
    if (actual != 1700 || memory.captured != 2)
        return 1;

    cache.clear();
    memory.reset();
    CK(cudaFree(v3));
    CK(cudaStreamDestroy(st));
    CK(cudaFree(value));
    puts("graph cache: dependencies/replay, branches, queued updates, prepare without execution, sealed admission, low headroom, "
         "create/node/instantiate/upload/update OOM, clear/retry passed");
}
