// Checks kernels of DeepSeek V4.1 Flash (rt/dsf.cu) against plain CPU versions on random data: attention over a window and
// selected latents, a long step's sums. Prints an error (and a time) a check; the last line counts the failures (tool/checks.bat).
#include "../rt/dsf_ops.h"
#include "../model/deepseek-v4.1-flash.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <vector>
#include <cuda_fp16.h>
using std::vector;

#define CK(x) \
    if (cudaError_t e_ = (x)) { \
        printf("%s: %s\n", #x, cudaGetErrorString(e_)); \
        exit(1); \
    }

namespace dsf {

static std::mt19937 rng(7);
static int failures = 0;
static const cudaStream_t st = nullptr;

static vector<float> rnd(size_t n, float s = 1) {
    std::normal_distribution<float> d(0, s);
    vector<float> v(n);
    for (float& x : v)
        x = d(rng);
    return v;
}

template <class T> static T* up(const vector<T>& v) {
    T* p;
    CK(cudaMalloc(&p, v.size() * sizeof(T) + 16));
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

static void result(const char* name, const float* got, const vector<double>& want, double tol, double us) {
    vector<float> g(want.size());
    CK(cudaMemcpy(g.data(), got, g.size() * 4, cudaMemcpyDeviceToHost));
    double err = 0, ref = 1e-30;
    for (size_t i = 0; i < want.size(); i++) {
        err = std::max(err, std::isfinite(g[i]) ? fabs(g[i] - want[i]) : INFINITY);
        ref = std::max(ref, fabs(want[i]));
    }
    failures += !(err / ref <= tol);
    printf("%-44s %.2e %s  %.0f us\n", name, err / ref, err / ref <= tol ? "ok" : "FAILED", us);
}

template <class F> static double timed(F f) {   // the mean of 10, after one
    f();
    CK(cudaDeviceSynchronize());
    const auto t = std::chrono::steady_clock::now();
    for (int i = 0; i < 10; i++)
        f();
    CK(cudaDeviceSynchronize());
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count() / 10;
}

// tokens P .. P + T - 1 of one sequence in slot 1, ratio 0 (window only), 1 or 2
static void attention(int T, int P, int ratio) {
    const int nl = ratio ? (P + T) / ratio : 0, r = ratio ? ratio : 1, per = KP / r, npage = (P + T + KP - 1) / KP;
    auto half = [](vector<float> v) {   // as stored
        for (float& x : v)
            x = __half2float(__float2half(x));
        return v;
    };
    const auto win = half(rnd((size_t)DSF_RING * AD, 1.5f)), lat = half(rnd((size_t)(nl + 1) * AD, 1.5f)), q = rnd((size_t)T * AH * AD), sink = rnd(AH);
    const size_t pe = (size_t)per * (AD + ID);
    vector<__half> ring((size_t)2 * DSF_RING * AD), pages(npage * pe);
    auto md = std::make_unique<Meta>();
    for (int i = 0; i < npage; i++)
        md->page[i] = npage - 1 - i;
    for (size_t i = 0; i < win.size(); i++)
        ring[win.size() + i] = __float2half(win[i]);
    for (int j = 0; j < nl; j++)
        for (int d = 0; d < AD; d++)
            pages[md->page[j / per] * pe + (size_t)(j % per) * AD + d] = __float2half(lat[(size_t)j * AD + d]);
    md->T = T;
    md->nseg = 1;
    md->s0[0] = md->poff[0] = 0;
    md->sn[0] = T;
    vector<int> sel((size_t)T * ITOP, -1);
    for (int t = 0; t < T; t++) {
        md->pos[t] = P + t;
        md->slot[t] = 1;
        md->tseg[t] = 0;
        const int vis = ratio ? (P + t + 1) / ratio : 0;
        for (int i = 0; i < std::min(vis, ITOP); i++)   // ascending, spread over those visible
            sel[(size_t)t * ITOP + i] = vis <= ITOP ? i : (int)((int64_t)i * vis / ITOP);
    }

    Meta* dm;
    CK(cudaMalloc(&dm, sizeof(Meta)));
    CK(cudaMemcpy(dm, md.get(), sizeof(Meta), cudaMemcpyHostToDevice));
    float *dq = up(q), *ds = up(sink), *out = up(vector<float>((size_t)T * AH * AD)), *part = up(vector<float>(DSF_PART));
    __half *dr = up(ring), *dp = up(pages);
    int* dsel = up(sel);
    const double us = timed([&] { dsf_attn(dq, dr, win.size(), dp, ratio, ratio ? dsel : nullptr, KV_F16, ds, out, part, T, dm, st); });

    vector<double> want((size_t)T * AH * AD);
    for (int t = 0; t < T; t++) {
        vector<const float*> k;
        for (int p = std::max(0, P + t - WIN + 1); p <= P + t; p++)
            k.push_back(&win[(size_t)(p % DSF_RING) * AD]);
        for (int i = 0; i < ITOP && sel[(size_t)t * ITOP + i] >= 0; i++)
            k.push_back(&lat[(size_t)sel[(size_t)t * ITOP + i] * AD]);
        for (int h = 0; h < AH; h++) {
            const float* qh = &q[((size_t)t * AH + h) * AD];
            double* o = &want[((size_t)(h / 8) * T + t) * 8 * AD + (size_t)(h % 8) * AD];
            vector<double> s(k.size());
            double mx = sink[h];
            for (size_t i = 0; i < k.size(); i++) {
                for (int d = 0; d < AD; d++)
                    s[i] += (double)qh[d] * k[i][d];
                mx = std::max(mx, s[i] /= sqrt((double)AD));
            }
            double l = exp(sink[h] - mx);
            for (size_t i = 0; i < k.size(); i++) {
                const double e = exp(s[i] - mx);
                l += e;
                for (int d = 0; d < AD; d++)
                    o[d] += e * k[i][d];
            }
            for (int d = 0; d < AD; d++)
                o[d] /= l;
        }
    }
    char name[80];
    snprintf(name, sizeof name, "attention, T %d at %d, %s", T, P, !ratio ? "window" : ratio == 1 ? "latents 1:1" : "latents 2:1");
    result(name, out, want, 4e-3, us);   // (f16 keys and probabilities)
    for (void* p : { (void*)dm, (void*)dq, (void*)ds, (void*)out, (void*)part, (void*)dr, (void*)dp, (void*)dsel })
        cudaFree(p);
}

static void sums(int T, int nr) {   // a lot of nr rows over T tokens, then rows added
    vector<int> tok, start, ent;
    const auto yd = rnd((size_t)nr * D), wts = rnd((size_t)T * TOPK), z = rnd((size_t)T * D);
    vector<double> want(z.begin(), z.end());
    for (int r = 0; r < nr; r++) {
        const int a = (int)((int64_t)r * T * TOPK / nr), t = a / TOPK;
        if (tok.empty() || tok.back() != t) {
            tok.push_back(t);
            start.push_back(r);
        }
        ent.push_back(a);
        ent.push_back(r);
        for (int d = 0; d < D; d++)
            want[(size_t)t * D + d] += (double)wts[a] * yd[(size_t)r * D + d];
    }
    start.push_back(nr);
    float *dy = up(yd), *dw = up(wts), *dz = up(z);
    int *dt = up(tok), *ds = up(start), *de = up(ent);
    dsf_lot_sum(dy, dt, ds, de, dw, dz, (int)tok.size(), st);
    result("lot sum", dz, want, 1e-5, 0);
    for (size_t u = 0; u < tok.size(); u++)
        for (int d = 0; d < D; d++)
            want[(size_t)tok[u] * D + d] += yd[u * D + d];
    dsf_add_rows(dz, dy, dt, (int)tok.size(), st);
    result("added rows", dz, want, 1e-5, 0);
}

}   // namespace dsf

int main() {
    for (int T : { 1, 16, 40, 100, 256 })
        for (int ratio : { 0, 1, 2 })
            dsf::attention(T, T == 40 ? 5 : 3000, ratio);
    dsf::sums(300, 900);
    printf("failures: %d\n", dsf::failures);
    return dsf::failures != 0;
}
