// f32 CPU reference forward for QFN (qwen4exp), per RUNTIME.md 2.1.
// Plain loops, weights dequantized row by row through the fbop scalar decoders.
//   fbref <manifest> test <golden.txt> [dbg=1] [dump=1]   teacher-forced argmax vs oracle goldens
//   fbref <manifest> gen <id,id,...> <n> [dbg=1] [dump=1] greedy decode (prefill, then one token per step)
//   fbref <manifest> deq <tensor> <row>                   one dequantized row
// dbg=1 prints per-layer residual / router stats, dump=1 named intermediates (per-tensor sums)
#define FB_ISA FB_SCALAR
#define FB_NS fbm
#include "../src/formats/all.h"
#include "model.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

using namespace fb;
using namespace fbm;
using fbr::Tensor;

// a thread pool for parallel loops: pfor(n, f) runs f(0 .. n - 1) on every thread, the caller's included
struct Pool {
    vector<thread> th;
    mutex mu;
    condition_variable go, done;
    const function<void(int)>* fn = nullptr;   // the current loop's body
    atomic<int> next{ 0 };                     // its next index
    int n = 0;                                 // its indices
    int gen = 0;                               // loops started
    int left = 0;                              // threads not done with the current loop
    bool quit = false;

    explicit Pool(int nt) {
        for (int i = 1; i < nt; i++)
            th.emplace_back([this] { loop(); });
    }

    ~Pool() {
        {
            lock_guard l(mu);
            quit = true;
        }

        go.notify_all();
        for (auto& t : th)
            t.join();
    }

    void work() {
        for (int i; (i = next.fetch_add(1)) < n;)
            (*fn)(i);
    }

    void loop() {
        for (int seen = 0;;) {
            {
                unique_lock l(mu);
                go.wait(l, [&] { return quit || gen != seen; });
                if (quit)
                    return;

                seen = gen;
            }

            work();
            {
                lock_guard l(mu);
                if (--left == 0)
                    done.notify_one();
            }
        }
    }

    void pfor(int count, const function<void(int)>& f) {
        if (count <= 1 || th.empty()) {
            for (int i = 0; i < count; i++)
                f(i);
            return;
        }

        {
            lock_guard l(mu);
            fn = &f;
            n = count;
            next = 0;
            left = (int)th.size();
            gen++;
        }

        go.notify_all();
        work();
        unique_lock l(mu);
        done.wait(l, [&] { return left == 0; });
    }
};
static Pool* g_pool;

static int g_dbg = 0, g_dump = 0;

static void stats(const char* what, int L, const float* v, size_t n) {
    double ss = 0, mx = 0;
    for (size_t i = 0; i < n; i++) {
        ss += (double)v[i] * v[i];
        mx = std::max(mx, (double)std::fabs(v[i]));
    }

    printf("  %-8s L%-2d rms %.4g max %.4g\n", what, L, std::sqrt(ss / n), mx);
}

// sum and first values of named intermediates, comparable with llama-eval-callback's output
static void dump(const char* name, int L, const float* v, size_t n) {
    if (!g_dump)
        return;

    double s = 0;
    for (size_t i = 0; i < n; i++)
        s += v[i];
    printf("DUMP %s-%d sum=%.6f first %.6f %.6f %.6f\n", name, L, s, v[0], v[1], v[2]);
}

static void deq(Type t, const uint8_t* row, int n, float* out) {
    with_type(t, [&]<class T>() {
        for (int k = 0; k < n; k += 32) {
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

static vector<float> deq_all(const Tensor& t) {
    size_t n = (size_t)t.ne[0] * t.ne[1] * t.ne[2];
    vector<float> v(n);
    if (t.type == T_F32)
        memcpy(v.data(), t.data, n * 4);
    else
        deq(t.type, t.data, (int)n, v.data());
    return v;
}

static float dot(const float* a, const float* b, int n) {
    float s = 0;
    for (int i = 0; i < n; i++)
        s += a[i] * b[i];
    return s;
}

// Y[m][n] = sum_k X[m][k] W[row0 + n][k], n < N; Y has row stride N
static void mm(const Tensor& W, const float* X, int M, float* Y, int N = -1, int64_t row0 = 0, bool par = true) {
    const int Kd = (int)W.ne[0];
    if (N < 0)
        N = (int)W.ne[1];
    const size_t rb = W.nb1();
    const int CH = 16;   // rows per work item
    auto body = [&](int c) {
        thread_local vector<float> w;
        w.resize(Kd);
        for (int n = c * CH; n < std::min(N, (c + 1) * CH); n++) {
            deq(W.type, W.data + (row0 + n) * rb, Kd, w.data());
            for (int m = 0; m < M; m++)
                Y[(size_t)m * N + n] = dot(w.data(), X + (size_t)m * Kd, Kd);
        }
    };

    int chunks = (N + CH - 1) / CH;
    if (par) {
        g_pool->pfor(chunks, body);
    } else {
        for (int c = 0; c < chunks; c++)
            body(c);
    }
}

// no exp overflow (inf / inf is not safe under /fp:fast)
static inline float sigm(float x) {
    if (x >= 0)
        return 1.0f / (1.0f + std::exp(-x));

    float e = std::exp(x);
    return e / (1.0f + e);
}

static inline float silu(float x) {
    return x * sigm(x);
}
static inline float softplus(float x) {
    return x > 20 ? x : std::log1p(std::exp(x));
}

static float g_eps = 1e-6f;

static void rmsnorm(const float* x, const float* w, float* y, int n) {
    double ss = 0;
    for (int i = 0; i < n; i++)
        ss += (double)x[i] * x[i];
    float r = (float)(1.0 / std::sqrt(ss / n + g_eps));
    for (int i = 0; i < n; i++)
        y[i] = x[i] * r * (w ? w[i] : 1.0f);
}

static void l2norm(float* x, int n) {
    double ss = 0;
    for (int i = 0; i < n; i++)
        ss += (double)x[i] * x[i];
    float r = (float)(1.0 / std::sqrt(ss + 1e-6));
    for (int i = 0; i < n; i++)
        x[i] *= r;
}

constexpr int D = 2560, NB = 4, DR = D * NB, NL = 48, NE = 512, TOPK = 10, FF = 640;
constexpr int GK = 16, GV = 48, GD = 128, QKV = 2 * GK * GD + GV * GD;   // GDN
constexpr int AH = 24, AKV = 2, AD = 256, RD = 64;                       // QSA
constexpr int IBLK = 4, ITOP = 512, IH = 4, ID = 128;                    // its indexer: block tokens, blocks kept, heads, head size

// a sequence's state
struct Seq {
    vector<int> toks;
    vector<vector<float>> S, conv, Kc, Vc;   // per layer: GDN state / conv tail, QSA K/V cache
    vector<vector<float>> Ik;                // per layer: the indexer's raw keys
    vector<float> ngu;                       // n-gram conv inputs (u), all positions
    Seq() : S(NL), conv(NL), Kc(NL), Vc(NL), Ik(NL) {}
};

struct Ref {
    fbr::Model& m;
    int ple_layer;   // the layer with the n-gram branch
    float rope_base;
    vector<uint64_t> mult, off, vsz;   // n-gram hash: multipliers of tokens t, t - 1, t - 2; per head its first row, rows
    int pad;                           // n-gram hash: the token before a sequence start (EOS)

    explicit Ref(fbr::Model& model) : m(model) {
        ple_layer = (int)m.hpi("qwen4exp.ple.layers");
        rope_base = (float)m.hpf("qwen4exp.rope.freq_base");
        g_eps = (float)m.hpf("qwen4exp.attention.layer_norm_rms_epsilon");
        for (int i = 0; i < 3; i++)
            mult.push_back((uint64_t)m.hpi("qwen4exp.ple.layer_multipliers", i));
        for (int i = 0; i < 16; i++)
            off.push_back((uint64_t)m.hpi("qwen4exp.ple.head_offsets", i));
        for (int i = 0; i < 16; i++)
            vsz.push_back((uint64_t)m.hpi("qwen4exp.ple.head_vocab_sizes", i));
        pad = (int)m.hpi("qwen4exp.ple.eos_token_id");
    }

    const Tensor& W(int L, const char* n) const { return m.get("blk." + to_string(L) + "." + n); }

    // GR read: x = mean_c(G_c * Rh_c), s = 2 sigmoid(Ww vec(Rh) / 4); prefix "blk.L.hc_attn_" / "output_hc_"
    void gr_read(const string& p, const float* R, int T, float* x, float* s) {
        const float* g = m.get(p + "norm.weight").f32();
        vector<float> Rh((size_t)T * DR), a((size_t)T * 320), G((size_t)T * DR);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < NB; c++)
                rmsnorm(R + (size_t)t * DR + c * D, g + c * D, Rh.data() + (size_t)t * DR + c * D, D);
        mm(m.get(p + "down.weight"), Rh.data(), T, a.data());
        for (auto& v : a)
            v = silu(v / NB);
        mm(m.get(p + "up.weight"), a.data(), T, G.data());
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < D; i++) {
                float acc = 0;
                for (int c = 0; c < NB; c++)
                    acc += sigm(G[(size_t)t * DR + c * D + i]) * Rh[(size_t)t * DR + c * D + i];
                x[(size_t)t * D + i] = acc / NB;
            }
        }

        if (s) {
            mm(m.get(p + "inject.weight"), Rh.data(), T, s);
            for (int i = 0; i < T * NB; i++)
                s[i] = 2 * sigm(s[i] / NB);
        }
    }

    static void gr_write(float* R, const float* s, const float* y, int T) {
        for (int t = 0; t < T; t++)
            for (int c = 0; c < NB; c++)
                for (int i = 0; i < D; i++)
                    R[(size_t)t * DR + c * D + i] += s[t * NB + c] * y[(size_t)t * D + i];
    }

    void gdn(int L, Seq& sq, const float* x, int T, float* y) {
        vector<float> qkv((size_t)T * QKV), z((size_t)T * GV * GD), b((size_t)T * GV), a((size_t)T * GV);
        mm(W(L, "attn_qkv.weight"), x, T, qkv.data());
        mm(W(L, "attn_gate.weight"), x, T, z.data());
        mm(W(L, "ssm_beta.weight"), x, T, b.data());
        mm(W(L, "ssm_alpha.weight"), x, T, a.data());
        dump("linear_attn_qkv_mixed", L, qkv.data(), qkv.size());
        dump("z", L, z.data(), z.size());
        dump("beta", L, b.data(), b.size());
        dump("alpha", L, a.data(), a.size());
        const float* cw = W(L, "ssm_conv1d.weight").f32();
        const float* A = W(L, "ssm_a").f32();
        const float* dtb = W(L, "ssm_dt.bias").f32();
        const float* nw = W(L, "ssm_norm.weight").f32();

        // the causal conv over q | k | v, then SiLU and the L2 norm of the q and k heads
        auto& tail = sq.conv[L];
        if (tail.empty())
            tail.assign(3 * QKV, 0.0f);
        for (int t = 0; t < T; t++) {
            float* v = qkv.data() + (size_t)t * QKV;
            for (int c = 0; c < QKV; c++) {
                float in = v[c];
                float o = cw[c * 4 + 0] * tail[c] + cw[c * 4 + 1] * tail[QKV + c] + cw[c * 4 + 2] * tail[2 * QKV + c] + cw[c * 4 + 3] * in;
                tail[c] = tail[QKV + c];
                tail[QKV + c] = tail[2 * QKV + c];
                tail[2 * QKV + c] = in;
                v[c] = silu(o);
            }
        }

        dump("conv_output_silu", L, qkv.data(), qkv.size());
        for (int t = 0; t < T; t++)
            for (int h = 0; h < 2 * GK; h++)
                l2norm(qkv.data() + (size_t)t * QKV + h * GD, GD);

        // the delta rule per v head
        vector<float> yraw(g_dump ? (size_t)T * GV * GD : 0), ynorm(yraw.size());
        auto& S = sq.S[L];
        if (S.empty())
            S.assign((size_t)GV * GD * GD, 0.0f);
        vector<float> yo((size_t)T * GV * GD);
        g_pool->pfor(GV, [&](int h) {
            int kh = h % GK;   // the GGUF stores V heads tiled over the K heads
            float* Sh = S.data() + (size_t)h * GD * GD;
            float mem[GD], e[GD];
            for (int t = 0; t < T; t++) {
                const float* v = qkv.data() + (size_t)t * QKV;
                const float* q = v + kh * GD;
                const float* k = v + GK * GD + kh * GD;
                const float* vv = v + 2 * GK * GD + h * GD;
                float beta = sigm(b[(size_t)t * GV + h]);
                float alpha = std::exp(A[h] * softplus(a[(size_t)t * GV + h] + dtb[h]));
                for (int i = 0; i < GD * GD; i++)
                    Sh[i] *= alpha;
                for (int j = 0; j < GD; j++)
                    mem[j] = 0;
                for (int i = 0; i < GD; i++)
                    for (int j = 0; j < GD; j++)
                        mem[j] += Sh[i * GD + j] * k[i];
                for (int j = 0; j < GD; j++)
                    e[j] = (vv[j] - mem[j]) * beta;
                for (int i = 0; i < GD; i++)
                    for (int j = 0; j < GD; j++)
                        Sh[i * GD + j] += k[i] * e[j];
                float* o = yo.data() + (size_t)t * GV * GD + h * GD;
                for (int j = 0; j < GD; j++)
                    o[j] = 0;
                for (int i = 0; i < GD; i++)
                    for (int j = 0; j < GD; j++)
                        o[j] += Sh[i * GD + j] * q[i];
                // q scale 1/sqrt(d_k): not in the paper's equations, and it matters because small early outputs
                // sit below the RMSNorm eps
                for (int j = 0; j < GD; j++)
                    o[j] *= 1.0f / std::sqrt((float)GD);
                if (g_dump)
                    memcpy(yraw.data() + (size_t)t * GV * GD + h * GD, o, GD * 4);
                if (g_dump)
                    rmsnorm(o, nullptr, ynorm.data() + (size_t)t * GV * GD + h * GD, GD);
                rmsnorm(o, nw, o, GD);
                for (int j = 0; j < GD; j++)
                    o[j] *= sigm(z[(size_t)t * GV * GD + h * GD + j]);
            }
        });

        if (g_dump) {
            dump("attn_output", L, yraw.data(), yraw.size());
            dump("norm", L, ynorm.data(), ynorm.size());
        }

        dump("final_output", L, yo.data(), yo.size());
        mm(W(L, "ssm_out.weight"), yo.data(), T, y);
        dump("linear_attn_out", L, y, (size_t)T * D);
    }

    void rope(float* v, int pos) const {
        for (int i = 0; i < RD / 2; i++) {
            float th = pos * std::pow(rope_base, -2.0f * i / RD), c = std::cos(th), s = std::sin(th);
            int a = i, b = i + RD / 2;
            float x0 = v[a], x1 = v[b];
            v[a] = x0 * c - x1 * s;
            v[b] = x1 * c + x0 * s;
        }
    }

    void qsa(int L, Seq& sq, const float* x, int T, float* y) {
        const int p0 = (int)sq.toks.size();
        vector<float> qg((size_t)T * AH * AD * 2), k((size_t)T * AKV * AD), v((size_t)T * AKV * AD);
        mm(W(L, "attn_q.weight"), x, T, qg.data());
        mm(W(L, "attn_k.weight"), x, T, k.data());
        mm(W(L, "attn_v.weight"), x, T, v.data());
        const float* qn = W(L, "attn_q_norm.weight").f32();
        const float* kn = W(L, "attn_k_norm.weight").f32();

        // q and k normed and rotated, the gates apart, k and v into the cache
        vector<float> q((size_t)T * AH * AD), g((size_t)T * AH * AD);
        for (int t = 0; t < T; t++) {
            for (int h = 0; h < AH; h++) {
                const float* src = qg.data() + (size_t)t * AH * AD * 2;
                const float* qs = src + h * 2 * AD;   // per head [q | gate]
                const float* gs = src + h * 2 * AD + AD;
                float* qd = q.data() + ((size_t)t * AH + h) * AD;
                rmsnorm(qs, qn, qd, AD);
                rope(qd, p0 + t);
                memcpy(g.data() + ((size_t)t * AH + h) * AD, gs, AD * 4);
            }

            for (int h = 0; h < AKV; h++) {
                float* kd = k.data() + ((size_t)t * AKV + h) * AD;
                rmsnorm(kd, kn, kd, AD);
                rope(kd, p0 + t);
            }
        }

        auto& Kc = sq.Kc[L];
        auto& Vc = sq.Vc[L];
        Kc.insert(Kc.end(), k.begin(), k.end());
        Vc.insert(Vc.end(), v.begin(), v.end());

        // the indexer: its raw keys into the cache. A query past ITOP complete blocks keeps the ITOP blocks it scores
        // best (the sum over heads of relu(q_h . key); ties to the earlier block) and its incomplete tail. A block's key:
        // the mean of its raw keys, normed, rotated at its first position
        vector<float> qi((size_t)T * IH * ID), ki((size_t)T * ID);
        mm(W(L, "indexer.q_proj.weight"), x, T, qi.data());
        mm(W(L, "indexer.k_proj.weight"), x, T, ki.data());
        auto& Ik = sq.Ik[L];
        Ik.insert(Ik.end(), ki.begin(), ki.end());
        const float* iqn = W(L, "indexer.q_norm.weight").f32();
        const float* ikn = W(L, "indexer.k_norm.weight").f32();
        vector<float> bk;              // the block keys so far
        vector<vector<int>> keep(T);   // per query: the positions it attends to (empty: all)
        for (int t = 0; t < T; t++) {
            const int p = p0 + t, nb = (p + 1) / IBLK;
            if (nb <= ITOP)
                continue;
            while ((int)bk.size() < nb * ID) {
                const int b = (int)bk.size() / ID;
                vector<float> m(ID, 0.0f);
                for (int r = 0; r < IBLK; r++)
                    for (int i = 0; i < ID; i++)
                        m[i] += Ik[(size_t)(b * IBLK + r) * ID + i] / IBLK;
                rmsnorm(m.data(), ikn, m.data(), ID);
                rope(m.data(), b * IBLK);
                bk.insert(bk.end(), m.begin(), m.end());
            }

            float qh[IH * ID];
            for (int h = 0; h < IH; h++) {
                rmsnorm(qi.data() + ((size_t)t * IH + h) * ID, iqn, qh + h * ID, ID);
                rope(qh + h * ID, p);
            }

            vector<pair<float, int>> s(nb);
            for (int b = 0; b < nb; b++) {
                float v = 0;
                for (int h = 0; h < IH; h++)
                    v += std::max(0.0f, dot(qh + h * ID, bk.data() + (size_t)b * ID, ID));
                s[b] = { -v, b };
            }

            std::partial_sort(s.begin(), s.begin() + ITOP, s.end());
            vector<int> blk(ITOP);
            for (int i = 0; i < ITOP; i++)
                blk[i] = s[i].second;
            std::sort(blk.begin(), blk.end());
            for (int b : blk)
                for (int r = 0; r < IBLK; r++)
                    keep[t].push_back(b * IBLK + r);
            for (int j = nb * IBLK; j <= p; j++)
                keep[t].push_back(j);
        }

        // causal attention per (token, head) over its keys, gated
        vector<float> o((size_t)T * AH * AD);
        const float scale = 1.0f / std::sqrt((float)AD);
        g_pool->pfor(T * AH, [&](int th) {
            const int t = th / AH, h = th % AH, kvh = h / (AH / AKV), n = keep[t].empty() ? p0 + t + 1 : (int)keep[t].size();
            auto key = [&](int j) { return keep[t].empty() ? j : keep[t][j]; };   // the j-th key's position
            const float* qv = q.data() + ((size_t)t * AH + h) * AD;
            vector<float> sc(n);
            float mx = -1e30f;
            for (int j = 0; j < n; j++) {
                sc[j] = dot(qv, Kc.data() + ((size_t)key(j) * AKV + kvh) * AD, AD) * scale;
                mx = std::max(mx, sc[j]);
            }

            double sum = 0;
            for (int j = 0; j < n; j++) {
                sc[j] = std::exp(sc[j] - mx);
                sum += sc[j];
            }

            float* od = o.data() + ((size_t)t * AH + h) * AD;
            for (int d = 0; d < AD; d++)
                od[d] = 0;
            for (int j = 0; j < n; j++) {
                const float* vv = Vc.data() + ((size_t)key(j) * AKV + kvh) * AD;
                float w = (float)(sc[j] / sum);
                for (int d = 0; d < AD; d++)
                    od[d] += w * vv[d];
            }

            const float* gd = g.data() + ((size_t)t * AH + h) * AD;
            for (int d = 0; d < AD; d++)
                od[d] *= sigm(gd[d]);
        });

        dump("attn_gated", L, o.data(), o.size());
        mm(W(L, "attn_output.weight"), o.data(), T, y);
        dump("attn_output", L, y, (size_t)T * D);
    }

    void moe(int L, const float* x, int T, float* y) {
        // routing: the top 10 experts per token, softmax weights over them
        vector<float> lg((size_t)T * NE);
        mm(W(L, "ffn_gate_inp.weight"), x, T, lg.data());
        vector<vector<pair<int, float>>> rows(NE);   // per expert: (token, weight)
        double mass = 0;
        for (int t = 0; t < T; t++) {
            float* l = lg.data() + (size_t)t * NE;
            int idx[NE];
            for (int e = 0; e < NE; e++)
                idx[e] = e;
            std::partial_sort(idx, idx + TOPK, idx + NE, [&](int a, int b) { return l[a] > l[b]; });
            float mx = l[idx[0]], sum = 0, w[TOPK], all = 0;
            for (int i = 0; i < TOPK; i++)
                sum += w[i] = std::exp(l[idx[i]] - mx);
            for (int e = 0; e < NE; e++)
                all += std::exp(l[e] - mx);
            mass += sum / all;
            for (int i = 0; i < TOPK; i++)
                rows[idx[i]].push_back({ t, w[i] / sum });
        }

        if (g_dbg)
            printf("  router   L%-2d top10 mass %.3f\n", L, mass / T);

        // the routed experts, each over its tokens
        vector<int> used;
        for (int e = 0; e < NE; e++)
            if (!rows[e].empty())
                used.push_back(e);
        const Tensor &Wg = W(L, "ffn_gate_exps.weight"), &Wu = W(L, "ffn_up_exps.weight"), &Wd = W(L, "ffn_down_exps.weight");
        vector<vector<float>> out(used.size());
        g_pool->pfor((int)used.size(), [&](int u) {
            int e = used[u], M = (int)rows[e].size();
            vector<float> xe((size_t)M * D), hg((size_t)M * FF), hu((size_t)M * FF);
            for (int i = 0; i < M; i++)
                memcpy(xe.data() + (size_t)i * D, x + (size_t)rows[e][i].first * D, D * 4);
            mm(Wg, xe.data(), M, hg.data(), FF, (int64_t)e * FF, false);
            mm(Wu, xe.data(), M, hu.data(), FF, (int64_t)e * FF, false);
            for (size_t i = 0; i < hg.size(); i++)
                hg[i] = silu(hg[i]) * hu[i];
            out[u].resize((size_t)M * D);
            mm(Wd, hg.data(), M, out[u].data(), D, (int64_t)e * D, false);
        });

        memset(y, 0, (size_t)T * D * 4);
        dump("ffn_moe_logits", L, lg.data(), lg.size());
        for (size_t u = 0; u < used.size(); u++) {
            auto& r = rows[used[u]];
            for (size_t i = 0; i < r.size(); i++)
                for (int d = 0; d < D; d++)
                    y[(size_t)r[i].first * D + d] += r[i].second * out[u][i * D + d];
        }

        // the shared expert, gated
        vector<float> sg = deq_all(W(L, "ffn_gate_inp_shexp.weight")), hg((size_t)T * FF), hu((size_t)T * FF), ys((size_t)T * D);
        mm(W(L, "ffn_gate_shexp.weight"), x, T, hg.data());
        mm(W(L, "ffn_up_shexp.weight"), x, T, hu.data());
        for (size_t i = 0; i < hg.size(); i++)
            hg[i] = silu(hg[i]) * hu[i];
        mm(W(L, "ffn_down_shexp.weight"), hg.data(), T, ys.data());
        for (int t = 0; t < T; t++) {
            float gt = sigm(dot(sg.data(), x + (size_t)t * D, D));
            for (int d = 0; d < D; d++)
                y[(size_t)t * D + d] += gt * ys[(size_t)t * D + d];
        }

        dump("ffn_out", L, y, (size_t)T * D);
    }

    void ngram(int L, Seq& sq, const int* tok, int T, float* R) {
        const int p0 = (int)sq.toks.size();
        auto at = [&](int p) { return p < 0 ? pad : p < p0 ? sq.toks[p] : tok[p - p0]; };
        const Tensor& tab = m.get("per_layer_token_embd.weight");
        const int ED = (int)tab.ne[0];

        // the embeddings: 16 hash heads per token
        vector<float> e((size_t)T * D);
        for (int t = 0; t < T; t++) {
            int p = p0 + t;

            // window t, t-1, t-2; an EOS (or the sequence start) cuts everything at or before it
            uint64_t c0 = (uint64_t)at(p), c1 = (uint64_t)at(p - 1), c2 = c1 == (uint64_t)pad ? pad : (uint64_t)at(p - 2);
            uint64_t mix2 = (c0 * mult[0]) ^ (c1 * mult[1]);
            uint64_t mix3 = mix2 ^ (c2 * mult[2]);
            for (int h = 0; h < 16; h++) {
                uint64_t row = off[h] + (h >= 8 ? mix3 : mix2) % vsz[h];
                deq(tab.type, tab.row((int64_t)row), ED, e.data() + (size_t)t * D + h * ED);
            }
        }

        // the gate per branch, the gated values and their normed conv inputs
        vector<float> v((size_t)T * D), kk((size_t)T * DR);
        mm(W(L, "ple_value.weight"), e.data(), T, v.data());
        mm(W(L, "ple_key.weight"), e.data(), T, kk.data());
        const float* nq = W(L, "ple_norm_query.weight").f32();
        const float* nk = W(L, "ple_norm_key.weight").f32();
        const float* nc = W(L, "ple_norm_conv.weight").f32();
        vector<float> cw = deq_all(W(L, "ple_conv1d.weight"));
        vector<float> vt((size_t)T * DR), hq(D), kn(D);
        sq.ngu.resize((size_t)(p0 + T) * DR);
        double as = 0, as2 = 0;
        for (int t = 0; t < T; t++) {
            for (int c = 0; c < NB; c++) {
                rmsnorm(R + (size_t)t * DR + c * D, nq + c * D, hq.data(), D);
                rmsnorm(kk.data() + (size_t)t * DR + c * D, nk + c * D, kn.data(), D);
                float sc = dot(hq.data(), kn.data(), D) / std::sqrt((float)D);
                float al = sigm((sc < 0 ? -1.0f : 1.0f) * std::sqrt(std::max(std::fabs(sc), 1e-6f)));   // signed sqrt
                as += al;
                as2 += al * al;
                float* vc = vt.data() + (size_t)t * DR + c * D;
                for (int i = 0; i < D; i++)
                    vc[i] = al * v[(size_t)t * D + i];
                rmsnorm(vc, nc + c * D, sq.ngu.data() + (size_t)(p0 + t) * DR + c * D, D);
            }
        }

        if (g_dbg) {
            double n = T * NB, mu = as / n;
            printf("  ngram gate mean %.3f std %.3f\n", mu, std::sqrt(std::max(0.0, as2 / n - mu * mu)));
        }

        // the dilated causal conv
        const int dl = 3;   // dilation = n-gram size
        for (int t = 0; t < T; t++) {
            int p = p0 + t;
            for (int ch = 0; ch < DR; ch++) {
                float o = 0;
                for (int j = 0; j < 4; j++) {
                    int q = p - (3 - j) * dl;
                    if (q >= 0)
                        o += cw[ch * 4 + j] * sq.ngu[(size_t)q * DR + ch];
                }

                R[(size_t)t * DR + ch] += silu(o) + vt[(size_t)t * DR + ch];
            }
        }
    }

    // runs T new tokens; logits for positions [T - nlog, T) into lo (nlog x vocab)
    void forward(Seq& sq, const int* tok, int T, int nlog, vector<float>& lo) {
        const Tensor& emb = m.get("token_embd.weight");
        vector<float> R((size_t)T * DR), x((size_t)T * D), y((size_t)T * D), s((size_t)T * NB);
        for (int t = 0; t < T; t++) {
            deq(emb.type, emb.row(tok[t]), D, R.data() + (size_t)t * DR);
            for (int c = 1; c < NB; c++)
                memcpy(R.data() + (size_t)t * DR + c * D, R.data() + (size_t)t * DR, D * 4);
        }

        dump("hc_init", -1, R.data(), R.size());
        for (int L = 0; L < NL; L++) {
            if (L == ple_layer) {
                ngram(L, sq, tok, T, R.data());
                dump("ple_out", L, R.data(), R.size());
            }

            string b = "blk." + to_string(L) + ".";
            gr_read(b + "hc_attn_", R.data(), T, x.data(), s.data());
            dump("hc_mixed", L, x.data(), x.size());
            dump("hc_inject", L, s.data(), s.size());
            if (L % 4 == 3)
                qsa(L, sq, x.data(), T, y.data());
            else
                gdn(L, sq, x.data(), T, y.data());
            gr_write(R.data(), s.data(), y.data(), T);
            dump("hc_combine_attn", L, R.data(), R.size());
            gr_read(b + "hc_ffn_", R.data(), T, x.data(), s.data());
            dump("hc_mixed_ffn", L, x.data(), x.size());
            if (g_dbg)
                stats("mixer", L, y.data(), y.size());
            moe(L, x.data(), T, y.data());
            gr_write(R.data(), s.data(), y.data(), T);
            dump("l_last", L, R.data(), R.size());
            if (g_dbg) {
                stats("moe", L, y.data(), y.size());
                stats("R", L, R.data(), R.size());
                printf("  s %.3f %.3f %.3f %.3f\n", s[0], s[1], s[2], s[3]);
            }
        }

        gr_read("output_hc_", R.data() + (size_t)(T - nlog) * DR, nlog, x.data(), nullptr);
        const Tensor& out = m.get("output.weight");
        lo.resize((size_t)nlog * out.ne[1]);
        dump("result_norm", -1, x.data(), (size_t)nlog * D);
        mm(out, x.data(), nlog, lo.data());
        dump("result_output", -1, lo.data(), lo.size());
        sq.toks.insert(sq.toks.end(), tok, tok + T);
    }
};

static int argmax(const float* v, int n) {
    return (int)(std::max_element(v, v + n) - v);
}
static double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: fbref <manifest> test <golden.txt> | gen <ids> <n> | deq <tensor> <row> [dbg=1] [dump=1]\n");
        return 1;
    }

    for (int i = 0; i < 65536; i++)
        g_f16[i] = f16_soft((uint16_t)i);
    for (int i = 3; i < argc; i++) {
        if (!strcmp(argv[i], "dbg=1"))
            g_dbg = 1;
        if (!strcmp(argv[i], "dump=1"))
            g_dump = 1;
    }

    fbr::Model model;
    if (!model.load(argv[1], true))
        return 1;

    Pool pool(std::max(1u, thread::hardware_concurrency()));
    g_pool = &pool;
    Ref ref(model);
    const int V = (int)model.get("output.weight").ne[1];
    string mode = argv[2];

    if (mode == "deq") {   // fbref <manifest> deq <tensor> <row>: one dequantized row, for checking the decoders
        const Tensor& t = model.get(argv[3]);
        vector<float> r(t.ne[0]);
        deq(t.type, t.row(atoll(argv[4])), (int)t.ne[0], r.data());
        for (float v : r)
            printf("%.9g\n", v);
        return 0;
    }

    if (mode == "test") {
        std::ifstream in(argv[3]);
        int total = 0, agree = 0, cs = 0;
        for (string line; std::getline(in, line);) {
            std::istringstream s(line);
            int np, ng;
            if (!(s >> np >> ng))
                continue;

            vector<int> ids(np + ng);
            for (auto& v : ids)
                s >> v;
            Seq sq;
            vector<float> lo;
            double t0 = now();
            ref.forward(sq, ids.data(), np + ng - 1, ng, lo);
            int a = 0, first = -1;
            double nll = 0;
            for (int i = 0; i < ng; i++) {
                int am = argmax(lo.data() + (size_t)i * V, V);
                const float* lv = lo.data() + (size_t)i * V;
                double se = 0;
                for (int j = 0; j < V; j++)
                    se += std::exp((double)lv[j] - lv[am]);
                nll += std::log(se) - (lv[ids[np + i]] - lv[am]);
                if (g_dbg) {
                    const float* l = lo.data() + (size_t)i * V;
                    vector<int> ix(V);
                    for (int j = 0; j < V; j++)
                        ix[j] = j;
                    std::partial_sort(ix.begin(), ix.begin() + 5, ix.end(), [&](int x, int y) { return l[x] > l[y]; });
                    printf("  pos %d want %d top %d(%.2f) %d(%.2f) %d(%.2f) %d(%.2f) %d(%.2f)\n", i, ids[np + i], ix[0], l[ix[0]], ix[1],
                           l[ix[1]], ix[2], l[ix[2]], ix[3], l[ix[3]], ix[4], l[ix[4]]);
                }

                if (am == ids[np + i])
                    a++;
                else if (first < 0)
                    first = i;
            }

            printf("case %d: %d prompt + %d gen tokens, argmax agrees %d/%d, first miss %d, nll %.3f (%.1f s)\n", cs++, np, ng, a, ng,
                   first, nll / ng, now() - t0);
            fflush(stdout);
            total += ng;
            agree += a;
        }

        printf("total agreement %d/%d = %.1f%%\n", agree, total, 100.0 * agree / std::max(1, total));
    } else if (mode == "gen") {
        vector<int> ids;
        for (std::istringstream s(argv[3]); s.good();) {   // "id,id,..."
            int v;
            char c;
            if (s >> v)
                ids.push_back(v);
            s >> c;
        }

        int n = argc > 4 ? atoi(argv[4]) : 16;
        Seq sq;
        vector<float> lo;
        double t0 = now();
        ref.forward(sq, ids.data(), (int)ids.size(), 1, lo);
        printf("prefill %zu tokens %.1f s\n", ids.size(), now() - t0);
        for (int i = 0; i < n; i++) {
            int t = argmax(lo.data(), V);
            printf("%d%s", t, i + 1 < n ? "," : "\n");
            fflush(stdout);
            ref.forward(sq, &t, 1, 1, lo);
        }

        printf("decode %.2f s/token\n", (now() - t0) / std::max(1, n));
    }

    return 0;
}
