#define FB_ISA FB_SCALAR
#define FB_NS fbm
#include "formats/all.h"
#include "cpu.h"
#include "profiler.h"
#ifndef _WIN32
#include <sys/stat.h>
#endif
#include <chrono>
#include <condition_variable>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

using namespace fb;
using namespace fbm;

// the command line (usage() lists the options)
struct Opts {
    int M = 64, N = 2048, K = 4096;   // the timed problem
    int threads = 1;
    int vM = 37, vN = 256, vK = 512;      // the verification problem
    int kc = 0, mc = 0;                   // K block / row block of the packed paths (0: the path's)
    double min_time = 0.2;                // seconds of timing per kernel
    double prof_time = 2.0;               // seconds of sampling per kernel (--profile)
    vector<string> w, a, o = { "f32" };   // weight, activation and output types (empty: all)
    vector<string> isa, path;             // ISAs and compute paths (empty: all)
    bool list = false;                    // list the kernels and exit
    bool verify = true, verify_only = false;
    bool profile = false;
};

static vector<string> split(const string& s) {
    vector<string> r;
    size_t p = 0;
    while (p <= s.size()) {
        size_t e = s.find(',', p);
        if (e == string::npos)
            e = s.size();
        if (e > p)
            r.push_back(s.substr(p, e - p));
        p = e + 1;
    }

    return r;
}

static bool ieq(const string& a, const char* b) {
    return _stricmp(a.c_str(), b) == 0;
}

static bool pick(const vector<string>& f, const char* name) {
    if (f.empty())
        return true;

    for (auto& s : f)
        if (ieq(s, "all") || ieq(s, name))
            return true;
    return false;
}

static void usage() {
    printf("fbop - GEMM kernel bench: C[MxN] = A[MxK] * W[NxK]^T\n"
           "  -m M -n N -k K     problem size (default 64 2048 4096; N%%64 == 0, K%%32 == 0)\n"
           "  -w types           weight types, comma separated (default all)\n"
           "  -a types           activation types: f32,f16,bf16,q8_0,q8_1,q8_K (default all)\n"
           "  -o types           output types: f32,f16,bf16,q8_0,q8_1,q8_K or all (default f32)\n"
           "  -i isas            scalar,sse4.2,avx2,avx-vnni,avx512,avx512-vnni,amx (default all)\n"
           "  -P paths           compute paths: f32,i8,bf16,amx-i8,amx-bf16 (default all)\n"
           "  -t threads         (default 1)\n"
           "  -s sec             min timing per kernel (default 0.2)\n"
           "  --kc N --mc N      K block / row block of the packed paths (default: per path)\n"
           "  --list             list kernels\n"
           "  --verify           verify only, no timing\n"
           "  --vsize MxNxK      verification problem size (default 37x256x512)\n"
           "  --no-verify        skip correctness check\n"
           "  --profile [sec]    sample each selected kernel (default 2s), write prof/<kernel>.txt\n");
}

static Opts parse(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; i++) {
        string s = argv[i];
        auto next = [&]() -> string {
            if (i + 1 >= argc) {
                usage();
                exit(1);
            }

            return argv[++i];
        };

        if (s == "-m")
            o.M = atoi(next().c_str());
        else if (s == "-n")
            o.N = atoi(next().c_str());
        else if (s == "-k")
            o.K = atoi(next().c_str());
        else if (s == "-t")
            o.threads = atoi(next().c_str());
        else if (s == "-s")
            o.min_time = atof(next().c_str());
        else if (s == "--kc")
            o.kc = atoi(next().c_str());
        else if (s == "--mc")
            o.mc = atoi(next().c_str());
        else if (s == "-w")
            o.w = split(next());
        else if (s == "-a")
            o.a = split(next());
        else if (s == "-o")
            o.o = split(next());
        else if (s == "-i")
            o.isa = split(next());
        else if (s == "-P")
            o.path = split(next());
        else if (s == "--list")
            o.list = true;
        else if (s == "--verify")
            o.verify_only = true;
        else if (s == "--no-verify")
            o.verify = false;
        else if (s == "--vsize") {
            if (sscanf(next().c_str(), "%dx%dx%d", &o.vM, &o.vN, &o.vK) != 3) {
                usage();
                exit(1);
            }
        } else if (s == "--profile") {
            o.profile = true;
            if (i + 1 < argc && atof(argv[i + 1]) > 0)
                o.prof_time = atof(argv[++i]);
        } else {
            usage();
            exit(s == "-h" || s == "--help" ? 0 : 1);
        }
    }

    if (o.N % 64 || o.K % 32 || o.M < 1 || o.vN % 256 || o.vK % 256 || o.vM < 1 || o.kc % 256 || o.kc < 0 || o.mc < 0) {
        printf("need N%%64 == 0, K%%32 == 0, M >= 1, kc%%256 == 0\n");
        exit(1);
    }

    o.threads = std::max(1, o.threads);
    return o;
}

// 64-byte aligned operand storage
template <class T> struct AlignedAlloc {
    using value_type = T;
    AlignedAlloc() = default;
    template <class U> AlignedAlloc(const AlignedAlloc<U>&) {}
    T* allocate(size_t n) { return (T*)fb_amalloc(n * sizeof(T)); }
    void deallocate(T* p, size_t) { fb_afree(p); }
    template <class U> bool operator==(const AlignedAlloc<U>&) const { return true; }
};
using Bytes = vector<uint8_t, AlignedAlloc<uint8_t>>;

static void gen_weights(Type t, uint8_t* p, int rows, int K, uint64_t seed) {
    with_type(t, [&]<class T>() {
        if constexpr (requires(uint8_t * r, int k, Rng& g) { T::gen(r, k, g); })
            for (int i = 0; i < rows; i++) {
                Rng r(seed * 1000003 + i);
                T::gen(p + i * row_bytes(t, K), K, r);
            }
    });
}

static void quant_rows(Type t, const float* x, uint8_t* p, int rows, int K) {
    with_type(t, [&]<class T>() {
        if constexpr (requires(const float* a, uint8_t* b, int n) { T::quant_ref(a, b, n); })
            for (int i = 0; i < rows; i++)
                T::quant_ref(x + (size_t)i * K, p + i * row_bytes(t, K), K);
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

struct Problem {
    int M, N, K;
    map<int, Bytes> W, A;
    vector<float> af;

    Problem(int m, int n, int k) : M(m), N(n), K(k) {
        Rng r(42);
        af.resize((size_t)M * K);
        for (float& x : af)
            x = r.gauss();
    }

    const Bytes& weights(Type t) {
        auto& v = W[t];
        if (v.empty()) {
            v.resize(N * row_bytes(t, K));
            gen_weights(t, v.data(), N, K, 7 + t);
        }

        return v;
    }

    const Bytes& acts(Type t) {
        auto& v = A[t];
        if (v.empty()) {
            v.resize(M * row_bytes(t, K));
            quant_rows(t, af.data(), v.data(), M, K);
        }

        return v;
    }
};

// persistent workers; run(f) calls f(0..n-1), index 0 on the calling thread
struct Pool {
    vector<thread> th;
    mutex mu;
    condition_variable go, done;
    const function<void(int)>* job = nullptr;
    int gen = 0, left = 0;
    bool quit = false;

    explicit Pool(int n) {
        for (int i = 1; i < n; i++)
            th.emplace_back([this, i] {
                for (int seen = 0;;) {
                    unique_lock l(mu);
                    go.wait(l, [&] { return quit || gen != seen; });
                    if (quit)
                        return;

                    seen = gen;
                    l.unlock();
                    (*job)(i);
                    l.lock();
                    if (--left == 0)
                        done.notify_one();
                }
            });
    }

    int size() const { return (int)th.size() + 1; }

    void run(const function<void(int)>& f) {
        {
            lock_guard l(mu);
            job = &f;
            left = (int)th.size();
            gen++;
        }

        go.notify_all();
        f(0);
        unique_lock l(mu);
        done.wait(l, [&] { return left == 0; });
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
};

// threads split N panels; with fewer panels than threads, rows are split too
static void run(const Kernel& k, Problem& p, Type out, Bytes& C, Pool* pool, int kc = 0, int mc = 0) {
    GemmArgs g{};
    g.M = p.M;
    g.N = p.N;
    g.K = p.K;
    g.A = p.acts(k.a).data();
    g.lda = row_bytes(k.a, p.K);
    g.W = p.weights(k.w).data();
    g.ldw = row_bytes(k.w, p.K);
    g.ldc = row_bytes(out, p.N);
    C.resize(p.M * g.ldc);
    g.C = C.data();
    g.out = out;
    g.nb = out == T_Q8_K ? 256 : 64;
    g.kc = kc;
    g.mc = mc;
    g.n0 = 0;
    g.n1 = p.N;
    g.m0 = 0;
    g.m1 = p.M;
    const int threads = pool ? pool->size() : 1, panels = p.N / g.nb;
    if (threads == 1 || panels == 0) {
        k.fn(g);
        return;
    }

    const int ns = std::min(threads, panels), ms = std::min(threads / ns, p.M);
    pool->run([&](int t) {
        if (t >= ns * ms)
            return;

        GemmArgs gt = g;
        int tn = t % ns, tm = t / ns;
        gt.n0 = panels * tn / ns * g.nb;
        gt.n1 = panels * (tn + 1) / ns * g.nb;
        gt.m0 = p.M * tm / ms;
        gt.m1 = p.M * (tm + 1) / ms;
        k.fn(gt);
    });
}

static double verify(const Kernel& k, Problem& p, Type out, Pool* pool, int kc, int mc) {
    Bytes C;
    run(k, p, out, C, pool, kc, mc);
    vector<float> wf(p.K), af(p.K), cf(p.N);
    vector<double> ref((size_t)p.M * p.N);
    double rmax = 0, emax = 0;
    for (int j = 0; j < p.N; j++) {
        deq_row(k.w, p.weights(k.w).data() + j * row_bytes(k.w, p.K), p.K, wf.data());
        for (int i = 0; i < p.M; i++) {
            deq_row(k.a, p.acts(k.a).data() + i * row_bytes(k.a, p.K), p.K, af.data());
            double s = 0;
            for (int e = 0; e < p.K; e++)
                s += (double)wf[e] * af[e];
            ref[(size_t)i * p.N + j] = s;
            rmax = std::max(rmax, fabs(s));
        }
    }

    for (int i = 0; i < p.M; i++) {
        deq_row(out, C.data() + i * row_bytes(out, p.N), p.N, cf.data());
        for (int j = 0; j < p.N; j++)
            emax = std::max(emax, fabs(cf[j] - ref[(size_t)i * p.N + j]));
    }

    return emax / std::max(rmax, 1e-30);
}

static double tolerance(const Kernel& k, Type out) {
    double t = strstr(k.path, "bf16") ? 2e-2 : 1e-3;
    if (out == T_F16)
        t += 2e-3;
    if (out == T_BF16)
        t += 1e-2;
    if (out == T_Q8_0 || out == T_Q8_1 || out == T_Q8_K)
        t += 1.5e-2;
    return t;
}

static string kname(const Kernel& k) {
    return string(kIsaNames[k.isa]) + "_" + kTypes[k.w].name + "_" + kTypes[k.a].name;
}

int main(int argc, char** argv) {
    Opts o = parse(argc, argv);
    for (int i = 0; i < 65536; i++)
        g_f16[i] = f16_soft((uint16_t)i);

    CpuInfo cpu = detect_cpu();
    printf("cpu: %s\nfeatures: %s\n", cpu.brand.c_str(), feat_string(cpu.feats).c_str());

    vector<Kernel> all(4096);
    int nk = 0;

    // registration code is compiled with its TU's /arch flags (VEX/EVEX), so only call it where that runs
    const pair<int (*)(Kernel*), uint32_t> regs[] = {
        { reg_scalar, 0 },        { reg_sse42, F_SSE42 },           { reg_avx2, F_AVX2 },         { reg_avxvnni, F_AVXVNNI },
        { reg_avx512, F_AVX512 }, { reg_avx512vnni, F_AVX512VNNI }, { reg_amx, F_AVX512 | F_AMX }
    };

    for (auto [reg, need] : regs)
        if ((need & ~cpu.feats) == 0)
            nk += reg(all.data() + nk);
    all.resize(nk);

    vector<Type> outs;
    for (int t = 0; t < T_COUNT; t++)
        if ((t == T_F32 || t == T_F16 || t == T_BF16 || t == T_Q8_0 || t == T_Q8_1 || t == T_Q8_K) && pick(o.o, kTypes[t].name))
            outs.push_back((Type)t);

    vector<const Kernel*> sel;
    int nsupp = 0;
    for (auto& k : all)
        if (pick(o.isa, kIsaNames[k.isa]) && pick(o.w, kTypes[k.w].name) && pick(o.a, kTypes[k.a].name) && pick(o.path, k.path) &&
            o.K % kTypes[k.w].block == 0 && o.K % kTypes[k.a].block == 0) {   // K = 640 (QFN down): the 32-blocks only
            sel.push_back(&k);
            nsupp += (k.need & ~cpu.feats) == 0;
        }
    std::stable_sort(sel.begin(), sel.end(), [](const Kernel* x, const Kernel* y) { return x->w != y->w ? x->w < y->w : x->a < y->a; });
    printf("kernels: %zu registered, %zu selected, %d runnable here\n", all.size(), sel.size(), nsupp);

    if (o.list) {
        for (auto* k : sel)
            printf("  %-36s %-9s %s\n", kname(*k).c_str(), k->path, (k->need & ~cpu.feats) ? "unsupported" : "");
        return 0;
    }

    // verification: small kc/mc force several K and row blocks plus row tails through the packed paths,
    // then defaults (threaded if -t), and few/one rows take the direct paths
    Problem small(o.vM, o.vN, o.vK), few(3, o.vN, o.vK), one(1, o.vN, o.vK), big(o.M, o.N, o.K);
    Bytes C;
    unique_ptr<Pool> pool(o.threads > 1 ? new Pool(o.threads) : nullptr);

    if (o.profile) {
#ifdef _WIN32
        CreateDirectoryA("prof", nullptr);
#else
        mkdir("prof", 0755);
#endif
        for (auto* k : sel) {
            if (k->need & ~cpu.feats)
                continue;

            printf("%s (%s) -> %s, %dx%dx%d\n", kname(*k).c_str(), k->path, kTypes[outs[0]].name, o.M, o.N, o.K);
            run(*k, big, outs[0], C, nullptr);
            Sampler s;
            s.start(100);
            auto t0 = std::chrono::steady_clock::now();
            int reps = 0;
            do {
                run(*k, big, outs[0], C, nullptr);
                reps++;
            } while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < o.prof_time);
            double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / reps;
            s.finish();
            string path = "prof/" + kname(*k) + ".txt";
            printf("    %.2f GOP/s, %llu samples -> %s\n", 2.0 * o.M * o.N * o.K / dt * 1e-9, (unsigned long long)s.total, path.c_str());
            report(s, path.c_str());
        }

        return 0;
    }

    FILE* csv = o.verify_only ? nullptr : fopen("results.csv", "w");
    if (csv)
        fprintf(csv, "isa,weights,acts,out,path,M,N,K,threads,ms,gops,err\n");
    if (!o.verify_only)
        printf("size %dx%dx%d, %d thread(s), GOP/s (2*M*N*K per call)\n", o.M, o.N, o.K, o.threads);

    vector<int> isas;
    for (int i = 0; i < ISA_COUNT; i++)
        for (auto* k : sel)
            if (k->isa == i) {
                isas.push_back(i);
                break;
            }
    printf("\n%-8s %-5s %-5s |", "weights", "acts", "out");
    for (int i : isas)
        printf(" %11s", kIsaNames[i]);
    printf("\n");

    int fails = 0;
    for (size_t b = 0; b < sel.size();) {
        size_t e = b;
        while (e < sel.size() && sel[e]->w == sel[b]->w && sel[e]->a == sel[b]->a)
            e++;
        for (Type out : outs) {
            printf("%-8s %-5s %-5s |", kTypes[sel[b]->w].name, kTypes[sel[b]->a].name, kTypes[out].name);
            fflush(stdout);
            for (int isa : isas) {
                const Kernel* k = nullptr;
                for (size_t i = b; i < e; i++)
                    if (sel[i]->isa == isa)
                        k = sel[i];
                if (!k) {
                    printf(" %11s", ".");
                    continue;
                }

                if (k->need & ~cpu.feats) {
                    printf(" %11s", "n/a");
                    continue;
                }

                double err = 0;
                if (o.verify || o.verify_only) {
                    double es[] = { verify(*k, small, out, nullptr, 256, 8), verify(*k, small, out, pool.get(), 0, 0),
                                    verify(*k, few, out, nullptr, 0, 0), verify(*k, one, out, nullptr, 0, 0) };
                    for (double e : es)   // keeps NaN
                        err = e > err || e != e ? e : err;
                    if (!(err <= tolerance(*k, out))) {
                        char buf[32];
                        snprintf(buf, sizeof buf, "FAIL%.0e", err);
                        printf(" %11s", buf);
                        fails++;
                        fflush(stdout);
                        continue;
                    }
                }

                if (o.verify_only) {
                    printf(" %11s", "ok");
                    fflush(stdout);
                    continue;
                }

                run(*k, big, out, C, pool.get(), o.kc, o.mc);   // untimed: operands are generated on first use
                double best = 1e30, total = 0;
                do {
                    auto t0 = std::chrono::steady_clock::now();
                    run(*k, big, out, C, pool.get(), o.kc, o.mc);
                    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    best = std::min(best, dt);
                    total += dt;
                } while (total < o.min_time);
                double gops = 2.0 * o.M * o.N * o.K / best * 1e-9;
                printf(" %11.2f", gops);
                fflush(stdout);
                if (csv)
                    fprintf(csv, "%s,%s,%s,%s,%s,%d,%d,%d,%d,%.4f,%.3f,%.2e\n", kIsaNames[k->isa], kTypes[k->w].name, kTypes[k->a].name,
                            kTypes[out].name, k->path, o.M, o.N, o.K, o.threads, best * 1e3, gops, err);
            }

            printf("\n");
        }

        b = e;
    }

    if (csv)
        fclose(csv);
    if (fails)
        printf("\n%d kernel(s) FAILED verification\n", fails);
    return fails ? 2 : 0;
}
