#pragma once
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <dbghelp.h>
#include <atomic>
#include <thread>
#include <unordered_map>
#include <algorithm>
#include <string>
#include <vector>
#include <cstdio>
#pragma comment(lib, "dbghelp.lib")

// Statistical instruction-level profiler: a spinning sampler thread suspends the target thread,
// reads RIP, resumes it. Hot functions are disassembled with dumpbin and annotated per instruction.

namespace fb {

struct Sampler {
    unordered_map<uint64_t, uint32_t> hist;   // instruction address -> samples
    uint64_t total = 0;                       // samples
    atomic<bool> stop{ false };
    thread th;                 // the sampler
    HANDLE target = nullptr;   // the sampled thread (the one that called start)

    void start(int interval_us) {
        DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &target, THREAD_ALL_ACCESS, FALSE, 0);
        hist.clear();
        total = 0;
        stop = false;
        th = thread([this, interval_us] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_HIGHEST);
            LARGE_INTEGER f, t0, t1;
            QueryPerformanceFrequency(&f);
            const LONGLONG step = f.QuadPart * interval_us / 1000000;
            while (!stop.load(std::memory_order_relaxed)) {
                QueryPerformanceCounter(&t0);
                if (SuspendThread(target) != (DWORD)-1) {
                    CONTEXT c{};
                    c.ContextFlags = CONTEXT_CONTROL;
                    if (GetThreadContext(target, &c)) {
                        hist[c.Rip]++;
                        total++;
                    }

                    ResumeThread(target);
                }

                do {   // spin to the next sample
                    QueryPerformanceCounter(&t1);
                } while (t1.QuadPart - t0.QuadPart < step && !stop.load(std::memory_order_relaxed));
            }
        });
    }

    void finish() {
        stop = true;
        th.join();
        CloseHandle(target);
    }
};

// a symbol: its name, start address and size
struct SymInfo {
    string name;
    uint64_t addr = 0, size = 0;
};

inline void sym_init() {
    static bool done = [] {
        SymSetOptions(SYMOPT_UNDNAME | SYMOPT_LOAD_LINES | SYMOPT_DEFERRED_LOADS);
        return SymInitialize(GetCurrentProcess(), nullptr, TRUE) != FALSE;
    }();

    (void)done;
}

inline SymInfo sym_at(uint64_t addr) {
    alignas(8) char buf[sizeof(SYMBOL_INFO) + 2048];
    SYMBOL_INFO* s = (SYMBOL_INFO*)buf;
    memset(s, 0, sizeof(SYMBOL_INFO));
    s->SizeOfStruct = sizeof(SYMBOL_INFO);
    s->MaxNameLen = 2000;
    DWORD64 disp = 0;
    if (!SymFromAddr(GetCurrentProcess(), addr, &disp, s))
        return { "?", addr & ~0xfffull, 0 };

    return { s->Name, s->Address, s->Size };
}

inline string line_at(uint64_t addr) {
    IMAGEHLP_LINE64 l{};
    l.SizeOfStruct = sizeof(l);
    DWORD disp = 0;
    if (!SymGetLineFromAddr64(GetCurrentProcess(), addr, &disp, &l))
        return "";

    const char* f = strrchr(l.FileName, '\\');
    return string(f ? f + 1 : l.FileName) + ":" + to_string(l.LineNumber);
}

inline string run_capture(const string& cmd) {
    string out;
    FILE* f = _popen(("\"" + cmd + "\"").c_str(), "r");
    if (!f)
        return out;

    char line[4096];
    while (fgets(line, sizeof line, f))
        out += line;
    _pclose(f);
    return out;
}

inline const string& dumpbin_path() {
    static string p = [] {
        string s = run_capture("where dumpbin 2>nul");
        if (s.empty())
            s = run_capture("\"%ProgramFiles(x86)%\\Microsoft Visual Studio\\Installer\\vswhere.exe\" -latest -find "
                            "VC\\Tools\\MSVC\\**\\bin\\Hostx64\\x64\\dumpbin.exe 2>nul");
        s = s.substr(0, s.find_first_of("\r\n"));
        return s;
    }();

    return p;
}

// disassembly lines (address in preferred-base VA, text) of [va0, va1)
inline vector<pair<uint64_t, string>> disasm(uint64_t va0, uint64_t va1) {
    vector<pair<uint64_t, string>> r;
    if (dumpbin_path().empty())
        return r;

    char exe[MAX_PATH];
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    char range[64];
    snprintf(range, sizeof range, "/range:0x%llx,0x%llx", (unsigned long long)va0, (unsigned long long)va1);
    string txt = run_capture("\"" + dumpbin_path() + "\" /nologo /disasm:nobytes " + range + " \"" + exe + "\"");
    size_t pos = 0;
    while (pos < txt.size()) {
        size_t e = txt.find('\n', pos);
        if (e == string::npos)
            e = txt.size();
        string ln = txt.substr(pos, e - pos);
        pos = e + 1;
        size_t h = ln.find_first_not_of(' ');
        if (h == string::npos || ln.size() < h + 18 || ln[h + 16] != ':' || ln.find_first_not_of("0123456789ABCDEFabcdef", h) != h + 16)
            continue;
        {
            uint64_t a = strtoull(ln.c_str() + h, nullptr, 16);
            string ins = ln.substr(h + 18);
            while (!ins.empty() && (ins.back() == '\r' || ins.back() == ' '))
                ins.pop_back();
            r.push_back({ a, ins });
        }
    }

    return r;
}

// write a full report to path, print a short summary to stdout
inline void report(const Sampler& s, const char* path, int top_ins = 10) {
    sym_init();

    // the loader rewrites ImageBase in memory after relocation; dumpbin wants the on-disk one
    uint64_t base = (uint64_t)GetModuleHandleA(nullptr), pref = 0x140000000;
    char exe[MAX_PATH];
    GetModuleFileNameA(nullptr, exe, MAX_PATH);
    if (FILE* pe = fopen(exe, "rb")) {
        IMAGE_DOS_HEADER dos;
        IMAGE_NT_HEADERS64 nt;
        if (fread(&dos, sizeof dos, 1, pe) == 1 && fseek(pe, dos.e_lfanew, SEEK_SET) == 0 && fread(&nt, sizeof nt, 1, pe) == 1)
            pref = nt.OptionalHeader.ImageBase;
        fclose(pe);
    }

    struct Fn {
        SymInfo si;
        uint64_t n = 0;
    };

    unordered_map<uint64_t, Fn> fns;
    for (auto& [ip, n] : s.hist) {
        SymInfo si = sym_at(ip);
        Fn& f = fns[si.addr];
        f.si = si;
        f.n += n;
    }

    vector<Fn> fv;
    for (auto& [a, f] : fns)
        fv.push_back(f);
    std::sort(fv.begin(), fv.end(), [](const Fn& a, const Fn& b) { return a.n > b.n; });

    FILE* f = fopen(path, "w");
    if (!f)
        return;

    double tot = (double)std::max<uint64_t>(s.total, 1);
    fprintf(f, "%llu samples. Samples land on the instruction about to execute, i.e. often just after a stalled one.\n\n",
            (unsigned long long)s.total);
    for (size_t i = 0; i < fv.size() && i < 20; i++)
        fprintf(f, "%6.2f%%  %s\n", 100.0 * fv[i].n / tot, fv[i].si.name.c_str());
    for (size_t i = 0; i < fv.size() && i < 3; i++) {
        if (100.0 * fv[i].n / tot < 2.0 || fv[i].si.size == 0)
            break;

        const SymInfo& si = fv[i].si;
        fprintf(f, "\n==== %s  (%.2f%%)\n", si.name.c_str(), 100.0 * fv[i].n / tot);
        auto lines = disasm(si.addr - base + pref, si.addr - base + pref + si.size);
        if (lines.empty())
            fprintf(f, "(dumpbin not found, raw hot addresses only)\n");
        string last;
        vector<pair<uint32_t, string>> hot;
        for (auto& [va, ins] : lines) {
            uint64_t rt = va - pref + base;
            auto it = s.hist.find(rt);
            uint32_t n = it == s.hist.end() ? 0 : it->second;
            string src = line_at(rt);
            if (src != last && !src.empty()) {
                fprintf(f, "%s\n", src.c_str());
                last = src;
            }

            if (n)
                fprintf(f, "  %6.2f%%  %5llx  %s\n", 100.0 * n / tot, (unsigned long long)(rt - si.addr), ins.c_str());
            else
                fprintf(f, "           %5llx  %s\n", (unsigned long long)(rt - si.addr), ins.c_str());
            if (i == 0 && n) {
                char b[512];
                snprintf(b, sizeof b, "%6.2f%%  +%-5llx %-48s %s", 100.0 * n / tot, (unsigned long long)(rt - si.addr), ins.c_str(),
                         src.c_str());
                hot.push_back({ n, b });
            }
        }

        if (i == 0) {
            printf("    %5.1f%% in %s\n", 100.0 * fv[0].n / tot, si.name.c_str());
            std::sort(hot.begin(), hot.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (size_t h = 0; h < hot.size() && (int)h < top_ins; h++)
                printf("      %s\n", hot[h].second.c_str());
        }
    }

    fclose(f);
}

}
#else
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <fcntl.h>
#include <dlfcn.h>
#include <link.h>
#include <signal.h>
#include <ucontext.h>
#include <unistd.h>
#include <atomic>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

// Statistical instruction-level profiler: a cycles counter on the calling thread (perf_event_open, user space)
// signals every interval and the handler records RIP; without perf events a CPU-time timer does. The counters also
// give cycles and instructions. Hot functions are disassembled with objdump and annotated per instruction.

namespace fb {

struct Sampler {
    static constexpr size_t CAP = 1 << 22;        // samples at most
    static inline uint64_t* ips = nullptr;        // the sampled instruction pointers, written by the signal handler
    static inline uint64_t* tops = nullptr;       // the word at RSP: in a leaf function (memcpy, ...) its caller
    static inline atomic<size_t> nips{ 0 };       // samples taken
    static inline int sfd = -1;                   // the cycles event that signals (-1: a CPU-time timer)
    unordered_map<uint64_t, uint32_t> hist;       // instruction address -> samples
    uint64_t total = 0, cycles = 0, instrs = 0;   // cycles, instrs: 0 without perf events
    int fdi = -1;                                 // the instructions counter

    static void on_sig(int, siginfo_t*, void* uc) {
        const size_t i = nips.fetch_add(1, std::memory_order_relaxed);
        if (i < CAP) {
            const greg_t* r = ((ucontext_t*)uc)->uc_mcontext.gregs;
            ips[i] = (uint64_t)r[REG_RIP];
            tops[i] = *(const uint64_t*)r[REG_RSP];
        }

        if (sfd >= 0)
            ioctl(sfd, PERF_EVENT_IOC_REFRESH, 1);
    }

    static int open_ev(uint64_t config, uint64_t period) {
        perf_event_attr a{};
        a.type = PERF_TYPE_HARDWARE;
        a.size = sizeof a;
        a.config = config;
        a.exclude_kernel = 1;
        a.exclude_hv = 1;
        a.disabled = 1;
        a.sample_period = period;
        a.wakeup_events = period ? 1 : 0;
        return (int)syscall(SYS_perf_event_open, &a, 0, -1, -1, 0);
    }

    // interval_us: of cycles at 3 GHz with perf events, else of CPU time; process: every thread (CPU-time timer)
    void start(int interval_us, bool process = false) {
        if (!ips) {
            ips = new uint64_t[CAP];
            tops = new uint64_t[CAP];
        }

        nips = 0;
        hist.clear();
        total = cycles = instrs = 0;
        struct sigaction sa {};
        sa.sa_sigaction = on_sig;
        sa.sa_flags = SA_SIGINFO | SA_RESTART;
        sigaction(SIGPROF, &sa, nullptr);
        sfd = process ? -1 : open_ev(PERF_COUNT_HW_CPU_CYCLES, (uint64_t)interval_us * 3000);
        if (sfd >= 0) {
            fdi = open_ev(PERF_COUNT_HW_INSTRUCTIONS, 0);
            fcntl(sfd, F_SETFL, O_ASYNC);
            fcntl(sfd, F_SETSIG, SIGPROF);
            f_owner_ex o{ F_OWNER_TID, (pid_t)syscall(SYS_gettid) };
            fcntl(sfd, F_SETOWN_EX, &o);
            if (fdi >= 0)
                ioctl(fdi, PERF_EVENT_IOC_ENABLE, 0);
            ioctl(sfd, PERF_EVENT_IOC_REFRESH, 1);
        } else {
            itimerval t{ { 0, interval_us }, { 0, interval_us } };
            setitimer(ITIMER_PROF, &t, nullptr);
        }
    }

    void finish() {
        if (sfd >= 0) {
            const int f = sfd;
            sfd = -1;
            ioctl(f, PERF_EVENT_IOC_DISABLE, 0);
            if (fdi >= 0)
                ioctl(fdi, PERF_EVENT_IOC_DISABLE, 0);
            if (read(f, &cycles, 8) != 8)
                cycles = 0;
            if (fdi >= 0 && read(fdi, &instrs, 8) != 8)
                instrs = 0;
            close(f);
            if (fdi >= 0)
                close(fdi);
            fdi = -1;
        } else {
            itimerval t{};
            setitimer(ITIMER_PROF, &t, nullptr);
        }

        signal(SIGPROF, SIG_IGN);
        total = std::min(nips.load(), CAP);
        for (size_t i = 0; i < total; i++)
            hist[ips[i]]++;
    }
};

struct SymInfo {   // addr: as in the file (nm, objdump)
    string name;
    uint64_t addr = 0, size = 0;
};

inline string run_capture(const string& cmd) {
    string out;
    FILE* f = popen(cmd.c_str(), "r");
    if (!f)
        return out;

    char line[4096];
    while (fgets(line, sizeof line, f))
        out += line;
    pclose(f);
    return out;
}

inline string exe_path() {
    char b[4096];
    const ssize_t n = readlink("/proc/self/exe", b, sizeof b - 1);
    return string(b, n > 0 ? (size_t)n : 0);
}

inline uint64_t load_base() {   // runtime address = file address + base (PIE)
    uint64_t b = 0;
    dl_iterate_phdr(
        [](dl_phdr_info* i, size_t, void* p) {
            *(uint64_t*)p = i->dlpi_addr;
            return 1;
        },
        &b);
    return b;
}

// function symbols of the executable with their sizes, by address
inline const vector<SymInfo>& syms() {
    static vector<SymInfo> v = [] {
        vector<SymInfo> r;
        const string t = run_capture("nm -C -S --defined-only '" + exe_path() + "' 2>/dev/null");
        for (size_t p = 0; p < t.size();) {
            size_t e = t.find('\n', p);
            if (e == string::npos)
                e = t.size();
            const string ln = t.substr(p, e - p);
            p = e + 1;
            unsigned long long a, n;
            char ty;
            int used = 0;
            if (sscanf(ln.c_str(), "%llx %llx %c %n", &a, &n, &ty, &used) == 3 && used && strchr("tTwW", ty))
                r.push_back({ ln.substr(used), a, n });
        }

        std::sort(r.begin(), r.end(), [](const SymInfo& x, const SymInfo& y) { return x.addr < y.addr; });
        return r;
    }();

    return v;
}

inline SymInfo sym_at(uint64_t fa) {
    const auto& v = syms();
    auto it = std::upper_bound(v.begin(), v.end(), fa, [](uint64_t a, const SymInfo& s) { return a < s.addr; });
    if (it != v.begin() && fa < (it - 1)->addr + (it - 1)->size)
        return *(it - 1);

    return { "?", fa & ~0xfffull, 0 };
}

// disassembly of [a0, a1) (file addresses): address, instruction, source line (file:line)
struct Ins {
    uint64_t a;
    string text, src;
};

inline vector<Ins> disasm(uint64_t a0, uint64_t a1) {
    vector<Ins> r;
    char cmd[256];
    snprintf(cmd, sizeof cmd, "objdump -d -l -C --no-show-raw-insn --start-address=0x%llx --stop-address=0x%llx '", (unsigned long long)a0,
             (unsigned long long)a1);
    const string t = run_capture(cmd + exe_path() + "' 2>/dev/null");
    string src;
    for (size_t p = 0; p < t.size();) {
        size_t e = t.find('\n', p);
        if (e == string::npos)
            e = t.size();
        string ln = t.substr(p, e - p);
        p = e + 1;
        unsigned long long a;
        int used = 0;
        if (sscanf(ln.c_str(), " %llx:%n", &a, &used) == 1 && used && ln[used] == '\t') {
            r.push_back({ a, ln.substr(used + 1), src });
            continue;
        }

        const size_t c = ln.rfind(':');   // "/path/file.h:123" or "... (discriminator 2)"
        if (c != string::npos && c + 1 < ln.size() && isdigit((unsigned char)ln[c + 1]) && ln.find('\t') == string::npos &&
            ln.find('.') < c) {
            const size_t s = ln.rfind('/', c);
            src = ln.substr(s + 1, ln.find(' ', c) - s - 1);
        }
    }

    return r;
}

// write a full report to path, print a short summary to stdout
inline void report(const Sampler& s, const char* path, int top_ins = 10) {
    const uint64_t base = load_base();

    struct Fn {
        SymInfo si;
        uint64_t n = 0;
    };

    unordered_map<uint64_t, Fn> fns;
    unordered_map<uint64_t, uint32_t> fh;   // by file address
    auto name_of = [&](uint64_t ip) {
        SymInfo si = sym_at(ip - base);
        Dl_info d;
        if (si.name == "?" && dladdr((void*)ip, &d) && d.dli_fname) {   // a shared library
            const char* b = strrchr(d.dli_fname, '/');
            si = { string(d.dli_sname ? d.dli_sname : "") + " [" + (b ? b + 1 : d.dli_fname) + "]",
                   d.dli_saddr ? (uint64_t)d.dli_saddr : (uint64_t)d.dli_fbase, 0 };
        }

        return si;
    };

    for (auto& [ip, n] : s.hist) {
        const SymInfo si = name_of(ip);
        Fn& f = fns[si.addr];
        f.si = si;
        f.n += n;
        fh[ip - base] += n;
    }

    vector<Fn> fv;
    for (auto& [a, f] : fns)
        fv.push_back(f);
    std::sort(fv.begin(), fv.end(), [](const Fn& a, const Fn& b) { return a.n > b.n; });
    FILE* f = fopen(path, "w");
    if (!f)
        return;

    const double tot = (double)std::max<uint64_t>(s.total, 1);
    fprintf(f, "%llu samples%s. Samples land on the instruction about to execute, i.e. often just after a stalled one.\n",
            (unsigned long long)s.total, s.cycles ? " of cycles" : " of CPU time");
    if (s.cycles)
        fprintf(f, "%llu cycles, %llu instructions, IPC %.2f\n", (unsigned long long)s.cycles, (unsigned long long)s.instrs,
                (double)s.instrs / s.cycles);
    fprintf(f, "\n");
    for (size_t i = 0; i < fv.size() && i < 20; i++)
        fprintf(f, "%6.2f%%  %s\n", 100.0 * fv[i].n / tot, fv[i].si.name.c_str());
    // who calls the library functions among them: the word at RSP, a return address in leaf functions (memcpy, ...)
    vector<uint64_t> fa(s.total);
    for (size_t k = 0; k < s.total; k++)
        fa[k] = name_of(Sampler::ips[k]).addr;
    for (size_t i = 0; i < fv.size() && i < 20; i++) {
        if (fv[i].si.size || 100.0 * fv[i].n / tot < 0.5)
            continue;

        unordered_map<string, uint32_t> by;
        for (size_t k = 0; k < s.total; k++)
            if (fa[k] == fv[i].si.addr)
                by[name_of(Sampler::tops[k]).name]++;
        vector<pair<uint32_t, string>> v;
        for (auto& [nm, n] : by)
            v.push_back({ n, nm });
        std::sort(v.begin(), v.end(), [](auto& a, auto& b) { return a.first > b.first; });
        fprintf(f, "\n%s %.2f%%, the word at RSP (the caller, if it is a leaf):\n", fv[i].si.name.c_str(), 100.0 * fv[i].n / tot);
        for (size_t c = 0; c < v.size() && c < 5; c++)
            fprintf(f, "  %6.2f%%  %s\n", 100.0 * v[c].first / tot, v[c].second.substr(0, 140).c_str());
    }

    for (size_t i = 0; i < fv.size() && i < 3; i++) {
        if (100.0 * fv[i].n / tot < 2.0)
            break;

        if (fv[i].si.size == 0)
            continue;   // a shared library
        const SymInfo& si = fv[i].si;
        fprintf(f, "\n==== %s  (%.2f%%)\n", si.name.c_str(), 100.0 * fv[i].n / tot);
        const auto lines = disasm(si.addr, si.addr + si.size);
        if (lines.empty())
            fprintf(f, "(objdump not found, raw hot addresses only)\n");
        string last;
        vector<pair<uint32_t, string>> hot;
        for (const Ins& x : lines) {
            auto it = fh.find(x.a);
            const uint32_t n = it == fh.end() ? 0 : it->second;
            if (x.src != last && !x.src.empty()) {
                fprintf(f, "%s\n", x.src.c_str());
                last = x.src;
            }

            if (n)
                fprintf(f, "  %6.2f%%  %5llx  %s\n", 100.0 * n / tot, (unsigned long long)(x.a - si.addr), x.text.c_str());
            else
                fprintf(f, "           %5llx  %s\n", (unsigned long long)(x.a - si.addr), x.text.c_str());
            if (i == 0 && n) {
                char b[512];
                snprintf(b, sizeof b, "%6.2f%%  +%-5llx %-48s %s", 100.0 * n / tot, (unsigned long long)(x.a - si.addr), x.text.c_str(),
                         x.src.c_str());
                hot.push_back({ n, b });
            }
        }

        if (i == 0) {
            printf("    %5.1f%% in %s%s\n", 100.0 * fv[0].n / tot, si.name.c_str(),
                   s.cycles ? (", IPC " + to_string((double)s.instrs / s.cycles).substr(0, 4)).c_str() : "");
            std::sort(hot.begin(), hot.end(), [](auto& a, auto& b) { return a.first > b.first; });
            for (size_t h = 0; h < hot.size() && (int)h < top_ins; h++)
                printf("      %s\n", hot[h].second.c_str());
        }
    }

    fclose(f);
}

}
#endif
