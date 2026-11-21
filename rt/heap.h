#pragma once
#include "../src/std.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <type_traits>

namespace heap {
enum Tag {
    Other,
    Runtime,
    Model,
    Embeddings,
    Experts,
    Ngram,
    Snapshots,
    Parked,
    IO,
    Scheduler,
    CpuScratch,
    Graphs,
    Telemetry,
    Requests,
    Vision,
    Arenas,
    Diagnostics,
    Count
};
inline constexpr const char* names[] = {
    "Unclassified", "Runtime",          "Model metadata", "Token embeddings",    "Expert cache",   "N-gram cache",
    "KV snapshots", "Parked sequences", "File I/O",       "Jobs and scheduling", "CPU workspaces", "CUDA graph metadata",
    "Telemetry",    "Requests",         "Vision",         "Host arenas",         "Diagnostics"
};
inline thread_local Tag current = Other;
struct Scope {
    Tag previous = current;
    explicit Scope(Tag tag) { current = tag; }
    ~Scope() { current = previous; }
    Scope(const Scope&) = delete;
};
struct Stats {
    size_t bytes = 0;         // live bytes
    size_t overhead = 0;      // allocator overhead of the live blocks
    size_t count = 0;         // live blocks
    size_t peak = 0;          // most live bytes
    size_t allocations = 0;   // since the start
    size_t frees = 0;
    size_t sizes[64]{};       // live blocks by size class (power of two)
    size_t totals[64]{};      // their bytes
};
struct Counter {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    Stats stats;
};
#if defined(__cpp_constinit)
inline constinit Counter counters[Count];
#else
inline Counter counters[Count];
#endif
struct Lock {
    Counter& c;
    explicit Lock(Counter& v) : c(v) {
        while (c.busy.test_and_set(std::memory_order_acquire)) {
        }
    }

    ~Lock() { c.busy.clear(std::memory_order_release); }
};
struct Header {
    void* raw;
    size_t bytes, reserved;
    Tag tag;
};
inline constexpr size_t overhead = sizeof(Header) + alignof(std::max_align_t) - 1;
inline int bucket(size_t n) {
    int b = 0;
    for (size_t v = n ? n - 1 : 0; v; v >>= 1)
        ++b;
    return b;
}
inline void* allocate(size_t n, size_t align = alignof(std::max_align_t)) {
    if (align < alignof(Header))
        align = alignof(Header);
    if (n > SIZE_MAX - sizeof(Header) - align)
        throw std::bad_alloc();
    const size_t reserved = (n ? n : 1) + sizeof(Header) + align - 1;
    void* raw;
    while (!(raw = std::malloc(reserved))) {
        auto handler = std::get_new_handler();
        if (!handler)
            throw std::bad_alloc();
        handler();
    }

    const uintptr_t p = ((uintptr_t)raw + sizeof(Header) + align - 1) & ~(uintptr_t)(align - 1);
    auto* h = (Header*)p - 1;
    *h = { raw, n, reserved, current };
    auto& c = counters[h->tag];
    Lock lock(c);
    auto& s = c.stats;
    s.bytes += n;
    s.overhead += reserved - n;
    ++s.count;
    ++s.allocations;
    if (s.bytes > s.peak)
        s.peak = s.bytes;
    ++s.sizes[bucket(n)];
    s.totals[bucket(n)] += n;
    return (void*)p;
}
inline void release(void* p) noexcept {
    if (!p)
        return;

    auto* h = (Header*)p - 1;
    {
        auto& c = counters[h->tag];
        Lock lock(c);
        auto& s = c.stats;
        s.bytes -= h->bytes;
        s.overhead -= h->reserved - h->bytes;
        --s.count;
        ++s.frees;
        --s.sizes[bucket(h->bytes)];
        s.totals[bucket(h->bytes)] -= h->bytes;
    }

    std::free(h->raw);
}
template <class T, Tag tag> struct Allocator {
    using value_type = T;
    using is_always_equal = std::true_type;
    template <class U> struct rebind {
        using other = Allocator<U, tag>;
    };

    Allocator() = default;
    template <class U> Allocator(const Allocator<U, tag>&) {}
    T* allocate(size_t n) {
        if (n > SIZE_MAX / sizeof(T))
            throw std::bad_array_new_length();
        Scope scope(tag);
        return (T*)heap::allocate(n * sizeof(T), alignof(T));
    }

    void deallocate(T* p, size_t) { release(p); }
    template <class U> bool operator==(const Allocator<U, tag>&) const { return true; }
};
inline string snapshot() {
    Stats copy[Count];

    // No allocation while counters are locked; take one consistent cut across categories.
    for (auto& c : counters)
        while (c.busy.test_and_set(std::memory_order_acquire)) {
        }
    for (int i = 0; i < Count; ++i)
        copy[i] = counters[i].stats;
    for (auto& c : counters)
        c.busy.clear(std::memory_order_release);
    Scope scope(Diagnostics);
    string out = "{\"categories\":[";
    char b[512];
    for (int i = 0; i < Count; ++i) {
        const auto& s = copy[i];
        snprintf(
            b, sizeof b,
            "%s{\"name\":\"%s\",\"bytes\":%zu,\"overhead\":%zu,\"count\":%zu,\"peak\":%zu,\"allocations\":%zu,\"frees\":%zu,\"sizes\":[",
            i ? "," : "", names[i], s.bytes, s.overhead, s.count, s.peak, s.allocations, s.frees);
        out += b;
        bool comma = false;
        for (int k = 0; k < 64; ++k)
            if (s.sizes[k]) {
                snprintf(b, sizeof b, "%s{\"max\":%llu,\"count\":%zu,\"bytes\":%zu}", comma ? "," : "", (unsigned long long)(1ull << k),
                         s.sizes[k], s.totals[k]);
                out += b;
                comma = true;
            }
        out += "]}";
    }

    return out + "]}";
}
}

#ifdef FB_HEAP_OVERRIDE
void* operator new(size_t n) {
    return heap::allocate(n);
}
void* operator new[](size_t n) {
    return heap::allocate(n);
}
void* operator new(size_t n, std::align_val_t a) {
    return heap::allocate(n, (size_t)a);
}
void* operator new[](size_t n, std::align_val_t a) {
    return heap::allocate(n, (size_t)a);
}
void operator delete(void* p) noexcept {
    heap::release(p);
}
void operator delete[](void* p) noexcept {
    heap::release(p);
}
void operator delete(void* p, size_t) noexcept {
    heap::release(p);
}
void operator delete[](void* p, size_t) noexcept {
    heap::release(p);
}
void operator delete(void* p, std::align_val_t) noexcept {
    heap::release(p);
}
void operator delete[](void* p, std::align_val_t) noexcept {
    heap::release(p);
}
void operator delete(void* p, size_t, std::align_val_t) noexcept {
    heap::release(p);
}
void operator delete[](void* p, size_t, std::align_val_t) noexcept {
    heap::release(p);
}
void* operator new(size_t n, const std::nothrow_t&) noexcept {
    try {
        return heap::allocate(n);
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](size_t n, const std::nothrow_t& t) noexcept {
    return ::operator new(n, t);
}
void* operator new(size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try {
        return heap::allocate(n, (size_t)a);
    } catch (...) {
        return nullptr;
    }
}
void* operator new[](size_t n, std::align_val_t a, const std::nothrow_t& t) noexcept {
    return ::operator new(n, a, t);
}
void operator delete(void* p, const std::nothrow_t&) noexcept {
    heap::release(p);
}
void operator delete[](void* p, const std::nothrow_t&) noexcept {
    heap::release(p);
}
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    heap::release(p);
}
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    heap::release(p);
}
#endif
