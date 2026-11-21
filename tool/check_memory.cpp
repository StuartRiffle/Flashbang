#define FB_HEAP_OVERRIDE
#include "../rt/heap.h"
#include "../rt/qfn.h"
#include <thread>

Glue g_glue;

#define CHECK(x)                                                                                                                           \
    do {                                                                                                                                   \
        if (!(x)) {                                                                                                                        \
            fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                                                                \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

static heap::Stats stats(heap::Tag tag) {
    heap::Lock lock(heap::counters[tag]);
    return heap::counters[tag].stats;
}

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const auto before = stats(heap::Requests);
    void* p;
    {
        heap::Scope scope(heap::Requests);
        p = ::operator new(123, std::align_val_t(4096));
        CHECK((uintptr_t)p % 4096 == 0);
        vector<int> v(1000);
        const auto s = stats(heap::Requests);
        CHECK(s.bytes == before.bytes + 123 + v.size() * sizeof(int) && s.count == before.count + 2);
    }

    thread([&] { ::operator delete(p, std::align_val_t(4096)); }).join();
    CHECK(stats(heap::Requests).bytes == before.bytes);
    CHECK(stats(heap::Requests).count == before.count);
    p = ::operator new(0, std::nothrow);
    CHECK(p != nullptr);
    ::operator delete(p, std::nothrow);
    CHECK(::operator new(SIZE_MAX, std::nothrow) == nullptr);
    {
        vector<thread> threads;
        for (int i = 0; i < 8; ++i)
            threads.emplace_back([] {
                heap::Scope scope(heap::Requests);
                for (int j = 0; j < 10000; ++j) {
                    vector<uint8_t> v(1 + j % 300);
                    v.back() = 42;
                }
            });
        for (int j = 0; j < 100; ++j)
            CHECK(!heap::snapshot().empty());
        for (auto& t : threads)
            t.join();
    }

    CHECK(stats(heap::Requests).count == before.count);
    {
        Space space;
        space.device = -2;
        CHECK(space.reserve(1024));
        CHECK(space.alloc(1024, "exact", 1));
        CHECK(!space.alloc(1, "full"));
        CHECK(!space.alloc(SIZE_MAX, "overflow"));
        CHECK(!space.alloc(1, "alignment", 0));
        CHECK(space.reserve(2048));
        CHECK(space.used == 0 && space.parts.empty());
    }

    {
        TensorCache tensors;
        ExpertCache cache;
        cache.upload = true;
        Space staging;
        staging.device = -2;
        qfn::Model model(tensors, nullptr, nullptr, &cache, 0, 1, 1);
        model.expert_space = &staging;
        for (int i = 0; i < 3; ++i) {
            cache.L[0].ex.resize(1);
            model.cache_buffers();
            CHECK(staging.cap == 2 * ExpertCache::CH + 4096 && staging.used == staging.cap);
            CHECK(model.expert_up && model.expert_out && model.expert_map && model.expert_full);
            auto* base = staging.base;
            model.cache_buffers();
            CHECK(staging.base == base && staging.used == staging.cap);
            cache.L[0].ex.resize(ExpertCache::NE);
            model.cache_buffers();
            CHECK(!staging.base && !staging.cap && staging.parts.empty());
            CHECK(!model.expert_up && !model.expert_out && !model.expert_map && !model.expert_full);
        }
    }

    const string path = string(argv[1]) + "/io.bin";
    const size_t n = 3 * fio::IO_CH + 123;
    vector<uint8_t> source(n + 1), target(n + 1);
    for (size_t i = 0; i < source.size(); ++i)
        source[i] = (uint8_t)(i * 13);
    for (bool direct : { false, true }) {
        CHECK(fio::write_file(path, source.data() + 1, n, direct));
        fio::File f;
        CHECK(f.init(path, direct));
        CHECK(f.read(0, n, target.data() + 1));
        CHECK(memcmp(source.data() + 1, target.data() + 1, n) == 0);
        CHECK(!f.read(SIZE_MAX - 2, 10, target.data()));
        CHECK(f.read(fio::AL - 1, 2 * fio::IO_CH + 17, target.data()));
        CHECK(memcmp(source.data() + fio::AL, target.data(), 2 * fio::IO_CH + 17) == 0);
        fio::Req large{ &f, 0, n, target.data() + 1 };
        CHECK(fio::read_batch(&large, 1));
        CHECK(memcmp(source.data() + 1, target.data() + 1, n) == 0);
        uint8_t small[100][33];
        fio::Req requests[100];
        for (int i = 0; i < 100; ++i)
            requests[i] = { &f, (size_t)i * 4095, 33, small[i] };
        CHECK(fio::read_batch(requests, 100));
        for (int i = 0; i < 100; ++i)
            CHECK(memcmp(small[i], source.data() + 1 + i * 4095, 33) == 0);
        if (direct) {
            CHECK(f.size % fio::AL == 0);
            CHECK(f.read(n, f.size - n, target.data()));
            for (size_t i = 0; i < f.size - n; ++i)
                CHECK(target[i] == 0);
        }
    }

    const auto io = stats(heap::IO);
    CHECK(io.bytes < 3 * fio::IO_CH);
    printf("bounded I/O: %zu live, %zu peak bytes\n", io.bytes, io.peak);
    {
        auto f = make_shared<fio::File>();
        CHECK(f->init(path, true));
        fbr::Tensor tensor;
        tensor.name = "gather fixture";
        tensor.f = f;
        tensor.type = fb::T_F32;
        tensor.ne[0] = 64;
        tensor.ne[1] = n / 256;
        tensor.size = (size_t)tensor.ne[1] * 256;
        const vector<int> rows{ 60000, 2, 59999, 2, 0, 50000 };
        const auto gathered = TensorCache::gather(tensor, rows);
        for (size_t i = 0; i < rows.size(); ++i)
            CHECK(memcmp(gathered.data() + i * 256, source.data() + 1 + rows[i] * 256, 256) == 0);
    }

    {
        const auto base = stats(heap::Ngram).bytes;
        fio::RowLru rows;
        rows.init(90, 4u << 20);
        uint8_t row[90]{};
        for (size_t i = 0; i < rows.nmax; ++i)
            rows.put(i, row);
        const auto bytes = stats(heap::Ngram).bytes + stats(heap::Ngram).overhead;
        CHECK(bytes - base < (4u << 20));
        rows.init_flat(90, 90000);
        CHECK(rows.flat_n == 90000 && rows.data.capacity() == 0 && rows.key.capacity() == 0);
        rows.init(90, 0);
        CHECK(!rows.flat.p && !rows.flat_n && !rows.ready);
        CHECK(stats(heap::Ngram).bytes - base < 1024);
    }
#ifdef _WIN32
    DWORD start, end;
    GetProcessHandleCount(GetCurrentProcess(), &start);
    for (int i = 0; i < 20; ++i)
        thread([&] {
            fio::File f;
            CHECK(f.init(path, true));
            uint8_t b[65];
            CHECK(f.read(1, 64, b));
            fio::Req req{ &f, 2, 65, b };
            CHECK(fio::read_batch(&req, 1));
        }).join();
    GetProcessHandleCount(GetCurrentProcess(), &end);
    CHECK(end <= start + 1);
#endif
    for (int i = 0; i < heap::Count; ++i) {
        const auto s = stats((heap::Tag)i);
        size_t count = 0, bytes = 0;
        for (int k = 0; k < 64; ++k) {
            count += s.sizes[k];
            bytes += s.totals[k];
        }

        CHECK(count == s.count && bytes == s.bytes && s.allocations - s.frees == s.count);
    }

    puts("heap, arena bounds, expert staging resize, bounded I/O, cache resize, gather and handle checks passed");
}
