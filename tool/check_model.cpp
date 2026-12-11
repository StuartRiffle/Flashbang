#include "../rt/model.h"
#include <thread>

#define CHECK(x)                                                                                                                           \
    do {                                                                                                                                   \
        if (!(x)) {                                                                                                                        \
            fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                                                                \
            exit(1);                                                                                                                       \
        }                                                                                                                                  \
    } while (0)

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const string dir = argv[1];
    for (const char* name : { "small.zip", "large.zip" })
        for (bool direct : { false, true }) {
            const string path = dir + "/" + name;
            fbr::Model m;
            CHECK(m.load(path, false, direct));
            const auto& a = m.get("a");
            CHECK(a.size == 8192);
            if (name[0] == 'l')
                CHECK(a.offset > UINT32_MAX);
            vector<thread> readers;
            for (int k = 0; k < 4; k++)
                readers.emplace_back([&] {
                    for (int i = 0; i < 40; i++) {
                        uint8_t b[513];
                        CHECK(a.read(4090 + i, sizeof b, b));
                        for (size_t j = 0; j < sizeof b; j++)
                            CHECK(b[j] == uint8_t(4090 + i + j));
                    }
                });
            for (auto& t : readers)
                t.join();
            uint8_t b[2][257];
            fio::Req req[] = { { a.f.get(), a.offset + 3, 257, b[0] }, { a.f.get(), a.offset + 4095, 257, b[1] } };
            CHECK(fio::read_batch(req, 2));
            for (int j = 0; j < 257; j++)
                CHECK(b[0][j] == uint8_t(3 + j) && b[1][j] == uint8_t(4095 + j));
            CHECK(!a.read(a.size - 1, 2, b));
            fio::RowLru rows;
            rows.init_flat(256, a.size);
            CHECK(rows.load_flat(0, [&](size_t o, size_t n, void* d) { return a.read(o, n, d); }));
            CHECK(rows.get(17, b[0]));
            for (int j = 0; j < 256; j++)
                CHECK(b[0][j] == uint8_t(j));
            const auto& p = m.get("p");   // a tensor in three parts of 2048 bytes
            CHECK(p.size == 6144 && p.parts.size() == 3 && p.offset == p.parts[0].first);
            CHECK(p.pos(2048) == p.parts[1].first && p.pos(4100) == p.parts[2].first + 4);
            vector<uint8_t> s(3000);
            CHECK(p.read(1500, s.size(), s.data()));   // across all three
            for (size_t j = 0; j < s.size(); j++)
                CHECK(s[j] == uint8_t((1500 + j) % 251));
            CHECK(!p.read(6000, 145, s.data()));
            fio::RowLru prow;
            prow.init_flat(256, p.size);
            CHECK(prow.load_flat(0, [&](size_t o, size_t n, void* d) { return p.read(o, n, d); }));
            CHECK(prow.get(9, b[0]));
            for (int j = 0; j < 256; j++)
                CHECK(b[0][j] == uint8_t((9 * 256 + j) % 251));
            CHECK(m.load(fbr::model_part(path, "mtp"), false, direct));
            CHECK(a.f == m.get("draft").f);
            vector<uint8_t> asset;
            CHECK(m.asset("draft_vocab.bin", asset) && asset == vector<uint8_t>({ 7, 0, 0, 0 }));
            m.load_host("a");
            m.load_host("p");
            for (size_t i = 0; i < p.size; i++)
                CHECK(p.data[i] == uint8_t(i % 251));
            for (size_t i = 0; i < a.size; i++)
                CHECK(a.data[i] == uint8_t(i));
            fbr::Model mapped;
            CHECK(mapped.load(path, true));
            const auto& t = mapped.get("a");
            CHECK(memcmp(t.data, a.data, a.size) == 0);
            const auto& mp = mapped.get("p");
            CHECK(!mp.data && mp.row(17)[5] == uint8_t((17 * 256 + 5) % 251) && mp.row(8)[0] == uint8_t(2048 % 251));
        }
    {   // a patch: its tensor read in place of the package's, only over the tensor it was made for
        fbr::Model m;
        CHECK(m.load(dir + "/small.zip"));
        CHECK(m.patch(dir + "/patch.zip", false));
        const auto& a = m.get("a");
        uint8_t b[300];
        CHECK(a.size == 8192 && a.read(4000, sizeof b, b));
        for (size_t j = 0; j < sizeof b; j++)
            CHECK(b[j] == uint8_t(255 - (4000 + j) % 256));
        CHECK(m.get("p").size == 6144);
        vector<uint8_t> asset;
        CHECK(m.asset("draft_vocab.bin", asset));
        for (const char* name : { "patch-other-build.zip", "patch-no-tensor.zip" }) {
            fbr::Model n;
            CHECK(n.load(dir + "/small.zip") && !n.patch(dir + "/" + name, false));
        }
    }
    for (const char* name : { "compressed.zip", "truncated.zip", "missing.zip", "bad-size.zip", "missing-part.zip", "bad-offset.zip", "duplicate.zip" }) {
        fbr::Model m;
        CHECK(!m.load(dir + "/" + name));
    }

    printf("ZIP: buffered, direct, concurrent, batched, mapped, ZIP64 offsets, tensors in parts, MTP, patches and malformed archives passed\n");
}
