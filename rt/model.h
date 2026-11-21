#pragma once
// Stored ZIP or legacy manifest + tensor tree, read with positional IO; fbref maps them instead.
// `data` is set only for a mapped tensor or one read whole into host memory (load_host).
#include "../src/std.h"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include "../src/common.h"
#include "fileio.h"
#include <memory>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include "zip.h"

namespace fbr {

struct Tensor {
    string name, path;
    fb::Type type = fb::T_F32;
    int64_t ne[4] = { 1, 1, 1, 1 };   // elements per row, rows, planes, ..
    const uint8_t* data = nullptr;    // mapped or in host memory (else null)
    size_t size = 0, offset = 0;      // bytes, start in the backing file
    shared_ptr<fio::File> f;
    shared_ptr<const uint8_t> mapping;

    bool read(size_t off, size_t n, void* dst) const { return off <= size && n <= size - off && f->read(offset + off, n, dst); }

    // bytes per row
    size_t nb1() const { return (size_t)(ne[0] / fb::kTypes[type].block) * fb::kTypes[type].bytes; }

    const uint8_t* row(int64_t i) const { return data + i * nb1(); }

    const float* f32() const {
        if (type != fb::T_F32) {
            fprintf(stderr, "%s: not f32\n", name.c_str());
            exit(1);
        }

        return (const float*)data;
    }
};

inline fb::Type type_from_ext(const string& e) {
    if (e == "fp32")
        return fb::T_F32;

    if (e == "fp16")
        return fb::T_F16;

    for (int t = 0; t < fb::T_COUNT; t++)
        if (_stricmp(e.c_str(), fb::kTypes[t].name) == 0)
            return (fb::Type)t;
    fprintf(stderr, "unknown tensor type %s\n", e.c_str());
    exit(1);
}

inline const uint8_t* map_file(const string& path, size_t& size) {
#ifdef _WIN32
    HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE)
        return nullptr;

    LARGE_INTEGER sz;
    GetFileSizeEx(f, &sz);
    size = (size_t)sz.QuadPart;
    HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
    void* p = m ? MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0) : nullptr;
    if (m)
        CloseHandle(m);
    CloseHandle(f);
    return (const uint8_t*)p;
#else
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
        return nullptr;

    struct stat st;
    fstat(fd, &st);
    size = (size_t)st.st_size;
    void* p = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    return p == MAP_FAILED ? nullptr : (const uint8_t*)p;
#endif
}

struct Model {
    string root;                                // tree folder or archive filename
    unordered_map<string, vector<string>> hp;   // hyperparameters
    unordered_map<string, Tensor> t;
    vector<vector<uint8_t>> host;   // tensors read into host memory
    unordered_map<string, shared_ptr<Zip>> archives;
    shared_ptr<Zip> zip;

    // map: memory-map every tensor (fbref); else files opened on first read, direct: bypassing the OS file cache
    bool load(const string& manifest, bool map = false, bool direct = false) {
        heap::Scope scope(heap::Model);
        const size_t sep = manifest.find('#');
        const string path = manifest.substr(0, sep);
        zip.reset();
        string text;
        if (zipped(path)) {
            auto& z = archives[path];
            if (!z) {
                auto next = make_shared<Zip>();
                if (!next->load(path, direct)) {
                    fprintf(stderr, "cannot read stored ZIP %s\n", path.c_str());
                    return false;
                }

                z = next;
            }

            zip = z;
            root = path;
            vector<uint8_t> b;
            if (!zip->read(sep == string::npos ? "manifest.txt" : manifest.substr(sep + 1), b))
                return false;

            text.assign(b.begin(), b.end());
            if (map && !zip->data) {
                size_t size = 0;
                const auto* p = map_file(path, size);
                if (!p)
                    return false;

                zip->data = shared_ptr<const uint8_t>(p, [size](const uint8_t* q) {
#ifdef _WIN32
                    UnmapViewOfFile(q);
#else
                    munmap((void*)q, size);
#endif
                });
            }
        } else {
            std::ifstream f(manifest);
            if (!f)
                return false;

            text.assign(std::istreambuf_iterator<char>(f), {});
        }

        std::istringstream in(text);
        for (string line; std::getline(in, line);) {
            std::istringstream s(line);
            string kind, key;
            s >> kind >> key;
            if (kind == "root") {
                if (!zip)
                    root = key;
            } else if (kind == "hp") {
                for (string v; s >> v;)
                    hp[key].push_back(v);
            } else if (kind == "t") {   // t <name> <type> <ne ...> <file>
                Tensor x;
                x.name = key;
                vector<string> f;
                for (string v; s >> v;)
                    f.push_back(v);
                if (f.size() < 3 || f.size() > 6)
                    return false;

                x.type = type_from_ext(f[0]);
                for (size_t i = 1; i + 1 < f.size() && i <= 4; i++)
                    x.ne[i - 1] = std::stoll(f[i]);
                x.path = root + (zip ? "#" : "/") + f.back();
                if (zip) {
                    auto it = zip->entries.find(f.back());
                    if (it == zip->entries.end())
                        return false;

                    x.f = zip->file;
                    x.size = it->second.size;
                    x.offset = it->second.off;
                    if (map)
                        x.data = zip->data.get() + x.offset;
                } else {
                    x.f = make_shared<fio::File>();
                    if (map ? !(x.data = map_file(x.path, x.size)) : !x.f->init(x.path, direct)) {
                        fprintf(stderr, "cannot open %s\n", x.path.c_str());
                        return false;
                    }

                    if (!map)
                        x.size = x.f->size;
                    else
                        x.mapping = shared_ptr<const uint8_t>(x.data, [size = x.size](const uint8_t* p) {
#ifdef _WIN32
                            UnmapViewOfFile(p);
#else
                        munmap((void*)p, size);
#endif
                        });
                }

                size_t expected = x.nb1();
                for (int i = 1; i < 4; i++) {
                    if (x.ne[i] <= 0 || expected > SIZE_MAX / x.ne[i])
                        return false;

                    expected *= x.ne[i];
                }

                if (x.ne[0] <= 0 || x.ne[0] % fb::kTypes[x.type].block || expected != x.size)
                    return false;

                t[key] = x;
            }
        }

        return true;
    }

    bool asset(const string& name, vector<uint8_t>& out) const {
        if (zip)
            return zip->read(name, out);

        std::ifstream f(root + "/" + name, std::ios::binary);
        if (!f)
            return false;

        out.assign(std::istreambuf_iterator<char>(f), {});
        return true;
    }

    const Tensor& get(const string& n) const {
        auto it = t.find(n);
        if (it == t.end()) {
            fprintf(stderr, "missing tensor %s\n", n.c_str());
            exit(1);
        }

        return it->second;
    }

    const Tensor* find(const string& n) const {
        auto it = t.find(n);
        return it == t.end() ? nullptr : &it->second;
    }

    // the whole tensor into host memory (the token embeddings: the CPU gathers rows of it every step)
    void load_host(const string& n) {
        heap::Scope scope(heap::Embeddings);
        Tensor& x = t.at(n);
        if (x.data)
            return;

        host.emplace_back(x.size);
        fio::mem_local(host.back().data(), x.size);
        if (!x.read(0, x.size, host.back().data())) {
            fprintf(stderr, "cannot read %s\n", x.path.c_str());
            exit(1);
        }

        x.data = host.back().data();
    }

    // hyperparameter k's value i, as an integer or a float
    int64_t hpi(const string& k, int i = 0) const { return std::stoll(hp.at(k).at(i)); }
    double hpf(const string& k, int i = 0) const { return std::stod(hp.at(k).at(i)); }
};

}
