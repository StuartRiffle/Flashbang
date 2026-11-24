#pragma once
#include "../src/std.h"
#include "qfn.h"
#include "config.h"
#include <condition_variable>
#include <thread>
#include <bit>

namespace inspect {
inline string catalog(const fbr::Model& model) {
    string out = ",\"tensors\":[";
    for (const auto& [name, t] : model.t) {
        if (out.back() != '[')
            out += ',';
        out += "[\"" + Config::esc(name) + "\",\"" + fb::kTypes[t.type].name + "\"," + to_string(t.size) + ",[";
        for (int i = 0; i < 4; i++)
            out += (i ? "," : "") + to_string(t.ne[i]);
        out += "]]";
    }

    return out + "]";
}

// every value of the tensor, decoded in chunks: the moments, and the quantiles from a histogram over the floats' top
// 20 bits in order (a relative precision of 1/2048 at any scale, so outliers do not blur the bulk)
inline string sample(const fbr::Model& model, const string& name) {
    const string head = "{\"name\":\"" + Config::esc(name) + "\",";
    const auto* t = model.find(name);
    if (!t)
        return head + "\"error\":\"Tensor is unavailable\"}";

    const auto& type = fb::kTypes[t->type];
    const size_t unit = std::max(32, type.block), nb = unit / type.block * type.bytes, chunk = 8192 * nb;
    const size_t elements = t->size / type.bytes * type.block;
    vector<uint8_t> data(chunk);
    vector<float> decoded(chunk / nb * unit);
    vector<uint32_t> hist(1 << 20);
    const auto key = [](float v) { const uint32_t u = std::bit_cast<uint32_t>(v); return u >> 31 ? ~u : u | 0x80000000u; };
    double sum = 0, square = 0;
    size_t count = 0, zeros = 0;
    float lo = INFINITY, hi = -INFINITY;
    // a big tensor's from evenly spread chunks, about 1 GiB of it (count < total says so)
    const size_t cap = (size_t)1 << 30, step = std::max(chunk, t->size > cap ? t->size / (cap / chunk) / nb * nb : chunk);
    for (size_t off = 0; off < t->size; off += step) {
        const size_t n = std::min(chunk, t->size - off), m = n / type.bytes * type.block;
        std::fill(data.begin(), data.end(), 0);
        if (!t->read(off, n, data.data()))
            return head + "\"error\":\"Tensor read failed\"}";

        qfn::deq(t->type, data.data(), (int)((m + unit - 1) / unit * unit), decoded.data());
        for (size_t k = 0; k < m; k++) {
            const float v = decoded[k];
            if (!std::isfinite(v))
                continue;

            hist[key(v) >> 12]++;
            count++;
            sum += v;
            square += (double)v * v;
            zeros += v == 0;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }

    if (!count)
        return head + "\"error\":\"No finite values\"}";

    const double mean = sum / count;
    std::ostringstream out;
    out.precision(8);
    out << head << "\"count\":" << count << ",\"total\":" << elements << ",\"mean\":" << mean
        << ",\"std\":" << std::sqrt(std::max(0.0, square / count - mean * mean)) << ",\"rms\":" << std::sqrt(square / count)
        << ",\"zeros\":" << zeros << ",\"min\":" << lo << ",\"max\":" << hi << ",\"values\":[";
    const size_t points = std::min<size_t>(2048, count);
    size_t bin = 0, below = hist[0];
    for (size_t i = 0; i < points; i++) {
        const size_t rank = points == 1 ? 0 : i * (count - 1) / (points - 1);
        while (below <= rank)
            below += hist[++bin];
        const uint32_t k = (uint32_t)bin << 12;
        const float v = i == 0 ? lo : i == points - 1 ? hi : std::bit_cast<float>(k >> 31 ? k & 0x7fffffffu : ~k);
        out << (i ? "," : "") << (std::isfinite(v) ? std::clamp(v, lo, hi) : lo);   // JSON has no nan
    }
    return out.str() + "]}";
}

// the histogram drawn at export (tool/histograms.py): "<tensor entry>.png" in the ZIP, base64, sent instead of sampling
inline string stored(const fbr::Model& model, const string& name) {
    const auto* t = model.find(name);
    const size_t at = t ? t->path.rfind('#') : string::npos;
    vector<uint8_t> b;
    if (at == string::npos || !model.zip || !model.zip->read(t->path.substr(at + 1) + ".png", b))
        return "";

    static const char* A = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    string out = "{\"name\":\"" + Config::esc(name) + "\",\"png\":\"";
    for (size_t i = 0; i < b.size(); i += 3) {
        const size_t r = std::min<size_t>(3, b.size() - i);
        const uint32_t v = b[i] << 16 | (r > 1 ? b[i + 1] << 8 : 0) | (r > 2 ? b[i + 2] : 0);
        for (size_t k = 0; k < 4; k++)
            out += k <= r ? A[v >> (18 - 6 * k) & 63] : '=';
    }
    return out + "\"}";
}

struct Worker {
    mutex mu;
    condition_variable cv;
    string pending, result;
    bool stop = false;
    thread worker;
    Worker(const fbr::Model& model)
        : worker([&, this] {
              unique_lock lock(mu);
              while (true) {
                  cv.wait(lock, [&] { return stop || !pending.empty(); });
                  if (stop)
                      return;

                  string name = std::move(pending);
                  pending.clear();
                  lock.unlock();
                  auto value = stored(model, name);
                  if (value.empty())
                      value = sample(model, name);
                  lock.lock();
                  result = std::move(value);
              }
          }) {}
    ~Worker() {
        {
            lock_guard lock(mu);
            stop = true;
        }

        cv.notify_one();
        worker.join();
    }

    void request(string name) {
        {
            lock_guard lock(mu);
            pending = std::move(name);
        }

        cv.notify_one();
    }

    string take() {
        lock_guard lock(mu);
        string out;
        out.swap(result);
        return out;
    }
};
}
