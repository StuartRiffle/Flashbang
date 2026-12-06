#pragma once
// Copied drafts (copy_drafts): a sequence's own context as a drafter. Where the last three tokens occurred before,
// the occurrence whose match reaches furthest back, and the tokens that followed it, as the next step's drafts. Each
// draft's chance to stand is learned per bin (how far the match reaches, whether the first agrees with the model's
// draft) and draft index, as the share that stood (or would have: verified or not) of those recent steps' samples
// reached (RUNTIME.md 2.1).
#include "../src/std.h"
#include <algorithm>
#include <array>

namespace qfn {

inline int copy_depth = 0;   // copied drafts a step at most (copy_drafts; 0: off)

constexpr int CMAX = 7;    // copied drafts a step, most
constexpr int CBINS = 12;  // calibration bins: 6 match lengths, the first draft agreeing with the model's or not

struct CopyIndex {
    unordered_map<uint64_t, std::array<int, 4>> at;   // a trigram -> the latest positions it ends at, newest first (-1: none)
    int n = 0;                                         // tokens indexed

    static uint64_t key(int a, int b, int c) {
        return (uint32_t)a * 0x9e3779b97f4a7c15ull ^ (uint32_t)b * 0xc2b2ae3d27d4eb4full ^ (uint32_t)c * 0x165667b19e3779f9ull;
    }

    void add(const vector<int>& t) {
        if (n > (int)t.size())   // its sequence started again
            *this = {};
        for (; n < (int)t.size(); n++)
            if (n >= 2) {
                auto& a = at.try_emplace(key(t[n - 2], t[n - 1], t[n]), std::array<int, 4>{ -1, -1, -1, -1 }).first->second;
                std::move_backward(a.begin(), a.end() - 1, a.end());
                a[0] = n;
            }
    }

    // up to k drafts after next (the context: t, then next) into out; returns how far the match reaches (0: none)
    int find(const vector<int>& t, int next, int k, vector<int>& out) {
        out.clear();
        add(t);
        const int e = (int)t.size();   // next's position
        if (e < 2)
            return 0;

        auto c = [&](int i) { return i < e ? t[i] : i == e ? next : out[i - e - 1]; };
        auto it = at.find(key(t[e - 2], t[e - 1], next));
        if (it == at.end())
            return 0;

        int best = -1, len = 0;
        for (int p : it->second) {
            int j = 0;
            while (p >= 0 && j < 64 && j <= p && c(p - j) == c(e - j))
                j++;
            if (p >= 0 && j > len) {
                len = j;
                best = p;
            }
        }
        if (len < 3)   // (a hash collision)
            return 0;

        for (int i = 1; i <= k; i++)
            out.push_back(c(best + i));
        return len;
    }
};

// bin of a match of len tokens: 3, 4-5, 6-9, 10-17, 18-33, 34 and more; + 6 when the first draft is the model's
inline int copy_bin(int len, bool agree) {
    return (len < 4 ? 0 : len < 6 ? 1 : len < 10 ? 2 : len < 18 ? 3 : len < 34 ? 4 : 5) + (agree ? 6 : 0);
}

// a copied draft's chance to stand, given the ones before it stood: by bin and index, from a prior worth four by how far
// the match reaches (about what edits of code measured: short matches stand 50 - 60%, the longest 99%). Each decode
// step every count gives up 1% to the prior, so the last hundred or so steps decide a bin and index, and one not
// reached for a few hundred steps is back near its prior
struct CopyCal {
    static constexpr double P[6] = { 0.6, 0.6, 0.6, 0.9, 0.95, 0.98 }, W = 4;
    double stood[CBINS][CMAX], seen[CBINS][CMAX];

    CopyCal() {
        for (int b = 0; b < CBINS; b++)
            for (int i = 0; i < CMAX; i++)
                stood[b][i] = W * P[b % 6], seen[b][i] = W;
    }

    double at(int b, int i) const { return stood[b][i] / seen[b][i]; }

    void add(int b, int i, bool ok) {
        stood[b][i] += ok;
        seen[b][i]++;
    }

    void age() {   // a decode step
        for (int b = 0; b < CBINS; b++)
            for (int i = 0; i < CMAX; i++) {
                stood[b][i] = 0.99 * stood[b][i] + 0.01 * W * P[b % 6];
                seen[b][i] = 0.99 * seen[b][i] + 0.01 * W;
            }
    }
};

}   // namespace qfn
