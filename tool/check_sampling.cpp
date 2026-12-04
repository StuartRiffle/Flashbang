#include "../rt/qfn.h"
#include <cstdio>

Glue g_glue = glue_base();

int main() {
    int failed = 0;
    auto check = [&](bool ok, const char* name) {
        printf("%s: %s\n", name, ok ? "ok" : "FAIL");
        failed += !ok;
    };

    vector<float> logits(qfn::Model::NV, 4.f), row(qfn::Model::NV);
    qfn::Seq q;
    const vector<int> draft{ 30, 40 };
    check(q.adjust(logits.data(), row, draft, 1, 0, -1) == logits.data(), "default avoids a copy");
    q.min_new = 2;
    q.stop = { 5 };
    q.gen = 0;
    auto p = q.adjust(logits.data(), row, draft, 1, 0, -1);
    check(std::isinf(p[5]) && p[5] < 0, "stop masked before minimum");
    q.gen = 1;
    p = q.adjust(logits.data(), row, draft, 2, 1, 40);
    check(p[5] == 4, "second accepted row reaches minimum");
    q.min_new = 0;
    q.smp.repeat = 2;
    q.smp.repeat_last_n = 2;
    q.toks = { 10, 20 };
    p = q.adjust(logits.data(), row, draft, 1, 0, -1);
    check(p[10] == 4 && p[20] == 2 && p[30] == 2 && p[40] == 4, "repetition history excludes unverified draft");
    p = q.adjust(logits.data(), row, draft, 2, 1, 40);
    check(p[20] == 4 && p[30] == 2 && p[40] == 2, "accepted draft extends repetition history");
    q.smp.repeat = 1;
    q.smp.presence = .5f;
    q.smp.frequency = .25f;
    q.generated = { { 40, 2 } };
    p = q.adjust(logits.data(), row, draft, 2, 1, 40);
    check(p[40] == 2.75f && p[30] == 4, "accepted row includes first output in frequency count");
    p = q.adjust(logits.data(), row, draft, 2, 1, 30);
    check(p[40] == 3 && p[30] == 3.25f, "new draft token gets presence penalty once");
    q.bias = { { 50, -9.f } };
    p = q.adjust(logits.data(), row, draft, 1, 0, -1);
    check(p[50] == -5, "logit bias");
    std::fill(logits.begin(), logits.end(), -INFINITY);
    logits[5] = 0;
    logits[6] = -2;
    qfn::Sampling sp;
    sp.temp = 1;
    sp.top_k = 2;
    sp.min_p = .2f;
    std::mt19937 rng(1);
    bool ok = true;
    for (int i = 0; i < 100; i++)
        ok &= qfn::Model::sample(logits.data(), sp, rng) == 5;
    check(ok, "min_p removes candidates below relative probability");
    std::fill(logits.begin(), logits.end(), -14.1f);
    logits[0] = 0;
    sp.top_k = 0;
    sp.min_p = 0;
    bool tail = false;
    for (int i = 0; i < 64; i++)
        tail |= qfn::Model::sample(logits.data(), sp, rng) != 0;
    check(tail, "unrestricted sampling retains collective probability of low logits");
    printf("failures: %d\n", failed);
    return failed != 0;
}
