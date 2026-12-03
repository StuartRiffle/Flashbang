#pragma once
// A dense hybrid model, llama.cpp's `qwen35` (model/qwen-3.8-27b.h, model/qwen-3.5-9b.h): 3 of 4 layers
// Gated DeltaNet and every 4th gated attention, each mixer followed by a SwiGLU FFN; a pre-norm residual, no experts.
// The shape comes from the model's ModelInfo (shape()). The forward pass
// (llama.cpp src/models/qwen35.cpp):
//   x = E[tok];  per layer: x += mixer(RMSNorm(x; attn_norm));  x += FFN(RMSNorm(x; post_attention_norm))
//   logits = W_out RMSNorm(x; output_norm)
//   GDN as QFN's (same heads: 16 k, 48 v, 128; v head h uses k head h % 16) but its gated norm uses SiLU(z);
//   attention as QFN's with 4 kv heads.
// The step machinery is qfn.h's: one GPU job per layer (a CUDA graph up to graph_max tokens), the residual through
// pinned host memory at a stage boundary, the embedding and the sampling on the CPU. MTP drafts as QFN's, from the
// model's nextn layer (blk.<NL>, vLLM's qwen3_next_mtp):
//   x = W_eh [RMSNorm(E[next]; enorm) | RMSNorm(RMSNorm(x_L; output_norm); hnorm)];  one attention layer with its FFN;
//   draft = argmax W_out RMSNorm(x; shared_head_norm)
// and chained (mtp_depth > 1) as QFN's, each further draft from the layer again with RMSNorm(x; shared_head_norm) in
// place of RMSNorm(x_L; output_norm) and the previous draft as next, one position on.
#include "../src/std.h"
#include "qfn.h"

namespace dn {
using qfn::Seg;
using qfn::Wt;

// the model's shape, set once by shape() before any Model exists (the head sizes are the kernels': 128 and 256)
inline int D = 0;                  // residual width
inline int FF = 0;                 // FFN width
inline int NL = 0;                 // layers: GDN, and attention every 4th (l % 4 == 3)
inline int NATT = 0;               // attention layers
inline int NGDN = 0;               // GDN layers
constexpr int GK = 16, GD = 128;   // GDN k heads, head size
inline int GV = 0;                 // GDN v heads
inline int QKV = 0;                // GDN q | k | v row
inline int AH = 0;                 // attention q heads
inline int AKV = 0;                // attention kv heads
constexpr int AD = 256;            // attention head size
inline int NV = 0;                 // vocabulary

// the step's limits
constexpr int TMAX = MT, LMAX = MS;   // tokens and logit rows per step
inline int& CTX = context_tokens;

inline bool attn(int l) {
    return l % 4 == 3;
}

// one wave's view of one pipeline stage, as qfn::Model's
struct Model {
    struct Layer {
        Wt attn_norm, ffn_norm;   // pre-norms of the mixer and of the FFN (post_attention_norm)

        // GDN mixer
        Wt qkv;                 // q | k | v projection
        Wt gate;                // output gate (z)
        Wt beta, alpha;         // per v head: write strength, decay
        Wt conv;                // causal conv over q | k | v (kernel 4)
        Wt A, dtb;              // decay rate, its dt bias
        Wt ssm_norm, ssm_out;   // gated RMSNorm, output projection

        // attention mixer
        Wt q, k, v, o;       // projections (q rows carry the output gate)
        Wt q_norm, k_norm;   // per-head RMSNorms

        // FFN
        Wt ffn_gate, ffn_up, ffn_down;   // SwiGLU
    };

    // the nextn (MTP) layer: an input projection, then an attention layer with its FFN, and the head's norm
    struct MtpWeights {
        Wt enorm, hnorm;   // RMSNorms of the next token's embedding and of the hidden state
        Wt eh_proj;        // their concatenation's projection
        Wt attn_norm, ffn_norm;
        Wt q, k, v, o;
        Wt q_norm, k_norm;
        Wt ffn_gate, ffn_up, ffn_down;
        Wt head_norm;   // ahead of the lm head (shared_head_norm)
    };

    TensorCache& tc;
    GpuLane* g;            // this stage's GPU
    CpuLane* cpu;          // the CPU workers' shared queue (embedding, sampling)
    int l0 = 0, l1 = NL;   // its layers: l0 .. l1 - 1
    int nslot = 1;         // sequence slots
    float* att_tmp = nullptr;
    int npage = 32;   // KV pages in the pool

    // hyperparameters
    float eps = 1e-6f;   // RMSNorm epsilon
    float rope_base = 1e7f;

    // weights
    vector<Layer> L = vector<Layer>(NL);
    Wt out_norm, out;   // the head: RMSNorm, lm head

    // ---- device workspace (this wave's), rows of up to TMAX + 2 tokens
    float* X;              // the residual
    float* H;              // a sublayer's normed input
    float* y;              // a sublayer's output, added to X
    float* qkvb;           // GDN: q | k | v rows
    float* z;              // GDN: output gate
    float *bb, *aa;        // GDN: beta, alpha per v head
    float* yb;             // GDN: the delta rule's output per v head
    float* qg;             // attention: q | gate per head
    float* q;              // attention: q normed and rotated
    float *kk, *vv;        // attention: k (normed and rotated in place), v
    float* att;            // attention: gated output
    float *fg, *fu;        // FFN gate / up rows (SwiGLU into fg)
    float* Xg = nullptr;   // the head: the residual rows with logits
    float* logits = nullptr;
    Meta* md;      // the step's metadata
    CuAct act{};   // fbcu's quantized activations

    // ---- sequence state of nslot slots ([slot][layer][...]) and the KV pages ([layer][page][...]), wave 0's; strides
    // in elements
    void* S = nullptr;                   // GDN state, format sfmt
    float* ctail = nullptr;              // conv tails: the last 3 inputs
    void *Kc = nullptr, *Vc = nullptr;   // KV cache pages, format kvt
    int kvt = KV_F16;                    // KV cache format (ops.h KV_*)
    int sfmt = 2;                        // GDN state format: 0 f32, 1 f16, 2 bf16
    int n2 = 0;                          // slots with more than one recurrent-state buffer (those that may draft)
    int nbuf = qfn::mtp_depth + 1;       // a chain slot's buffers: one more than the drafts a step (other drafting slots: 2)
    int nc() const { return std::min(n2, qfn::mtp_chain); }   // the chain slots: the first drafting ones
    size_t sS = 0, sC = 0;               // per recurrent-state buffer: GDN state, conv tail
    size_t sKV = 0;                      // per page: one layer's K (or V) elements

    // ---- pinned host staging
    float* hX;                  // the residual: the CPU's embedding, or the previous stage's
    float* hlogits = nullptr;   // logits (last stage)
    Meta* hm;                   // the step's metadata

    // ---- the MTP draft layer (last stage): weights, its KV cache (one attention layer, in the same pages), workspace,
    // staging
    bool has_mtp = false;
    MtpWeights mtp;
    void *Km = nullptr, *Vm = nullptr;   // its KV cache pages
    size_t sKm = 0;                      // per page: K (or V) elements
    float* xm = nullptr;                 // its residual
    float* cat = nullptr;                // its input: [normed embedding | normed hidden state]
    float* me = nullptr;                 // the next tokens' embeddings
    int* mrow = nullptr;                 // per MTP row: its row of X
    int* dids = nullptr;                 // the drafts
    float* amx = nullptr;                // the draft argmax's scratch
    Meta* mm = nullptr;                  // its metadata
    Meta* hmm = nullptr;                 // host staging of mm, mrow, dids and the embeddings
    int* hmrow = nullptr;
    int* hdids = nullptr;
    float* hme = nullptr;
    int mtp_rows = 0, mtp_drafts = 0;   // MTP rows and draft rows of the current step (set by its CPU job)
    int mtp_levels = 1;                 // and its chain's levels (1: no chain, no segment's would be verified)
    int mtp_key() const { return 65536 + (mtp_levels > 1) * 1024 + mtp_drafts; }   // its graph
    vector<int> dvoc;                   // the draft head's token subset (empty: the whole vocabulary)
    Wt dhead;                           // its rows of the lm head
    int* dvmap = nullptr;               // draft head row -> token
    // the MTP chain (depth > 1), as qfn::Model's: each level runs the layer on the previous level's draft rows (their
    // output after the head's norm, Xg) and their drafts' embeddings (embT, the subset's rows in bf16, through einv) one
    // position on (mc); levels whose positions a sequence's pages do not hold run at position 0 of the trash page of the
    // MTP KV cache
    int depth = qfn::mtp_depth;
    uint16_t* embT = nullptr;
    int* einv = nullptr;                         // token -> its embT row (-1: not in the subset)
    int trash = -1;                              // the MTP KV cache's page past npage
    Meta *mc = nullptr, *hmc = nullptr;          // a Meta per level after the first, and its host staging
    float *dprob = nullptr, *hdprob = nullptr;   // the draft head's probability of each draft (dids' layout)

    // CUDA graphs of the layer jobs, as qfn::Model's
    int graph_max = 16;
    GraphCache graphs;

    // the state's layout, as qfn::Model's (no n-gram history); set by shape()
    static inline int NLAY = 0;
    static inline int SW = 0;
    static inline int CW = 0;
    static inline int KVW = 0;
    static constexpr size_t PB = 0;

    Model(TensorCache& t, GpuLane* gl, CpuLane* c, int a, int b, int ns) : tc(t), g(gl), cpu(c), l0(a), l1(b), nslot(ns) {}

    static int gdn_before(int l) { return l - l / 4; }   // GDN layers below layer l
    static int att_before(int l) { return l / 4; }       // attention layers below layer l
    int sbytes() const { return sfmt ? 2 : 4; }          // bytes of a GDN state element

    // ---- setup

    // a dense weight: its device copy (or the host's)
    Wt w(const string& name) {
        const fbr::Tensor& t = tc.model.get(name);
        const TEntry* e = tc.find(name);
        return { e ? e->ptr : t.data, t.type, t.nb1(), (int)t.ne[0], (int)t.ne[1] };
    }

    // the state's strides
    void sizes() {
        const size_t ngdn = gdn_before(l1) - gdn_before(l0);
        sS = ngdn * GV * GD * GD;
        sC = ngdn * 3 * QKV;
        sKV = (size_t)KP * AKV * AD;
    }

    // the sequence state of nslot slots, n2 of them with 2 recurrent-state buffers or (chain slots) nbuf, and npage KV
    // pages; dv(floats, label) allocates
    template <class F> void state_buffers(F dv) {
        sizes();
        const size_t nb = sbuf_first(nslot, n2, nc(), nbuf);   // recurrent-state buffers
        const size_t na = att_before(l1) - att_before(l0);   // attention layers
        S = dv(sS * nb * sbytes() / 4, "GDN recurrent state");
        ctail = dv(sC * nb, "Convolution tails");
        Kc = dv(na * npage * sKV * kv_bytes(kvt) / 4, "KV cache: keys");
        Vc = dv(na * npage * sKV * kv_bytes(kvt) / 4, "KV cache: values");
        sKm = has_mtp ? (size_t)KP * AKV * AD : 0;
        if (has_mtp) {
            const size_t np = npage + (depth > 1);   // and the chain's trash page
            Km = dv(np * sKm * kv_bytes(kvt) / 4, "MTP KV keys");
            Vm = dv(np * sKm * kv_bytes(kvt) / 4, "MTP KV values");
            trash = depth > 1 ? npage : -1;
        }

        if (has_mtp && depth > 1) {   // the chain's draft embeddings: the subset's rows of token_embd in bf16
            embT = (uint16_t*)dv((dvoc.size() * D + 1) / 2, "MTP chain embeddings");
            einv = (int*)dv(NV, "MTP chain embeddings");
            if (einv) {   // not state_bytes' sizing
                const fbr::Tensor& te = tc.model.get("token_embd.weight");
                vector<int> inv(NV, -1);
                vector<uint16_t> tab(dvoc.size() * D);
                vector<float> row(D);
                for (size_t i = 0; i < dvoc.size(); i++) {
                    inv[dvoc[i]] = (int)i;
                    qfn::deq(te.type, te.row(dvoc[i]), D, row.data());
                    for (int k = 0; k < D; k++) {   // round to nearest even
                        uint32_t u;
                        memcpy(&u, &row[k], 4);
                        tab[i * D + k] = (uint16_t)((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                    }
                }

                CK(cudaMemcpy(embT, tab.data(), tab.size() * 2, cudaMemcpyHostToDevice));
                CK(cudaMemcpy(einv, inv.data(), (size_t)NV * 4, cudaMemcpyHostToDevice));
            }
        }

        if (has_mtp && !dvoc.empty()) {   // the draft head, once for all waves
            const size_t ld = tc.model.get("output.weight").nb1();
            dhead.p = (const uint8_t*)dv((dvoc.size() * ld + 3) / 4, "MTP draft head");
            dvmap = (int*)dv(dvoc.size(), "MTP draft head");
        }
    }

    // wave 0's sequence state
    void share_state(const Model& w0) {
        sizes();
        nslot = w0.nslot;
        npage = w0.npage;
        kvt = w0.kvt;
        sfmt = w0.sfmt;
        n2 = w0.n2;
        nbuf = w0.nbuf;
        S = w0.S;
        ctail = w0.ctail;
        Kc = w0.Kc;
        Vc = w0.Vc;
        Km = w0.Km;
        Vm = w0.Vm;
        sKm = w0.sKm;
        dhead = w0.dhead;
        dvmap = w0.dvmap;
        embT = w0.embT;
        einv = w0.einv;
        trash = w0.trash;
    }

    // what state_buffers allocates (with each allocation's alignment), and 1 MiB
    size_t state_bytes() {
        size_t n = 0;
        state_buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (1u << 20);
    }

    // the workspace of this stage; dv(floats, label) returns a device buffer
    template <class F> void buffers(F dv) {
        const size_t T2 = TMAX + 2;
        X = dv(T2 * D, "workspace: X");
        H = dv(T2 * D, "workspace: H");
        y = dv(T2 * D, "workspace: y");
        qkvb = dv(T2 * QKV, "workspace: qkvb");
        z = dv(T2 * GV * GD, "workspace: z");
        bb = dv(T2 * GV, "workspace: bb");
        aa = dv(T2 * GV, "workspace: aa");
        yb = dv(T2 * GV * GD, "workspace: yb");
        qg = dv(T2 * AH * AD * 2, "workspace: qg");
        kk = dv(T2 * AKV * AD, "workspace: kk");
        vv = dv(T2 * AKV * AD, "workspace: vv");
        q = dv(T2 * AH * AD, "workspace: q");
        att = dv(T2 * AH * AD, "workspace: att");
        if (CTX > 4096)
            att_tmp = dv((size_t)T2 * 8 * AH * (AD + 2), "Attention scratch");
        fg = dv(T2 * FF, "workspace: fg");
        fu = dv(T2 * FF, "workspace: fu");
        if (l1 == NL) {
            logits = dv((LMAX + 2) * (size_t)NV, "Logits");
            Xg = dv(LMAX * (size_t)D, "workspace: Xg");
        }

        act.q = (int8_t*)dv(T2 * FF / 4, "workspace: act.q");
        act.s = dv(T2 * FF / 32, "workspace: act.s");
        act.m = dv(T2 * FF / 16, "workspace: act.m");
        md = (Meta*)dv(sizeof(Meta) / 4, "workspace: md");
        if (has_mtp) {
            xm = dv(T2 * D, "MTP workspace: xm");
            cat = dv(T2 * 2 * D, "MTP workspace: cat");
            me = dv(T2 * D, "MTP workspace: me");
            mrow = (int*)dv(T2, "MTP workspace: mrow");
            dids = (int*)dv(LMAX * depth, "MTP workspace: dids");
            amx = dv(LMAX * ARGMAX_SCRATCH, "MTP workspace: amx");
            mm = (Meta*)dv(sizeof(Meta) / 4, "MTP workspace: mm");
            if (depth > 1) {
                dprob = dv(LMAX * depth, "MTP workspace: dprob");
                mc = (Meta*)dv(sizeof(Meta) / 4 * (depth - 1), "MTP workspace: mc");
            }
        }
    }

    // what buffers allocates (with each allocation's alignment), and 16 MiB
    size_t vram_bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (16u << 20);
    }

    // the pinned staging of one stage (last: the last stage, with the logits and the MTP pass's)
    static size_t pinned_bytes(bool last) {
        const int dp = qfn::mtp_depth;
        const size_t head = last ? (LMAX + 2) * (size_t)NV + (TMAX + 2) * (size_t)(D + 1) + 2 * LMAX * dp : 0;
        return ((TMAX + 2) * (size_t)D + head) * 4 + (last ? dp + 1 : 2) * sizeof(Meta) + (4u << 20);
    }

    // workspace from vram; the sequence state (KV cache included) from sspace, or shared with wave 0's Model
    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        eps = (float)m.hpf("qwen35.attention.layer_norm_rms_epsilon");
        rope_base = (float)m.hpf("qwen35.rope.freq_base");

        // the stage's weights
        for (int l = l0; l < l1; l++) {
            const string b = "blk." + to_string(l) + ".";
            Layer& lw = L[l];
            lw.attn_norm = w(b + "attn_norm.weight");
            lw.ffn_norm = w(b + "post_attention_norm.weight");
            lw.ffn_gate = w(b + "ffn_gate.weight");
            lw.ffn_up = w(b + "ffn_up.weight");
            lw.ffn_down = w(b + "ffn_down.weight");
            if (attn(l)) {
                lw.q = w(b + "attn_q.weight");
                lw.k = w(b + "attn_k.weight");
                lw.v = w(b + "attn_v.weight");
                lw.o = w(b + "attn_output.weight");
                lw.q_norm = w(b + "attn_q_norm.weight");
                lw.k_norm = w(b + "attn_k_norm.weight");
            } else {
                lw.qkv = w(b + "attn_qkv.weight");
                lw.gate = w(b + "attn_gate.weight");
                lw.beta = w(b + "ssm_beta.weight");
                lw.alpha = w(b + "ssm_alpha.weight");
                lw.conv = w(b + "ssm_conv1d.weight");
                lw.A = w(b + "ssm_a");
                lw.dtb = w(b + "ssm_dt.bias");
                lw.ssm_norm = w(b + "ssm_norm.weight");
                lw.ssm_out = w(b + "ssm_out.weight");
            }
        }

        if (l1 == NL) {
            out_norm = w("output_norm.weight");
            out = w("output.weight");
        }

        // the nextn layer
        has_mtp = l1 == NL && has_mtp && tc.model.find("blk." + to_string(NL) + ".nextn.eh_proj.weight");
        if (has_mtp) {
            const string b = "blk." + to_string(NL) + ".";
            mtp.enorm = w(b + "nextn.enorm.weight");
            mtp.hnorm = w(b + "nextn.hnorm.weight");
            mtp.eh_proj = w(b + "nextn.eh_proj.weight");
            mtp.head_norm = w(b + "nextn.shared_head_norm.weight");
            mtp.attn_norm = w(b + "attn_norm.weight");
            mtp.ffn_norm = w(b + "post_attention_norm.weight");
            mtp.q = w(b + "attn_q.weight");
            mtp.k = w(b + "attn_k.weight");
            mtp.v = w(b + "attn_v.weight");
            mtp.o = w(b + "attn_output.weight");
            mtp.q_norm = w(b + "attn_q_norm.weight");
            mtp.k_norm = w(b + "attn_k_norm.weight");
            mtp.ffn_gate = w(b + "ffn_gate.weight");
            mtp.ffn_up = w(b + "ffn_up.weight");
            mtp.ffn_down = w(b + "ffn_down.weight");
        }

        // device buffers
        buffers(qfn::Model::space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(qfn::Model::space_dv(sspace));

        // pinned staging
        auto hp = [&](size_t n, const char* label) {   // n floats
            float* p = (float*)pinned->alloc(n * 4, label);
            if (!p) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }

            return p;
        };

        hX = hp((TMAX + 2) * (size_t)D, "staging: hX");
        if (l1 == NL)
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");

        // the draft head: the subset's rows of the lm head, gathered from its file
        if (has_mtp && !dvoc.empty() && !share) {
            const fbr::Tensor& o = tc.model.get("output.weight");
            const size_t ld = o.nb1();
            auto sub = TensorCache::gather(o, dvoc);
            CK(cudaMemcpy((void*)dhead.p, sub.data(), sub.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(dvmap, dvoc.data(), dvoc.size() * 4, cudaMemcpyHostToDevice));
            dhead.type = o.type;
            dhead.ld = ld;
            dhead.K = (int)o.ne[0];
            dhead.N = (int)dvoc.size();
        }

        // the MTP pass's staging
        if (has_mtp) {
            hmm = (Meta*)hp(sizeof(Meta) / 4, "staging: hmm");
            hmrow = (int*)hp(TMAX + 2, "staging: hmrow");
            hdids = (int*)hp(LMAX * depth, "staging: hdids");
            hme = hp((TMAX + 2) * (size_t)D, "staging: hme");
            if (depth > 1) {
                hdprob = hp(LMAX * depth, "staging: hdprob");
                hmc = (Meta*)hp(sizeof(Meta) / 4 * (depth - 1), "staging: hmc");
            }
        }
    }

    // zero a slot's recurrent state, every buffer of a drafting slot (slot < n2)
    void reset(int slot, cudaStream_t st) {
        const size_t b = sbuf_first(slot, n2, nc(), nbuf);   // its first buffer
        const size_t n = sbuf_count(slot, n2, nc(), nbuf);
        CK(cudaMemsetAsync((uint8_t*)S + b * sS * sbytes(), 0, n * sS * sbytes(), st));
        CK(cudaMemsetAsync(ctail + b * sC, 0, n * sC * 4, st));
    }

    // ---- CUDA graphs

    void clear_graphs() { graphs.clear(); }

    int attn_context() const { return hm->maxpos <= 4096 ? std::min(CTX, 4096) : CTX; }

    // f on stream st: a prepared graph of (key, T) when T <= graph_max
    void run(int key, int T, cudaStream_t st, const function<void(cudaStream_t)>& f) {
        const int group = key >= 65536 ? 65536 : key % 1024;
        if (hm->maxpos > 4096 && (group == 65536 || (group < NL && attn(group))))
            key |= 1 << 20;
        if (T > graph_max) {
            f(st);
            return;
        }

        graphs.run((uint64_t)key << 16 | T, st, f, group);
    }

    void prepare_graphs(int T, cudaStream_t st) {
        graphs.preparing = true;
        for (int path = 0; path < (CTX > 4096 ? 2 : 1); path++) {
            hm->maxpos = path ? CTX : std::min(CTX, 4096);
            for (int l = l0; l < l1; l++)
                if (!path || attn(l))
                    run(l, T, st, [&](cudaStream_t q) { layer(l, T, q); });
            if (l1 != NL)
                continue;

            if (!path && T <= LMAX)
                run(NL, T, st, [&](cudaStream_t q) { head(T, q); });
            if (has_mtp) {
                mtp_rows = T;
                for (mtp_levels = depth; mtp_levels >= 1; mtp_levels = mtp_levels > 1 ? 1 : 0)   // with the chain, without
                    for (mtp_drafts = std::min({ T, n2, LMAX }); mtp_drafts >= 0; mtp_drafts--)
                        run(mtp_key(), T, st, [&](cudaStream_t q) { mtp_layer(q); });
            }
        }

        hm->maxpos = mtp_rows = mtp_drafts = 0;
        mtp_levels = 1;
        graphs.preparing = false;
    }

    // ---- GPU pieces (on the lane's compute stream)

    // Y[M][N] = Xi[M][K] W^T: float weights by op_gemvf, quantized ones by fbcu
    void gemm(const Wt& wt, const float* Xi, float* Y, int M, cudaStream_t st) {
        if (wt.type == fb::T_F32 || wt.type == fb::T_F16 || wt.type == fb::T_BF16) {
            const int ft = wt.type == fb::T_F32 ? 0 : wt.type == fb::T_F16 ? 1 : 2;
            op_gemvf(wt.p, ft, Xi, Y, M, wt.N, wt.K, st);
            return;
        }

        const int Mp = M * wt.K % 256 ? (M + 1) & ~1 : M;   // cu_quant: M K % 256 == 0
        cu_quant(wt.type, Xi, Mp, wt.K, act);

        // GEMV up to 4 rows, then split-K MMA, in tiles of 32 rows up to 32: the 128-row tile costs as much at 9 rows as at
        // 128, and from 5 rows the 32-row tile beats the GEMV (27B Q4 on a 4090 + 3090, depth-3 drafts, bench --gen 256,
        // tok/s a stream: 8 streams 29.5 -> 40.3, 4 streams 48.8 -> 54.8; GEMV passes up to 16 rows, QFN's, 25.8; GEMV only
        // up to 2 rows 74.6 instead of 78.3 for one stream); its tiles: 128 columns
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, Mp, wt.N, wt.K, Mp <= 4 || wt.N % 128 ? CU_GEMV : Mp <= 32 ? CU_MMA32 : CU_MMA);
    }

    // layer l: the mixer (GDN, or attention every 4th layer) and the FFN, each a pre-norm residual sublayer
    void layer(int l, int T, cudaStream_t st) {
        Layer& lw = L[l];
        op_rms(X, D, H, D, (const float*)lw.attn_norm.p, 1, T, D, eps, st);
        if (attn(l)) {
            const size_t ko = (size_t)(att_before(l) - att_before(l0)) * npage * sKV * kv_bytes(kvt);
            void* Kl = (uint8_t*)Kc + ko;
            void* Vl = (uint8_t*)Vc + ko;
            gemm(lw.q, H, qg, T, st);
            gemm(lw.k, H, kk, T, st);
            gemm(lw.v, H, vv, T, st);
            op_rms(qg, 2 * AD, q, AD, (const float*)lw.q_norm.p, 1, T * AH, AD, eps, st);
            op_rms(kk, AD, kk, AD, (const float*)lw.k_norm.p, 1, T * AKV, AD, eps, st);
            op_rope(q, T * AH, AD, AH, 64, rope_base, md, st);
            op_rope(kk, T * AKV, AD, AKV, 64, rope_base, md, st);
            op_kv_append(kk, vv, Kl, Vl, sKV, kvt, AKV, T, md, st);
            op_attn(q, Kl, Vl, sKV, kvt, AH, AKV, qg, att, T, attn_context(), md, nullptr, st, att_tmp);
            gemm(lw.o, att, y, T, st);
        } else {
            const int gi = gdn_before(l) - gdn_before(l0);   // this stage's GDN layer
            float* tail = ctail + (size_t)gi * 3 * QKV;
            void* Sl = (uint8_t*)S + (size_t)gi * GV * GD * GD * sbytes();
            gemm(lw.qkv, H, qkvb, T, st);
            gemm(lw.gate, H, z, T, st);
            gemm(lw.beta, H, bb, T, st);
            gemm(lw.alpha, H, aa, T, st);
            op_conv_silu(qkvb, tail, sC, (const float*)lw.conv.p, T, QKV, md, st);
            op_l2heads(qkvb, T, QKV, 32, GD, st);
            op_gdn(qkvb, bb, aa, (const float*)lw.A.p, (const float*)lw.dtb.p, Sl, sfmt, sS, yb, GV, T, md, st);
            op_rms(yb, GD, yb, GD, (const float*)lw.ssm_norm.p, 1, T * GV, GD, eps, st);
            op_silumul(yb, z, (size_t)T * GV * GD, st);
            gemm(lw.ssm_out, yb, y, T, st);
        }

        op_add(X, y, (size_t)T * D, st);

        op_rms(X, D, H, D, (const float*)lw.ffn_norm.p, 1, T, D, eps, st);
        gemm(lw.ffn_gate, H, fg, T, st);
        gemm(lw.ffn_up, H, fu, T, st);
        op_swiglu(fg, fu, (size_t)T * FF, st);
        gemm(lw.ffn_down, fg, y, T, st);
        op_add(X, y, (size_t)T * D, st);
    }

    // the lm head over the step's logit rows (md->lrow)
    void head(int nlog, cudaStream_t st) {
        op_gather_rows(X, D, nlog, Xg, md, st);
        op_rms(Xg, D, Xg, D, (const float*)out_norm.p, 1, nlog, D, eps, st);
        gemm(out, Xg, logits, nlog, st);
    }

    // the MTP layer over the step's mtp_rows rows (mm: their slots and positions, mrow: their rows of X, me: the
    // embeddings of the tokens after them), then the draft head on its mtp_drafts rows (mm->lrow); the argmax is the
    // draft. With depth > 1 the chain (mtp_levels): each further level runs the layer on the draft rows' output after the head's norm
    // (vLLM's qwen3_5_mtp feeds that back) and their drafts' embeddings, one position on, into dids + level * LMAX (the
    // draft head's probability in dprob)
    void mtp_layer(cudaStream_t st) {
        const int T = mtp_rows, nf = mtp_drafts, nl = mtp_levels;
        op_gather_idx(X, D, mrow, T, xm, st);
        op_rms(xm, D, xm, D, (const float*)out_norm.p, 1, T, D, eps, st);
        if (!mtp_pass(T, nf, mm, dids, nullptr, st))
            return;

        for (int lv = 1; lv < nl; lv++) {
            op_copy(xm, Xg, (size_t)nf * D, st);   // (graphed: a kernel, not a cudaMemcpyAsync)
            op_embed_rows(embT, einv, dids + (lv - 1) * LMAX, nf, D, me, st);
            mtp_pass(nf, nf, mc + lv - 1, dids + lv * LMAX, dprob + lv * LMAX, st);
        }
    }

    // one pass of the MTP layer over T rows, their normed hidden state in xm and the next tokens' embeddings in me, at
    // the positions m gives (its KV rows there); then the draft head on m->lrow's nf rows (left in Xg after the head's
    // norm): argmax into did, softmax probability into prob (if given). False when there are no draft rows.
    bool mtp_pass(int T, int nf, const Meta* m, int* did, float* prob, cudaStream_t st) {
        // its input: [normed embedding | normed hidden state], projected
        op_rms(me, D, cat, 2 * D, (const float*)mtp.enorm.p, 1, T, D, eps, st);
        op_rms(xm, D, cat + D, 2 * D, (const float*)mtp.hnorm.p, 1, T, D, eps, st);
        gemm(mtp.eh_proj, cat, xm, T, st);

        // attention, over the MTP layer's own KV cache
        op_rms(xm, D, H, D, (const float*)mtp.attn_norm.p, 1, T, D, eps, st);
        gemm(mtp.q, H, qg, T, st);
        gemm(mtp.k, H, kk, T, st);
        gemm(mtp.v, H, vv, T, st);
        op_rms(qg, 2 * AD, q, AD, (const float*)mtp.q_norm.p, 1, T * AH, AD, eps, st);
        op_rms(kk, AD, kk, AD, (const float*)mtp.k_norm.p, 1, T * AKV, AD, eps, st);
        op_rope(q, T * AH, AD, AH, 64, rope_base, m, st);
        op_rope(kk, T * AKV, AD, AKV, 64, rope_base, m, st);
        op_kv_append(kk, vv, Km, Vm, sKm, kvt, AKV, T, m, st);
        if (!nf)
            return false;   // a prompt-only step just fills the MTP cache
        op_attn(q, Km, Vm, sKm, kvt, AH, AKV, qg, att, T, attn_context(), m, nullptr, st, att_tmp);
        gemm(mtp.o, att, y, T, st);
        op_add(xm, y, (size_t)T * D, st);

        // FFN
        op_rms(xm, D, H, D, (const float*)mtp.ffn_norm.p, 1, T, D, eps, st);
        gemm(mtp.ffn_gate, H, fg, T, st);
        gemm(mtp.ffn_up, H, fu, T, st);
        op_swiglu(fg, fu, (size_t)T * FF, st);
        gemm(mtp.ffn_down, fg, y, T, st);
        op_add(xm, y, (size_t)T * D, st);

        // the draft rows through the head (or the draft head's subset of it)
        op_gather_rows(xm, D, nf, Xg, m, st);
        op_rms(Xg, D, Xg, D, (const float*)mtp.head_norm.p, 1, nf, D, eps, st);
        if (dvoc.empty()) {
            gemm(out, Xg, logits, nf, st);
            op_argmax_rows(logits, nf, NV, nullptr, did, st, prob, amx);
        } else {
            gemm(dhead, Xg, logits, nf, st);
            op_argmax_rows(logits, nf, dhead.N, dvmap, did, st, prob, amx);
        }

        return true;
    }

    // ---- CPU pieces

    // the step's token rows t0 .. t1 - 1 into hX (an image's embedding in place of its pad token)
    void embed(const int* tok, const float* const* img, int t0, int t1) {
        const fbr::Tensor& t = tc.model.get("token_embd.weight");
        for (int i = t0; i < t1; i++) {
            if (img[i])
                memcpy(hX + (size_t)i * D, img[i], (size_t)D * 4);
            else
                qfn::deq(t.type, t.row(tok[i]), D, hX + (size_t)i * D);
        }
    }
};

// one wave: the stages in layer order
struct Pipe {
    vector<Model*> stages;
    int wave = 0;
    int residual = 0;   // residual_format at stage boundaries: 0 f32, 1 bf16 (read at plan time)

    // the stage of layer l
    Model& at(int l) {
        for (Model* m : stages)
            if (l < m->l1)
                return *m;
        return *stages.back();
    }

    Model& last() { return *stages.back(); }

    // one step of this wave, as qfn::Pipe::plan's: one GPU job per layer; fmtp: run the MTP pass
    Step* plan(shared_ptr<vector<Seg>> segs, uint32_t id, bool fmtp = false) {
        heap::Scope scope(heap::Scheduler);
        auto* s = new Step;
        s->id = id;
        s->wave = wave;
        s->t0 = now_ns();

        // the metadata: segments, each token's position and slot, the logit rows (a copy for every stage)
        vector<Seg>& sg = *segs;
        Meta& M = *stages[0]->hm;
        meta_init(M);
        int T = 0, nsample = 0;
        bool fresh = false;
        auto tok = make_shared<vector<int>>();            // every token of the step
        auto img = make_shared<vector<const float*>>();   // and its image embedding (null: text)
        M.nseg = (int)sg.size();
        M.nlog = 0;
        M.n2 = stages[0]->n2;
        M.nc = stages[0]->nc();
        M.nb = stages[0]->nbuf;
        for (int i = 0; i < M.nseg; i++) {
            Seg& g = sg[i];
            const int n = (int)g.tok.size(), p0 = (int)g.sq->toks.size();
            M.maxpos = std::max(M.maxpos, p0 + n);
            M.s0[i] = T;
            M.sn[i] = n;
            M.sslot[i] = g.sq->slot;
            M.sbuf[i] = g.sq->sbuf;
            M.ckpt[i] = g.draft >= 0 ? 0 : -1;   // with drafts: the state after each token but the last too
            for (int k = 0; k < n; k++) {
                M.pos[T + k] = p0 + k;
                M.slot[T + k] = g.sq->slot;
                M.tseg[T + k] = i;
                g.sq->rope(p0 + k, M.rp[T + k]);
                img->push_back(g.sq->erow(p0 + k));
            }

            M.poff[i] = M.npages;
            std::copy(g.sq->pages.begin(), g.sq->pages.end(), M.page + M.npages);
            M.npages += (int)g.sq->pages.size();
            g.lrow0 = M.nlog;
            g.p0 = p0;
            for (int k = n - g.nlog; k < n; k++)
                M.lrow[M.nlog++] = T + k;
            tok->insert(tok->end(), g.tok.begin(), g.tok.end());
            T += n;
            nsample += g.sample;
            fresh |= g.fresh;
            if (g.prompt)
                s->prefill += n;
        }

        M.T = T;
        for (size_t k = 1; k < stages.size(); k++)
            memcpy(stages[k]->hm, &M, meta_bytes(M));
        s->tokens = T;
        s->result = nsample;
        const int nlog = M.nlog;

        // job builders: a copy or GPU work on a stage's GPU
        auto copy = [&](Model& m, Copy what, int l, int dir, void* dst, const void* src, size_t n) {
            Job* j = add_job(s, m.g, K_COPY, l, dir);
            j->gpu = [dst, src, n](Job&, void* q) { CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, (cudaStream_t)q)); };
            j->aux = (uint32_t)n;
            j->what = what;
            return j;
        };

        auto gpu = [&](Model& m, Kind k, int l, function<void(cudaStream_t)> fn) {
            Job* j = add_job(s, m.g, k, l, 0);
            j->gpu = [fn](Job&, void* q) { fn((cudaStream_t)q); };
            return j;
        };

        // per stage: the metadata (and fresh slots' state reset) ahead of its first layer
        vector<Job*> pre(stages.size(), nullptr);
        for (size_t k = 0; k < stages.size(); k++) {
            Model* m = stages[k];
            pre[k] = copy(*m, C_META, -1, 1, m->md, m->hm, meta_bytes(*m->hm));
            if (fresh) {
                Job* r = gpu(*m, K_LOAD, -1, [m, segs](cudaStream_t q) {
                    for (auto& g : *segs)
                        if (g.fresh)
                            m->reset(g.sq->slot, q);
                });

                edge(pre[k], r);
                pre[k] = r;
            }
        }

        // the embedding (CPU), up to stage 0
        Model* m0 = stages[0];
        const int nr = (T + qfn::Model::ER - 1) / qfn::Model::ER;
        Job* emb = add_job(s, m0->cpu, K_EMBED, -1);
        emb->items = nr;
        emb->cpu = [m0, tok, img, T](Job&, int i) {
            m0->embed(tok->data(), img->data(), i * qfn::Model::ER, std::min(T, (i + 1) * qfn::Model::ER));
        };

        Job* prev = copy(*m0, C_EMBED, -1, 1, m0->X, m0->hX, (size_t)T * D * 4);
        edge(emb, prev);

        size_t k = 0;
        for (int l = 0; l < NL; l++) {
            Model* m = &at(l);

            // stage boundary: the residual through this stage's pinned staging; bf16 is packed into the sending stage's
            // H scratch and unpacked from the receiving stage's
            if (l == m->l0 && l > 0) {
                Model& src = at(l - 1);
                const int rf = residual;
                const size_t rb = (size_t)T * D * (rf ? 2 : 4);
                if (rf) {
                    Model* sp = &src;
                    Job* pack = gpu(src, K_COPY, l,
                                    [sp, T](cudaStream_t q) { op_to_half(sp->X, (uint16_t*)sp->H, (size_t)T * D, true, q); });
                    pack->what = C_RESIDUAL;
                    edge(prev, pack);
                    prev = pack;
                }

                Job* down = copy(src, C_RESIDUAL, l, 2, m->hX, rf ? (const void*)src.H : src.X, rb);
                edge(prev, down);

                Job* up = copy(*m, C_RESIDUAL, l, 1, rf ? (void*)m->H : m->X, m->hX, rb);
                edge(down, up);
                prev = up;
                if (rf) {
                    Job* unpack = gpu(*m, K_COPY, l,
                                      [m, T](cudaStream_t q) { op_from_half((const uint16_t*)m->H, m->X, (size_t)T * D, true, q); });
                    unpack->what = C_RESIDUAL;
                    edge(up, unpack);
                    prev = unpack;
                }
                if (src.l0 == 0) {   // the step has left stage 0: tell the conductor
                    Job* p0 = add_job(s, m0->cpu, K_PLAN, l);
                    p0->cpu = [s](Job&, int) {
                        s->past0 = true;
                        g_inbox.wake();
                    };

                    edge(down, p0);
                }
            }

            Job* lj = gpu(*m, attn(l) ? K_QSA : K_GDN, l,
                          [m, l, T](cudaStream_t q) { m->run(l, T, q, [=](cudaStream_t sq) { m->layer(l, T, sq); }); });
            k = std::find(stages.begin(), stages.end(), m) - stages.begin();
            if (pre[k]) {
                edge(pre[k], lj);
                pre[k] = nullptr;
            }

            edge(prev, lj);
            prev = lj;
        }

        // the head and its logits to the CPU
        Model* h = &last();
        if (nlog) {
            Job* hd = gpu(*h, K_HEAD, -1, [h, nlog](cudaStream_t q) { h->run(NL, nlog, q, [=](cudaStream_t sq) { h->head(nlog, sq); }); });
            edge(prev, hd);
            Job* logits_d2h = copy(*h, C_LOGITS, -1, 2, h->hlogits, h->logits, (size_t)nlog * NV * 4);
            edge(hd, logits_d2h);
            if (!nsample)
                return s;

            prev = logits_d2h;
        }

        // sampling: one work item per sampled segment
        auto idx = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size(); i++)
            if (sg[i].sample)
                idx->push_back(i);
        Job* smp = add_job(s, stages[0]->cpu, K_HEAD, -1);
        smp->items = nsample;
        smp->cpu = [h, segs, idx](Job&, int i) {
            Seg& g = (*segs)[(*idx)[i]];
            thread_local vector<float> row(NV);
            auto at = [&](int k) { return h->hlogits + (size_t)(g.lrow0 + k) * NV; };   // logits row lrow0 + k
            auto ban = [&](const float* lo, int k) {
                return g.sq->adjust(lo, row, g.tok, g.draft >= 0 ? k + 1 : (int)g.tok.size(), k, g.out);
            };

            if (g.draft >= 0) {   // speculative: sampling each row as usual and keeping its draft only if it comes out is exact
                g.out = qfn::Model::sample(ban(at(0), 0), g.sq->smp, g.sq->rng);
                g.outs.assign(1, g.out);
                for (int k = 1; k < (int)g.tok.size() && g.outs[k - 1] == g.tok[k]; k++)
                    g.outs.push_back(qfn::Model::sample(ban(at(k), k), g.sq->smp, g.sq->rng));
                g.acc = (int)g.outs.size();
                if (g.acc >= 2)
                    g.out2 = g.outs[1];
            } else {
                g.out = qfn::Model::sample(ban(at(g.nlog - 1), 0), g.sq->smp, g.sq->rng);
            }
        };

        edge(prev, smp);
        if (!h->has_mtp || !fmtp)
            return s;

        // the MTP pass, as qfn::Pipe::plan's: every row whose next token is known now, a draft per sampled segment;
        // with depth > 1 the chain's levels, a row per draft row each, one position further on
        const int Tm0 = T;
        Job* mtp_in = add_job(s, stages[0]->cpu, K_MTP, -1);
        mtp_in->cpu = [h, segs](Job&, int) {
            const fbr::Tensor& te = h->tc.model.get("token_embd.weight");
            Meta& Mm = *h->hmm;
            meta_init(Mm);
            for (int lv = 1; lv < h->depth; lv++)
                meta_init(h->hmc[lv - 1]);
            const int ctx = h->attn_context();
            int n = 0, nf = 0, r = 0, i = 0;   // rows, draft rows, the segment's first row of the step, the segment
            auto row = [&](const Seg& g, int k, int next) {
                h->hmrow[n] = r + k;
                Mm.pos[n] = g.p0 + k;
                Mm.slot[n] = g.sq->slot;
                Mm.tseg[n] = i;
                g.sq->rope(g.p0 + k, Mm.rp[n]);
                qfn::deq(te.type, te.row(next), D, h->hme + (size_t)n * D);
                n++;
            };

            for (Seg& g : *segs) {
                const int len = (int)g.tok.size();
                Mm.s0[i] = n;
                Mm.poff[i] = Mm.npages;
                std::copy(g.sq->pages.begin(), g.sq->pages.end(), Mm.page + Mm.npages);
                Mm.npages += (int)g.sq->pages.size();
                if (g.draft >= 0) {
                    for (int k = 0; k < g.acc; k++)
                        row(g, k, g.outs[k]);
                } else {
                    for (int k = 0; k < len; k++) {
                        const int next = k + 1 < len ? g.tok[k + 1] : g.sample ? g.out : g.follow;
                        if (next >= 0)
                            row(g, k, next);
                    }
                }

                if (g.sample) {
                    // the chain (when it may be verified): level lv at position p + lv when the sequence's pages and the
                    // step's attention reach it, else at position 0 of the trash page (its draft unused)
                    const int p = Mm.pos[n - 1], room = (int)g.sq->pages.size() * KP;
                    g.mchain = 0;
                    for (int lv = 1; lv < h->depth; lv++) {
                        Meta& C = h->hmc[lv - 1];
                        const bool ok = g.chain_ok && p + lv < room && p + lv < ctx && g.mchain == lv - 1;
                        g.mchain += ok;
                        C.pos[nf] = ok ? p + lv : 0;
                        C.slot[nf] = C.sslot[nf] = g.sq->slot;
                        C.tseg[nf] = C.s0[nf] = C.lrow[nf] = nf;
                        C.sn[nf] = 1;
                        g.sq->rope(C.pos[nf], C.rp[nf]);
                        C.poff[nf] = C.npages;
                        if (ok) {
                            std::copy(g.sq->pages.begin(), g.sq->pages.end(), C.page + C.npages);
                            C.npages += (int)g.sq->pages.size();
                        } else {
                            C.page[C.npages++] = h->trash;
                        }
                        C.maxpos = std::max(C.maxpos, C.pos[nf] + 1);
                    }

                    g.mfull = nf;
                    Mm.lrow[nf++] = n - 1;
                }

                Mm.sn[i] = n - Mm.s0[i];
                r += len;
                i++;
            }

            Mm.T = n;
            Mm.nlog = nf;
            Mm.nseg = i;
            Mm.n2 = Mm.nc = 0;
            h->mtp_levels = std::any_of(segs->begin(), segs->end(), [](const Seg& g) { return g.sample && g.chain_ok; }) ? h->depth : 1;
            for (int lv = 1; lv < h->depth; lv++) {
                Meta& C = h->hmc[lv - 1];
                C.T = C.nlog = C.nseg = nf;
                C.n2 = C.nc = 0;
            }

            h->mtp_rows = n;
            h->mtp_drafts = nf;
        };

        edge(smp, mtp_in);
        Job* mtp_up = add_job(s, h->g, K_COPY, -1, 1);   // meta, rows and embeddings (sizes bound by the step's rows)
        mtp_up->what = C_MTP;
        mtp_up->gpu = [h, Tm0](Job&, void* q) {
            CK(cudaMemcpyAsync(h->mm, h->hmm, meta_bytes(*h->hmm), cudaMemcpyHostToDevice, (cudaStream_t)q));
            CK(cudaMemcpyAsync(h->mrow, h->hmrow, (size_t)Tm0 * 4, cudaMemcpyHostToDevice, (cudaStream_t)q));
            CK(cudaMemcpyAsync(h->me, h->hme, (size_t)Tm0 * D * 4, cudaMemcpyHostToDevice, (cudaStream_t)q));
            for (int lv = 1; lv < h->depth; lv++)
                CK(cudaMemcpyAsync(h->mc + lv - 1, h->hmc + lv - 1, meta_bytes(h->hmc[lv - 1]), cudaMemcpyHostToDevice, (cudaStream_t)q));
        };

        mtp_up->aux = (uint32_t)(meta_bytes(M) + (size_t)Tm0 * (D + 1) * 4);
        edge(mtp_in, mtp_up);
        Job* mtp_run = gpu(*h, K_MTP, -1, [h](cudaStream_t q) {
            if (h->mtp_rows)
                h->run(h->mtp_key(), h->mtp_rows, q, [h](cudaStream_t st) { h->mtp_layer(st); });
        });

        edge(mtp_up, mtp_run);
        Job* drafts = add_job(s, h->g, K_COPY, -1, 2);
        drafts->what = C_DRAFTS;
        drafts->gpu = [h](Job&, void* q) {
            if (!h->mtp_drafts)
                return;
            const size_t n = h->depth > 1 ? (size_t)LMAX * (h->depth - 1) + h->mtp_drafts : h->mtp_drafts;   // every level's
            CK(cudaMemcpyAsync(h->hdids, h->dids, n * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
            if (h->depth > 1)
                CK(cudaMemcpyAsync(h->hdprob, h->dprob, n * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
        };

        edge(mtp_run, drafts);
        Job* to_segs = add_job(s, stages[0]->cpu, K_MTP, -1);   // the drafts to their segments
        to_segs->cpu = [h, segs](Job&, int) {
            for (Seg& g : *segs) {
                if (g.mfull < 0)
                    continue;
                g.mdraft = h->hdids[g.mfull];
                g.mmore.clear();   // the chain's drafts while the draft head is sure enough of each
                for (int lv = 1; lv <= g.mchain && h->hdprob[lv * LMAX + g.mfull] >= qfn::mtp_min_p; lv++)
                    g.mmore.push_back(h->hdids[lv * LMAX + g.mfull]);
            }
        };

        edge(drafts, to_segs);
        return s;
    }
};

// the shape of a registered dense model (model/models.h)
inline void shape(const Shape& s) {
    D = s.width;
    FF = s.ffn;
    NL = s.layers;
    NATT = NL / 4;
    NGDN = NL - NATT;
    GV = s.gdn_v_heads;
    QKV = 2 * GK * GD + GV * GD;
    AH = s.attn_heads;
    AKV = s.attn_kv_heads;
    NV = s.vocab;

    Model::NLAY = NL;
    Model::SW = GV * GD * GD;
    Model::CW = 3 * QKV;
    Model::KVW = AKV * AD;
}

}   // namespace dn
