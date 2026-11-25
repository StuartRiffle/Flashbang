#pragma once
// Inkling 2 Mini (INK, llama.cpp's inkling2_loop) on the runtime, with QFN's machinery (rt/qfn.h): pipeline stages by
// layer range, one step per wave of segments. Its experts must all be resident (the GPUs hold the whole model). The
// forward pass (RUNTIME.md 2.4; tool/ink_ref.py is a numpy reference):
//   x = RMSNorm(E[tok]); 48 visits of the 24 layers (0 - 5, then 6 - 17 three times, then 18 - 23), each with its own
//   KV and convolution state. A layer's attention and FFN read a softmax mix over the depth (the residual stream and the
//   block inputs: every 6th layer's input starts a block and restarts the stream); passes 2 and 3 of the loop gate a
//   message from the previous pass (its last block input and output) into the attention's and the FFN's inputs.
//   attention: 24 heads over 8 KV heads of 128, no RoPE: a relative-position bias from a 16-wide query per head over
//   1024 distances, an input-dependent sink, a window of 1024 (every 6th layer: global, its q and bias scaled by log
//   position), clipped q and k, normed v, causal short convolutions on k, v and the output, a sigmoid output gate
//   MoE: 8 of 128 experts by sigmoid scores with a bias, SiTU (softcapped SwiGLU), NVFP4 experts' per-expert scales
//   logits = 30 tanh(W_out RMSNorm(mix(blocks, x)) / 30)
// The state of a slot: each window visit's K and V ring and each visit's convolution ring (positional, as DSF's
// windows: a rejected token's rows are overwritten when it runs again). A KV page holds the global visits' K and V rows
// of its 128 positions.
#include "qfn.h"
#include "ink_ops.h"
#include "ink_vision.h"
#include "../model/inkling-2-mini.h"

namespace ink {
using fbr::Tensor;
using qfn::Chain;
using qfn::deq;
using qfn::Sampling;
using qfn::Seg;
using qfn::Seq;
using qfn::Wt;

using XCache = ExpertCacheT<NL, NE, FF, D>;

constexpr int TMAX = MT, LMAX = MS;   // tokens, logit rows a step
constexpr int NBLK = NL / BLK;        // block inputs at most (x0, x6, x12, x18)
constexpr int NVB = 2 * KP * KVD;     // a page's K and V elements of one global visit
constexpr int NWB = INK_RING * 2 * KVD;   // a slot's ring elements of one window visit
constexpr int NRB = INK_NCR * NCH;    // a slot's convolution ring floats of one visit
constexpr int CK_ = 0, CV_ = KVD, CO_ = 2 * KVD, CF_ = 2 * KVD + D;   // the ring's channel offsets: k, v, attention, FFN

// the block inputs a visit's attention mixes (before its own, if it starts one): every BLK-th layer's input, the
// loop's passes each with their own
constexpr int starts(int a, int b) { return b > a ? (b - a + BLK - 1) / BLK : 0; }
constexpr int blocks_at(int v) {
    const int l = layer_of(v);
    return l < CS ? starts(0, l) : l < CE ? starts(0, CS) + starts(CS, l) : starts(0, CE) + starts(CE, l);
}
constexpr int DONE = NVIS + 1;   // a step's chain index once it is done (qfn::Chain: the visits before it)

// One wave's view of one pipeline stage: layers l0 .. l1 - 1 on one GPU (their visits v0 .. v1 - 1; a stage boundary
// never falls inside the loop)
struct Model {
    struct Layer {
        Wt attn_norm, q_norm, k_norm, v_norm;   // window layers: attn_norm; global ones: the three inputs' norms
        Wt wq, wk, wv, wo, wgate, wrel, wsink, kproj, vproj;
        Wt qclip, relclip, relb, kconv, vconv, oconv, fconv;
        Wt res_q, ffn_res_q, ffn_norm, router, bias;
        Wt msg_q, down[4], gain[4], forget[4];   // loop layers: the message queries, the q, k, v and FFN gates
        Wt gf[4];                                // a gate's gain and forget rows together (gfw)
    };

    TensorCache& tc;
    GpuLane* g;
    CpuLane* cpu;
    XCache* xc;
    int l0 = 0, l1 = NL;
    int v0 = 0, v1 = NVIS;   // visits
    int nslot = 1;
    int npage = 32;

    float eps = 1e-6f, thr = 22.6274f, rthr = 8.f, lalpha = 0.1f, lfloor = 8192.f;
    float beta = 4.f, lbeta = 25.f, rscale = 8.f, cap = 30.f;

    Layer L[NL];
    Wt out_norm, out, out_res_q;
    float* xs = nullptr;   // per layer: the experts' gate/up and down scales, [NL][2][NE] (1 without)
    float* gfw = nullptr;  // the loop gates' gain and forget rows, [layer][gate][2 D][RANK]: one GEMV
    vector<float> enorm;   // the embedding's norm (host: the CPU embeds)

    // ---- device workspace (this wave's), rows of up to TMAX + 2 tokens
    float* cur;                  // the residual stream
    float* blk;                  // the block inputs [NBLK][T2][D]
    float* pre;                  // the loop's input (the prelude's output)
    float* bank;                 // the previous pass's last block input and output [2][T2][D]
    float* msg;                  // the messages [4][T2][D]
    float* xin;                  // the attention's q, k, v inputs [3][T2][D]
    float *cat, *gd, *gg;        // a loop gate's input, its rank-64 rows, its gain and forget rows
    float *q, *kr, *vr, *r, *gate, *sink, *kt, *vt, *o, *ao;
    float *xf, *lg, *wts, *gu, *hh, *yd, *yg;
    int *ids, *pos, *rows, *ng, *gslot, *goff, *nmiss;
    float *hb, *mh;   // the head's rows: the logit rows' blocks and stream, their mix
    float* logits = nullptr;
    Meta* md;
    CuAct act{};

    // sampling candidates (last stage), as QFN's
    static constexpr int CAND_K = 256, CCAP = 2048;
    uint32_t *chist = nullptr, *csel = nullptr;
    float *cval = nullptr, *hcval = nullptr;
    int *cidx = nullptr, *ccnt = nullptr, *hcidx = nullptr, *hccnt = nullptr;

    // ---- the sequence state of nslot slots (wave 0's; strides in elements)
    float* ring = nullptr;   // the convolution rings [slot][visit][INK_NCR][NCH]
    void* wkv = nullptr;     // the window visits' K and V rings [slot][window visit][INK_RING][K, V][KVD], format kvt
    void* kvp = nullptr;     // [page][global visit][K, V][KP][KVD], format kvt
    int kvt = KV_F16;
    int sfmt = 2, n2 = 0, nbuf = 2;   // (no recurrent state buffers: the rings are positional)
    size_t sR = 0, sW = 0;            // per slot: convolution ring floats, K / V ring elements
    int vidx[NVIS] = {};              // a visit's index among the stage's window visits, or its global ones
    int nwin = 0, nglob = 0;
    bool has_mtp = false;
    vector<int> dvoc;

    // ---- pinned host staging
    float* hX;   // the embedding rows, or the previous stage's carry
    float* hlogits = nullptr;
    Meta* hm;

    int graph_max = 16;
    GraphCache graphs;

    static constexpr int ER = 16;                     // embedding rows per work item
    static constexpr int MMA_T = 64;                  // tokens a step from which the experts run on the tensor cores
    static constexpr size_t A2 = (TMAX + 2) * TOPK;   // routing entries
    static constexpr size_t CARRY = 1 + NBLK;         // rows a token carries over a stage boundary: cur, the blocks

    Model(TensorCache& t, GpuLane* gl, CpuLane* c, XCache* x_, int a_, int b_, int ns) : tc(t), g(gl), cpu(c), xc(x_), l0(a_), l1(b_), nslot(ns) {
        v0 = visit_of(l0, 0);
        v1 = l1 >= NL ? NVIS : visit_of(l1, 0);
        for (int vv = v0; vv < v1; vv++)
            vidx[vv] = global_layer(layer_of(vv)) ? nglob++ : nwin++;
    }

    // the first visit of layer l in pass p
    static int visit_of(int l, int p) { return l < CS ? l : l < CE ? CS + p * (CE - CS) + l - CS : l + (NP - 1) * (CE - CS); }
    int nvis() const { return v1 - v0; }

    // ---- setup

    Wt w(const string& name) {
        const Tensor& t = tc.model.get(name);
        const TEntry* e = tc.find(name);
        return { e ? e->ptr : t.data, t.type, t.nb1(), (int)t.ne[0], (int)t.ne[1] };
    }

    static auto space_dv(Space* sp) { return qfn::Model::space_dv(sp); }

    void sizes() {
        sR = (size_t)nvis() * NRB;
        sW = (size_t)nwin * NWB;
    }

    size_t page_elems() const { return (size_t)nglob * NVB; }

    template <class F> void state_buffers(F dv) {
        sizes();
        const size_t kb = kv_bytes(kvt);
        ring = dv(nslot * sR + 1, "Convolution rings");
        wkv = dv((nslot * sW * kb + 3) / 4 + 1, "KV cache: window rings");
        kvp = dv(((size_t)npage * page_elems() * kb + 3) / 4 + 1, "KV cache");
    }

    void share_state(const Model& w0) {
        nslot = w0.nslot;
        npage = w0.npage;
        kvt = w0.kvt;
        sizes();
        ring = w0.ring;
        wkv = w0.wkv;
        kvp = w0.kvp;
    }

    size_t state_bytes() {
        size_t n = 0;
        state_buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (1u << 20);
    }

    template <class F> void buffers(F dv) {
        const size_t T2 = TMAX + 2;
        cur = dv(T2 * D, "workspace: cur");
        blk = dv(NBLK * T2 * D, "workspace: blocks");
        pre = dv(T2 * D, "workspace: pre");
        bank = dv(2 * T2 * D, "workspace: bank");
        msg = dv(4 * T2 * D, "workspace: messages");
        xin = dv(3 * T2 * D, "workspace: attention inputs");
        cat = dv(T2 * 2 * D, "workspace: gate input");
        gd = dv(T2 * RANK, "workspace: gate rank");
        gg = dv(T2 * 2 * D, "workspace: gain and forget");
        q = dv(T2 * AH * HD, "workspace: q");
        kr = dv(T2 * KVD, "workspace: k raw");
        vr = dv(T2 * KVD, "workspace: v raw");
        r = dv(T2 * AH * NREL, "workspace: r");
        gate = dv(T2 * AH * HD, "workspace: gate");
        sink = dv(T2 * AH, "workspace: sink");
        kt = dv(T2 * AKV * NC, "workspace: k taps");
        vt = dv(T2 * AKV * NC, "workspace: v taps");
        o = dv(T2 * AH * HD, "workspace: o");
        ao = dv(T2 * D, "workspace: ao");
        xf = dv(T2 * D, "workspace: xf");
        lg = dv(T2 * NE, "workspace: lg");
        yg = dv(T2 * D, "workspace: yg");
        if (l0 < CE && l1 > CS)
            gfw = dv((size_t)(CE - CS) * 4 * 2 * D * RANK, "Loop gates");
        if (l1 == NL) {
            logits = dv((LMAX + 2) * (size_t)NV, "Logits");
            hb = dv((NBLK + 1) * LMAX * (size_t)D, "workspace: hb");
            mh = dv(LMAX * (size_t)D, "workspace: mh");
            chist = (uint32_t*)dv(LMAX * CAND_BINS, "Sampling candidates");
            csel = (uint32_t*)dv(LMAX * 3, "Sampling candidates");
            cval = dv(LMAX * CCAP, "Sampling candidates");
            cidx = (int*)dv(LMAX * CCAP, "Sampling candidates");
            ccnt = (int*)dv(LMAX, "Sampling candidates");
            if (chist) {
                int d0 = 0;
                CK(cudaGetDevice(&d0));
                CK(cudaSetDevice(g->device));
                CK(cudaMemset(chist, 0, (size_t)LMAX * CAND_BINS * 4));
                CK(cudaSetDevice(d0));
            }
        }

        xs = dv((size_t)NL * 2 * NE, "Expert scales");
        act.q = (int8_t*)dv(A2 * FF / 4 + T2 * AH * HD / 4, "workspace: act.q");
        act.s = dv(A2 * FF / 16 + T2 * AH * HD / 16, "workspace: act.s");
        act.m = dv(A2 * FF / 16 + T2 * AH * HD / 16, "workspace: act.m");
        wts = dv(A2, "workspace: wts");
        gu = dv(A2 * 2 * FF, "Expert gate/up rows");
        hh = dv(A2 * FF, "Expert hidden rows");
        yd = dv(A2 * D, "Expert output rows");
        ids = (int*)dv(A2, "workspace: ids");
        pos = (int*)dv(A2, "workspace: pos");
        rows = (int*)dv(A2, "workspace: rows");
        ng = (int*)dv(1, "workspace: ng");
        gslot = (int*)dv(NE, "workspace: gslot");
        goff = (int*)dv(NE + 1, "workspace: goff");
        nmiss = (int*)dv(1, "workspace: nmiss");
        md = (Meta*)dv(sizeof(Meta) / 4, "workspace: md");
    }

    size_t vram_bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c * 4 + 255) / 256 * 256;
            return (float*)nullptr;
        });

        return n + (16u << 20);
    }

    static size_t pinned_bytes(bool last) {
        const size_t T2 = TMAX + 2;
        const size_t head = last ? (LMAX + 2) * (size_t)NV + LMAX * (2 * CCAP + 1) : 0;
        return (T2 * CARRY * D + head) * 4 + sizeof(Meta) + (4u << 20);
    }

    void init(Space* vram, Space* sspace, Space* pinned, const Model* share) {
        auto& m = tc.model;
        const string a = "inkling2_loop.";
        eps = (float)m.hpf(a + "attention.layer_norm_rms_epsilon");
        thr = (float)m.hpf(a + "attention.qk_clip");
        rthr = (float)m.hpf(a + "attention.relative_clip");
        lalpha = (float)m.hpf(a + "attention.log_scale_alpha");
        lfloor = (float)m.hpf(a + "attention.log_scale_floor");
        beta = (float)m.hpf(a + "activation.situ_beta");
        lbeta = (float)m.hpf(a + "activation.situ_linear_beta");
        rscale = (float)m.hpf(a + "expert_weights_scale");
        cap = (float)m.hpf(a + "final_logit_softcapping");

        for (int l = l0; l < l1; l++) {
            const string b = "blk." + to_string(l) + ".";
            Layer& lw = L[l];
            if (global_layer(l)) {
                lw.q_norm = w(b + "attn_q_inp_norm.weight");
                lw.k_norm = w(b + "attn_k_inp_norm.weight");
                lw.v_norm = w(b + "attn_v_inp_norm.weight");
                lw.kproj = w(b + "attn_k_conv_proj.weight");
                lw.vproj = w(b + "attn_v_conv_proj.weight");
            } else {
                lw.attn_norm = w(b + "attn_norm.weight");
            }
            lw.wq = w(b + "attn_q.weight");
            lw.wk = w(b + "attn_k.weight");
            lw.wv = w(b + "attn_v.weight");
            lw.wo = w(b + "attn_output.weight");
            lw.wgate = w(b + "attn_gate.weight");
            lw.wrel = w(b + "attn_rel.weight");
            lw.wsink = w(b + "attn_sink_proj.weight");
            lw.qclip = w(b + "attn_q_clip.weight");
            lw.relclip = w(b + "attn_rel_clip.weight");
            lw.relb = w(b + "attn_rel_bias.weight");
            lw.kconv = w(b + "attn_k_conv.weight");
            lw.vconv = w(b + "attn_v_conv.weight");
            lw.oconv = w(b + "attn_post_conv.weight");
            lw.fconv = w(b + "ffn_post_conv.weight");
            if (l > 0)
                lw.res_q = w(b + "attn_res_query.weight");
            lw.ffn_res_q = w(b + "ffn_res_query.weight");
            lw.ffn_norm = w(b + "ffn_norm.weight");
            lw.router = w(b + "ffn_gate_inp.weight");
            lw.bias = w(b + "exp_probs_b.bias");
            if (l >= CS && l < CE) {
                static const char* c[4] = { "q", "k", "v", "ffn" };
                lw.msg_q = w(b + "loop_msg_query.weight");
                for (int i = 0; i < 4; i++) {
                    lw.down[i] = w(b + "loop_" + c[i] + "_ctrl_down.weight");
                    lw.gain[i] = w(b + "loop_" + c[i] + "_ctrl_gain.weight");
                    lw.forget[i] = w(b + "loop_" + c[i] + "_ctrl_forget.weight");
                }
            }
        }

        if (l1 == NL) {
            out_norm = w("output_norm.weight");
            out = w("output.weight");
            out_res_q = w("output_res_query.weight");
        }

        buffers(space_dv(vram));
        if (share)
            share_state(*share);
        else
            state_buffers(space_dv(sspace));

        // the experts' scales (NVFP4's per-expert second scale; 1 for the other formats) to the GPU
        vector<float> sc((size_t)NL * 2 * NE, 1.f);
        for (int l = 0; l < NL; l++)
            for (int k = 0; k < 2; k++) {
                const string n = "blk." + to_string(l) + (k ? ".ffn_down_exps.scale" : ".ffn_gate_up_exps.scale");
                if (const Tensor* t = m.find(n))
                    t->read(0, NE * 4, &sc[((size_t)l * 2 + k) * NE]);
            }
        int d0 = 0;
        CK(cudaGetDevice(&d0));
        CK(cudaSetDevice(g->device));
        CK(cudaMemcpy(xs, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
        for (int l = std::max(l0, CS); l < std::min(l1, CE); l++)   // each gate's gain rows, then its forget rows (f32 or bf16)
            for (int c = 0; c < 4; c++) {
                const Wt& gn = L[l].gain[c];
                const size_t n = (size_t)D * gn.ld;
                uint8_t* dst = (uint8_t*)gfw + ((size_t)(l - CS) * 4 + c) * 2 * D * RANK * 4;
                CK(cudaMemcpy(dst, gn.p, n, cudaMemcpyDeviceToDevice));
                CK(cudaMemcpy(dst + n, L[l].forget[c].p, n, cudaMemcpyDeviceToDevice));
                L[l].gf[c] = { dst, gn.type, gn.ld, RANK, 2 * D };
            }
        CK(cudaSetDevice(d0));
        enorm.resize(D);
        m.get("token_embd_norm.weight").read(0, D * 4, enorm.data());

        const size_t T2 = TMAX + 2;
        auto hp = [&](size_t n, const char* label) {
            float* p = (float*)pinned->alloc(n * 4, label);
            if (!p) {
                fprintf(stderr, "pinned space full\n");
                exit(1);
            }

            return p;
        };

        hX = hp(T2 * CARRY * D, "staging: hX");
        if (l1 == NL) {
            hlogits = hp((LMAX + 2) * (size_t)NV, "staging: hlogits");
            hcval = hp(LMAX * CCAP, "staging: sampling candidates");
            hcidx = (int*)hp(LMAX * CCAP, "staging: sampling candidates");
            hccnt = (int*)hp(LMAX, "staging: sampling candidates");
        }
        hm = (Meta*)hp(sizeof(Meta) / 4, "staging: hm");
    }

    // nothing to clear: every state row is written before it is read
    void reset(int, cudaStream_t) {}

    // ---- CUDA graphs: the stage's visits STAGE (each visit vv * 8 when a prompt chunk chains them), the head NVIS * 8

    void clear_graphs() { graphs.clear(); }

    void run(int key, int T, cudaStream_t st, const function<void(cudaStream_t)>& f) {
        if (T > graph_max) {
            f(st);
            return;
        }

        graphs.run((uint64_t)key << 16 | T, st, f, key % 1024);
    }

    static constexpr int STAGE = NVIS * 8 + 1;

    void visits(int T, cudaStream_t st) {
        for (int vv = v0; vv < v1; vv++)
            visit(vv, T, st);
    }

    void prepare_graphs(int T, cudaStream_t st) {
        graphs.preparing = true;
        run(STAGE, T, st, [&](cudaStream_t sq) { visits(T, sq); });
        if (l1 == NL && T <= LMAX) {
            run(NVIS * 8, T, st, [&](cudaStream_t sq) { head(T, sq); });
            run(NVIS * 8 + 6, T, st, [&](cudaStream_t sq) { head_cand(T, sq); });
        }

        graphs.preparing = false;
    }

    // ---- GPU pieces

    // Y[M][N] = X[M][K] W^T: float weights by op_gemvf (bf16 decode sizes op_gemvb), quantized ones by fbcu
    void gemm(const Wt& wt, const float* X, float* Y, int M, cudaStream_t st, const Wt* prev = nullptr) {
        if (wt.type == fb::T_BF16 && op_gemvb(wt.p, wt.N, Y, nullptr, 0, nullptr, X, M, wt.K, st))
            return;
        if (wt.type == fb::T_F32 && M > 8 && wt.N >= 1024 && wt.K % 16 == 0) {   // the loop gates' gain and forget at many rows
            ink_sgemm((const float*)wt.p, X, Y, M, wt.N, wt.K, st);
            return;
        }
        if (wt.type == fb::T_F32 || wt.type == fb::T_F16 || wt.type == fb::T_BF16) {
            op_gemvf(wt.p, wt.type == fb::T_F32 ? 0 : wt.type == fb::T_F16 ? 1 : 2, X, Y, M, wt.N, wt.K, st);
            return;
        }

        const auto fl = [](int t) { return t == fb::T_F32 || t == fb::T_F16 || t == fb::T_BF16; };
        if (!prev || fl(prev->type) || prev->K != wt.K || cu_act(prev->type) != cu_act(wt.type))
            cu_quant(wt.type, X, M, wt.K, act);
        const bool gemv = M <= 8 || (M <= 16 && wt.N <= 16384) || (M <= 32 && wt.N <= 4096);
        cu_gemm(wt.type, wt.p, wt.ld, act, Y, M, wt.N, wt.K, gemv ? CU_GEMV : CU_MMA);
    }

    float* ring_at(int vv, int ch) const { return ring + (size_t)(vv - v0) * NRB + ch; }
    InkKV kv_of(int vv) const {
        if (global_layer(layer_of(vv)))
            return { kvp, 0, nglob, vidx[vv], kvt };
        return { (uint8_t*)wkv + (size_t)vidx[vv] * NWB * kv_bytes(kvt), sW, 0, 0, kvt };
    }
    static const float* fp(const Wt& t) { return (const float*)t.p; }

    // x = x - tanh(forget) x + tanh(gain) msg with layer l's gate c, then RMS-normed with nw (if given)
    void control(int l, int c, float* x, const float* m, const float* nw, int T, cudaStream_t st) {
        Layer& lw = L[l];
        ink_gate_in(x, m, cat, T, st);
        gemm(lw.down[c], cat, gd, T, st);
        gemm(lw.gf[c], gd, gg, T, st);
        ink_gate_out(x, m, gg, nw, eps, T, st);
    }

    // one visit: attention, then the FFN
    void visit(int vv, int T, cudaStream_t st) {
        const int l = layer_of(vv), p = pass_of(vv), nb = blocks_at(vv);
        const bool glob = global_layer(l), loop = l >= CS && l < CE, msgs = p > 0;
        Layer& lw = L[l];
        const size_t T2 = TMAX + 2, S = T2 * D;

        // the loop's boundaries: its input, and each later pass's message bank and fresh start
        if (loop && l == CS) {
            if (!p) {
                op_copy(pre, cur, (size_t)T * D, st);
            } else {
                op_copy(bank, blk + 2 * S, (size_t)T * D, st);
                op_copy(bank + S, cur, (size_t)T * D, st);
                op_copy(cur, pre, (size_t)T * D, st);
            }
        }
        if (msgs)   // the q, k, v and FFN messages: a mix of the bank
            ink_mix(bank, 1, S, bank + S, fp(lw.msg_q), 4, msg, S, InkNorm{}, T, st);

        // the attention's inputs: the depth mix (one for a window layer, q / k / v for a global one) and its norms; with
        // messages the norms follow the gates
        float* xq = xin;
        float *xk = xin + S, *xv = xin + 2 * S;
        const float* an[3] = { glob ? fp(lw.q_norm) : fp(lw.attn_norm), glob ? fp(lw.k_norm) : fp(lw.attn_norm),
                               glob ? fp(lw.v_norm) : fp(lw.attn_norm) };
        const InkNorm mn = msgs ? InkNorm{} : InkNorm{ { an[0], an[1], an[2] }, eps };
        if (l > 0)
            ink_mix(blk, nb, S, cur, fp(lw.res_q), glob ? 3 : 1, xin, S, mn, T, st);
        else   // layer 0: its input as it is (a window layer outside the loop)
            op_rms(cur, D, xin, D, an[0], 1, T, D, eps, st);
        if (msgs) {
            if (!glob) {
                op_copy(xk, xq, (size_t)T * D, st);
                op_copy(xv, xq, (size_t)T * D, st);
            }
            for (int c = 0; c < 3; c++)
                control(l, c, xin + c * S, msg + c * S, an[c], T, st);
        }
        if (!glob && !msgs)
            xk = xv = xq;

        // q, k, v, r, the gate and the sinks; k and v through their convolutions (global layers: with input taps) into
        // the KV; the attention; its output through its convolution into the stream
        gemm(lw.wq, xq, q, T, st);
        gemm(lw.wgate, xq, gate, T, st, &lw.wq);
        gemm(lw.wrel, xq, r, T, st, &lw.wgate);
        gemm(lw.wsink, xq, sink, T, st, &lw.wrel);
        gemm(lw.wk, xk, kr, T, st, xk == xq ? &lw.wrel : nullptr);
        gemm(lw.wv, xv, vr, T, st, xv == xk ? &lw.wk : nullptr);
        if (glob) {
            gemm(lw.kproj, xk, kt, T, st);
            gemm(lw.vproj, xv, vt, T, st);
        }
        const float s1 = 1.f / sqrtf((float)NC + 1), s2 = 1.f / sqrtf(2.f * NC + 1);
        ink_kvq(kr, vr, ring_at(vv, CK_), sR, fp(lw.kconv), fp(lw.vconv), glob ? kt : nullptr, glob ? vt : nullptr, glob ? s2 : s1, q, r,
                fp(lw.qclip), fp(lw.relclip), thr, rthr, eps, glob, lalpha, lfloor, kv_of(vv), T, md, st);
        ink_attn(q, r, sink, fp(lw.relb), kv_of(vv), glob, gate, o, T, md, st);
        gemm(lw.wo, o, ao, T, st);
        const bool push = l % BLK == 0;   // a block's first layer: its input joins the blocks, the stream restarts
        ink_ores(ao, ring_at(vv, CO_), sR, fp(lw.oconv), s1, cur, push ? blk + nb * S : nullptr, T, md, st);

        // the FFN: its depth mix and norm (or message and norm), routing, the experts, the convolution, the residual
        ink_mix(blk, nb + push, S, cur, fp(lw.ffn_res_q), 1, xf, S, msgs ? InkNorm{} : InkNorm{ { fp(lw.ffn_norm) }, eps }, T, st);
        if (msgs)
            control(l, 3, xf, msg + 3 * S, fp(lw.ffn_norm), T, st);
        gemm(lw.router, xf, lg, T, st);
        const XCache::Layer& xl = xc->L[l];
        const float* gs = xs + (size_t)l * 2 * NE;
        ink_route(lg, fp(lw.bias), rscale, gs + NE, T, ids, wts, xl.dslot, ng, gslot, goff, rows, pos, nmiss, st);
        const int A = T * TOPK, gmax = std::min({ A, (int)xl.ex.size(), NE });
        const bool mma = T >= MMA_T;   // many rows an expert: each expert's weights read once, on the tensor cores
        if (xl.tg == fb::T_BF16) {
            ink_gemv_bf16_grouped(xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, xf, gu, 2 * FF, D, st);
        } else {
            cu_quant(xl.tg, xf, T, D, act);
            if (mma)
                cu_mma_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, T, act, gu, 2 * FF, D);
            else
                cu_gemv_grouped(xl.tg, xl.slab, xl.ldg, xl.bytes, ng, gslot, goff, rows, gmax, act, gu, 2 * FF, D);
        }
        ink_situ(gu, hh, ids, pos, gs, beta, lbeta, T, st);
        const uint8_t* wd = xl.slab + 2 * FF * xl.ldg;
        if (xl.td == fb::T_BF16) {
            ink_gemv_bf16_grouped(wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, hh, yd, D, FF, st);
        } else {
            cu_quant(xl.td, hh, A, FF, act);
            if (mma)
                cu_mma_grouped(xl.td, wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, T, act, yd, D, FF);
            else
                cu_gemv_grouped(xl.td, wd, xl.ldd, xl.bytes, ng, gslot, goff, nullptr, gmax, act, yd, D, FF);
        }
        ink_fres(yd, pos, wts, yg, ring_at(vv, CF_), sR, fp(lw.fconv), s1, cur, T, md, st);
        ink_keep(kr, vr, ao, yg, ring_at(vv, 0), sR, T, md, st);

        // FB_INK_DUMP=<prefix> (with --graphs 0): each step's stream after visit vv into <prefix>.<T>.<vv>.f32, for
        // tool/ink_ref.py --dump
        static const char* dump = getenv("FB_INK_DUMP");
        if (dump && T > graph_max) {
            vector<float> h((size_t)T * D);
            CK(cudaStreamSynchronize(st));
            CK(cudaMemcpy(h.data(), cur, h.size() * 4, cudaMemcpyDeviceToHost));
            char path[512];
            snprintf(path, sizeof path, "%s.%d.%02d.f32", dump, T, vv);
            if (FILE* f = fopen(path, "wb")) {
                fwrite(h.data(), 4, h.size(), f);
                fclose(f);
            }
        }
    }

    void head(int nlog, cudaStream_t st) {
        const size_t S = (size_t)(TMAX + 2) * D, LS = (size_t)LMAX * D;
        for (int b = 0; b < NBLK; b++)
            op_gather_rows(blk + b * S, D, nlog, hb + b * LS, md, st);
        op_gather_rows(cur, D, nlog, hb + NBLK * LS, md, st);
        ink_mix(hb, NBLK, LS, hb + NBLK * LS, fp(out_res_q), 1, mh, LS, InkNorm{ { fp(out_norm) }, eps }, nlog, st);
        gemm(out, mh, logits, nlog, st);
        ink_softcap(logits, nlog, NV, NVU, cap, st);
    }

    void head_cand(int nlog, cudaStream_t st) {
        head(nlog, st);
        op_sample_cand(logits, nlog, NV, CAND_K, chist, csel, CCAP, cval, cidx, ccnt, st);
    }

    // as qfn::Model::sample_cand
    int sample_cand(int r, const Sampling& sp, std::mt19937& rng) {
        const int n = hccnt[r];
        if (n < 1 || n > CCAP) {
            thread_local vector<float> row(NV);
            int d0 = 0;
            CK(cudaGetDevice(&d0));
            CK(cudaSetDevice(g->device));
            CK(cudaMemcpy(row.data(), logits + (size_t)r * NV, (size_t)NV * 4, cudaMemcpyDeviceToHost));
            CK(cudaSetDevice(d0));
            return sample(row.data(), sp, rng);
        }

        const float* vl = hcval + (size_t)r * CCAP;
        const int* t = hcidx + (size_t)r * CCAP;
        thread_local vector<int> o_;
        o_.resize(n);
        for (int i = 0; i < n; i++)
            o_[i] = i;
        int k_ = sp.temp <= 0 ? 1 : std::min(sp.top_k, n);
        std::partial_sort(o_.begin(), o_.begin() + k_, o_.end(), [&](int a, int b) { return vl[a] > vl[b] || (vl[a] == vl[b] && t[a] < t[b]); });
        if (sp.temp <= 0)
            return t[o_[0]];

        vector<double> pr(k_);
        double sum = 0;
        for (int i = 0; i < k_; i++)
            sum += pr[i] = std::exp((vl[o_[i]] - vl[o_[0]]) / sp.temp);
        while (k_ > 1 && pr[k_ - 1] < sp.min_p)
            sum -= pr[--k_];
        double acc = 0;
        int m = 0;
        while (m < k_) {
            acc += pr[m++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(pr.begin(), pr.begin() + m);
        return t[o_[dist(rng)]];
    }

    // as qfn::Model::sample, over this vocabulary
    static int sample(const float* lo, const Sampling& sp, std::mt19937& rng) {
        if (sp.temp <= 0)
            return g_glue.argmax(lo, NV);

        int k_ = sp.top_k > 0 ? std::min(sp.top_k, NV) : NV;
        auto better = [&](int i, int j) { return lo[i] > lo[j] || (lo[i] == lo[j] && i < j); };
        thread_local vector<int> idx(NV);
        if (k_ <= 256) {
            k_ = g_glue.topk(lo, NV, k_, idx.data());
        } else {
            const int c = g_glue.above(lo, NV, -INFINITY, idx.data(), NV);
            k_ = std::min(k_, c);
            if (k_ == c)
                std::sort(idx.begin(), idx.begin() + c, better);
            else
                std::partial_sort(idx.begin(), idx.begin() + k_, idx.begin() + c, better);
        }

        vector<double> pr(k_);
        double sum = 0;
        for (int i = 0; i < k_; i++)
            sum += pr[i] = std::exp((lo[idx[i]] - lo[idx[0]]) / sp.temp);
        while (k_ > 1 && pr[k_ - 1] < sp.min_p)
            sum -= pr[--k_];
        double acc = 0;
        int n = 0;
        while (n < k_) {
            acc += pr[n++] / sum;
            if (acc >= sp.top_p)
                break;
        }

        std::discrete_distribution<int> dist(pr.begin(), pr.begin() + n);
        return idx[dist(rng)];
    }

    // ---- CPU pieces

    // the step's token rows t0 .. t1 - 1 into hX: a text token's embedding row, RMS-normed; an image row as it is
    void embed(const int* tok, const float* const* img, int t0, int t1) {
        const Tensor& t = tc.model.get("token_embd.weight");
        const float* nw = enorm.data();
        for (int i = t0; i < t1; i++) {
            float* row = hX + (size_t)i * D;
            if (img[i]) {
                memcpy(row, img[i], D * 4);
                continue;
            }
            deq(t.type, t.row(tok[i]), D, row);
            double ss = 0;
            for (int c = 0; c < D; c++)
                ss += (double)row[c] * row[c];
            const float s = 1.f / sqrtf((float)(ss / D) + eps);
            for (int c = 0; c < D; c++)
                row[c] *= s * nw[c];
        }
    }

    // ---- snapshots (rt/kvstore.h), in visit order so they restore under any split: a slot's convolution rings, then
    // its window rings; a page's K and V rows of every global visit

    static int windows_before(int vv) {
        int n = 0;
        for (int u = 0; u < vv; u++)
            n += !global_layer(layer_of(u));
        return n;
    }

    template <class Stages> static size_t snap_state(Stages& st0, int slot, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t wb = (size_t)NWB * kv_bytes(st0[0]->kvt), cr = (size_t)NVIS * NRB * 4;
        if (ps)
            for (auto* m : st0) {
                ps->push_back({ m->g->device, (uint8_t*)(m->ring + slot * m->sR), m->sR * 4, h + (size_t)m->v0 * NRB * 4 });
                ps->push_back({ m->g->device, (uint8_t*)m->wkv + slot * m->nwin * wb, m->nwin * wb, h + cr + windows_before(m->v0) * wb });
            }
        return cr + windows_before(NVIS) * wb;
    }

    template <class Stages> static size_t snap_page(Stages& st0, int page, uint8_t* h, vector<kvs::Piece>* ps) {
        const size_t kb = kv_bytes(st0[0]->kvt), vb = (size_t)NVB * kb;
        if (ps)
            for (auto* m : st0)
                ps->push_back({ m->g->device, (uint8_t*)m->kvp + (size_t)page * m->page_elems() * kb, m->nglob * vb,
                                h + (m->v0 - windows_before(m->v0)) * vb });
        return (NVIS - windows_before(NVIS)) * vb;
    }
};

// one wave: the stages in layer order
struct Pipe {
    vector<Model*> stages;
    int wave = 0;
    int residual = 0;

    Model& at_visit(int vv) {
        for (Model* m : stages)
            if (vv < m->v1)
                return *m;
        return *stages.back();
    }

    Model& last() { return *stages.back(); }

    // One step of this wave: the embedding, each stage's visits (the carry over each boundary), the head, sampling
    Step* plan(shared_ptr<vector<Seg>> segs, uint32_t id, bool = false, shared_ptr<Chain> after = {}, shared_ptr<Chain> sig = {}) {
        heap::Scope scope(heap::Scheduler);
        auto* s = new Step;
        s->id = id;
        s->wave = wave;
        s->t0 = now_ns();

        vector<Seg>& sg = *segs;
        Meta& M = *stages[0]->hm;
        meta_init(M);
        int T = 0, nsample = 0;
        auto tok = make_shared<vector<int>>();
        auto img = make_shared<vector<const float*>>();
        M.nseg = (int)sg.size();
        M.nlog = 0;
        M.n2 = 0;
        for (int i = 0; i < M.nseg; i++) {
            Seg& g = sg[i];
            const int n = (int)g.tok.size(), p0 = (int)(g.sq->toks.size() + g.sq->ahead.size());
            M.maxpos = std::max(M.maxpos, p0 + n);
            M.s0[i] = T;
            M.sn[i] = n;
            M.sslot[i] = g.sq->slot;
            M.sbuf[i] = 0;
            M.ckpt[i] = -1;
            g.p0 = p0;
            for (int k = 0; k < 3; k++) {
                const int p = p0 - 1 - k, nt = (int)g.sq->toks.size();
                g.prev[k] = p < 0 ? -1 : p < nt ? g.sq->toks[p] : g.sq->ahead[p - nt];
            }
            for (int k = 0; k < n; k++) {
                const float* im = g.sq->erow(p0 + k);
                M.pos[T + k] = p0 + k;
                M.slot[T + k] = g.sq->slot;
                M.tseg[T + k] = i;
                M.rp[T + k][0] = p0 + k;
                M.rp[T + k][1] = im != nullptr;
                M.rp[T + k][2] = 0;
                img->push_back(im);
            }

            M.poff[i] = M.npages;
            std::copy(g.sq->pages.begin(), g.sq->pages.end(), M.page + M.npages);
            M.npages += (int)g.sq->pages.size();
            g.lrow0 = M.nlog;
            for (int k = n - g.nlog; k < n; k++)
                M.lrow[M.nlog++] = T + k;
            tok->insert(tok->end(), g.tok.begin(), g.tok.end());
            T += n;
            nsample += g.sample;
            if (g.prompt)
                s->prefill += n;
        }

        M.T = T;
        for (size_t k = 1; k < stages.size(); k++)
            memcpy(stages[k]->hm, &M, meta_bytes(M));
        s->tokens = T;
        s->result = nsample;
        const int nlog = M.nlog;

        Job* gate = nullptr;
        if (after) {
            gate = add_job(s, stages[0]->cpu, K_ROUTE, -1);
            gate->prep = [](Job& j) { j.items = 0; };
            after->after(DONE, gate);
        }
        if (sig)   // no history beyond the positional state: nothing waits on it
            sig->signal(DONE + 1);

        auto copy = [&](Model& m, Copy what, int l, int dir, void* dst, const void* src, size_t n) {
            Job* j = add_job(s, m.g, K_COPY, l, dir);
            j->gpu = [dst, src, n](Job&, void* st) { CK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDefault, (cudaStream_t)st)); };
            j->aux = (uint32_t)n;
            j->what = what;
            return j;
        };

        auto gpu = [&](Model& m, Kind k, int l, function<void(cudaStream_t)> fn) {
            Job* j = add_job(s, m.g, k, l, 0);
            j->gpu = [fn](Job&, void* st) { fn((cudaStream_t)st); };
            return j;
        };

        auto cpun = [&](Kind k, int l, int items, function<void(int)> fn) {
            Job* j = add_job(s, stages[0]->cpu, k, l);
            j->items = items;
            j->cpu = [fn](Job&, int i) { fn(i); };
            return j;
        };

        vector<vector<Job*>> pre(stages.size());
        for (size_t k = 0; k < stages.size(); k++) {
            Model* m = stages[k];
            pre[k].push_back(copy(*m, C_META, -1, 1, m->md, m->hm, meta_bytes(*m->hm)));
        }

        auto enter = [&](Model* m, Job* j) {
            const size_t k = std::find(stages.begin(), stages.end(), m) - stages.begin();
            for (Job* p : pre[k])
                edge(p, j);
            pre[k].clear();
        };

        // the embedding on IO workers, up to stage 0
        Model* m0 = stages[0];
        const int nr = (T + Model::ER - 1) / Model::ER;
        Job* emb = cpun(K_EMBED, -1, nr, [m0, tok, img, T](int i) { m0->embed(tok->data(), img->data(), i * Model::ER, std::min(T, (i + 1) * Model::ER)); });
        emb->lane = m0->xc->io;
        Job* prev = copy(*m0, C_EMBED, -1, 1, m0->cur, m0->hX, (size_t)T * D * 4);
        edge(emb, prev);

        const size_t S = (size_t)(TMAX + 2) * D;
        for (int vv = 0; vv < NVIS; vv++) {
            Model* m = &at_visit(vv);
            const int l = layer_of(vv);
            if (vv == m->v0 && vv > 0) {   // stage boundary: the stream and the blocks through this stage's pinned staging
                Model* src = &at_visit(vv - 1);
                const int nb = blocks_at(vv);
                Job* down = copy(*src, C_RESIDUAL, l, 2, m->hX, src->cur, (size_t)T * D * 4);
                edge(prev, down);
                Job* up = copy(*m, C_RESIDUAL, l, 1, m->cur, m->hX, (size_t)T * D * 4);
                edge(down, up);
                prev = up;
                for (int b = 0; b < nb; b++) {
                    float* hb = m->hX + (size_t)(1 + b) * TMAX * D;
                    Job* bd = copy(*src, C_RESIDUAL, l, 2, hb, src->blk + b * S, (size_t)T * D * 4);
                    edge(down, bd);
                    Job* bu = copy(*m, C_RESIDUAL, l, 1, m->blk + b * S, hb, (size_t)T * D * 4);
                    edge(bd, bu);
                    edge(prev, bu);
                    prev = bu;
                }
                if (src == stages[0]) {
                    Job* p0 = add_job(s, stages[0]->cpu, K_PLAN, l);
                    p0->cpu = [s](Job&, int) {
                        s->past0 = true;
                        g_inbox.wake();
                    };
                    edge(down, p0);
                }
            }

            Job* vj;
            if (!after && !sig) {   // the stage's visits in one graph
                vj = gpu(*m, K_QSA, l, [m, T](cudaStream_t q) { m->run(Model::STAGE, T, q, [=](cudaStream_t sq) { m->visits(T, sq); }); });
                vv = m->v1 - 1;
            } else {
                vj = gpu(*m, K_QSA, l, [m, vv, T](cudaStream_t q) { m->run(vv * 8, T, q, [=](cudaStream_t sq) { m->visit(vv, T, sq); }); });
            }
            enter(m, vj);
            edge(prev, vj);
            if (after)   // a prompt's next chunk: each visit after the chunk before's
                after->after(vv, vj);
            if (sig) {
                Job* t = add_job(s, stages[0]->cpu, K_ROUTE, l);
                t->prep = [sig, vv](Job& t) {
                    t.items = 0;
                    sig->signal(vv);
                };
                edge(vj, t);
            }
            m->xc->n_hit += (uint64_t)T * TOPK * (after || sig ? 1 : m->nvis());
            m->xc->n_all += (uint64_t)T * TOPK * (after || sig ? 1 : m->nvis());
            prev = vj;
        }

        // the head, its logits (or each row's candidates) to the CPU, then sampling
        Model* h = &last();
        bool cand = qfn::sample_cands && nsample > 0;
        for (Seg& g : sg)
            cand &= !g.sample || g.sq->plain(Model::CAND_K);
        if (nlog) {
            Job* hd = gpu(*h, K_HEAD, -1, [h, nlog, cand](cudaStream_t q) {
                if (cand)
                    h->run(NVIS * 8 + 6, nlog, q, [=](cudaStream_t sq) { h->head_cand(nlog, sq); });
                else
                    h->run(NVIS * 8, nlog, q, [=](cudaStream_t sq) { h->head(nlog, sq); });
            });
            edge(prev, hd);
            Job* logits_d2h;
            if (cand) {
                logits_d2h = add_job(s, h->g, K_COPY, -1, 2);
                logits_d2h->what = C_LOGITS;
                logits_d2h->aux = (uint32_t)(nlog * (2 * Model::CCAP + 1) * 4);
                logits_d2h->gpu = [h, nlog](Job&, void* q) {
                    const size_t n = (size_t)nlog * Model::CCAP * 4;
                    CK(cudaMemcpyAsync(h->hccnt, h->ccnt, (size_t)nlog * 4, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hcval, h->cval, n, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                    CK(cudaMemcpyAsync(h->hcidx, h->cidx, n, cudaMemcpyDeviceToHost, (cudaStream_t)q));
                };
            } else {
                logits_d2h = copy(*h, C_LOGITS, -1, 2, h->hlogits, h->logits, (size_t)nlog * NV * 4);
            }
            edge(hd, logits_d2h);
            if (!nsample)
                return s;

            prev = logits_d2h;
        }

        auto idx = make_shared<vector<int>>();
        for (int i = 0; i < (int)sg.size(); i++)
            if (sg[i].sample)
                idx->push_back(i);
        Job* smp = add_job(s, stages[0]->cpu, K_HEAD, -1);
        smp->items = nsample;
        smp->cpu = [h, segs, idx, cand](Job&, int i) {
            Seg& g = (*segs)[(*idx)[i]];
            thread_local vector<float> row(NV);
            auto at = [&](int k) { return (const float*)h->hlogits + (size_t)(g.lrow0 + k) * NV; };
            auto ban = [&](const float* lo, int k) { return g.sq->adjust(lo, row, g.tok, g.draft >= 0 ? k + 1 : (int)g.tok.size(), k, g.out); };
            auto draw = [&](int k) { return cand ? h->sample_cand(g.lrow0 + k, g.sq->smp, g.sq->rng) : Model::sample(ban(at(k), k), g.sq->smp, g.sq->rng); };
            g.out = draw(g.nlog - 1);
        };

        edge(prev, smp);
        if (gate)
            edge(gate, smp);
        return s;
    }
};

}   // namespace ink
