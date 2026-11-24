#pragma once
// DeepSeek V4.1's vision encoder (the mmproj GGUF, llama.cpp's deepseek41v; DeepSeek's inference/vision.py): a ViT of
// 32 pre-norm blocks of 1024 (RMSNorm, 16 heads of 64 with a 2-D rotary embedding, SwiGLU 2816) over 14 x 14 patches of
// an image padded to multiples of 14, then the aligner (3 x 3 patches merged, a GELU MLP to the text model's 5120). An
// image's tokens are [start] ([image] x lw [newline]) x lh [end]: Task.emb holds that whole block, so the text model
// reads each of its positions in place of its pad token. Same interface as vis::Encoder (rt/vision.h).
#include "vision.h"
#include "dsf_ops.h"

namespace dsf {

struct Vision {
    static constexpr int PATCH = 14, D = 1024, HEADS = 16, HD = 64, FF = 2816, PK = 608;
    int nout = 5120;
    int dev = 0;
    int max_tok = 1024;   // the largest image, in text tokens (its block)
    int nl = 0;
    float eps = 1e-6f;
    fbr::Model m;

    struct Layer {
        void *qkv, *o, *gu, *down;   // f16 [N][K]; gu: [gate | up]
        float *qkv_b, *o_b, *ln1, *ln2;
    };

    vector<Layer> L;
    void* pe;     // the patch embedding, f16 [D][hi PK | lo PK]
    float* pe_b;
    float* post;  // the last RMSNorm
    void *mm1, *mm2;
    float *mm1_b, *mm2_b;
    float* zero;   // a zero bias (op_hgemm adds one)
    vector<float> start, end, newline;   // the block's learned rows

    // workspace for the largest image: max_tok blocks of 3 x 3 patches
    uint8_t* img;
    void* pt;      // patch rows
    float* X;      // the residual
    void *Hn, *A, *QKV, *GU, *U;
    void* M1;      // merged rows (9 D)
    float* Z;      // the aligner's hidden rows (f32), then
    void* Zh;      // as f16
    float* Y;

    static int grid(int n) { return (n + 2) / 3; }   // aligner rows (or columns) of n patches

    // a request's image: nx block tokens of a w x h image (ny 1)
    bool valid(int nx, int ny, int w, int h) const {
        return ny == 1 && w % PATCH == 0 && h % PATCH == 0 && w > 0 && h > 0 && nx <= max_tok &&
               nx == grid(h / PATCH) * (grid(w / PATCH) + 1) + 2;
    }

    bool load(const string& manifest, bool direct) {
        if (!m.load(manifest, false, direct) || !m.hp.count("clip.vision.block_count"))
            return false;

        nl = (int)m.hpi("clip.vision.block_count");
        eps = (float)m.hpf("clip.vision.attention.layer_norm_epsilon");
        nout = (int)m.hpi("clip.vision.projection_dim");
        return m.find("v.token_embd.img_start") != nullptr;
    }

    template <class F> void buffers(F dv) {
        auto f = [&](size_t n, const char* l) { return (float*)dv(n * 4, l); };
        auto h = [&](size_t n, const char* l) { return (void*)dv(n * 2, l); };
        L.resize(nl);
        for (Layer& y : L) {
            y.qkv = h((size_t)3 * D * D, "vision weights");
            y.o = h((size_t)D * D, "vision weights");
            y.gu = h((size_t)2 * FF * D, "vision weights");
            y.down = h((size_t)D * FF, "vision weights");
            y.qkv_b = f(3 * D, "vision weights");
            y.o_b = f(D, "vision weights");
            y.ln1 = f(D, "vision weights");
            y.ln2 = f(D, "vision weights");
        }

        pe = h((size_t)D * 2 * PK, "vision weights");
        pe_b = f(D, "vision weights");
        post = f(D, "vision weights");
        mm1 = h((size_t)nout * 9 * D, "vision weights");
        mm1_b = f(nout, "vision weights");
        mm2 = h((size_t)nout * nout, "vision weights");
        mm2_b = f(nout, "vision weights");
        zero = f(std::max(2 * FF, nout), "vision weights");
        const size_t nb = max_tok, n = nb * 9;
        img = (uint8_t*)dv(n * PATCH * PATCH * 3, "vision workspace");
        pt = h(n * 2 * PK, "vision workspace");
        X = f(n * D, "vision workspace");
        Hn = h(n * D, "vision workspace");
        A = h(n * D, "vision workspace");
        QKV = h(n * 3 * D, "vision workspace");
        GU = h(n * 2 * FF, "vision workspace");
        U = h(n * FF, "vision workspace");
        M1 = h(nb * 9 * D, "vision workspace");
        Z = f(nb * nout, "vision workspace");
        Zh = h(nb * nout, "vision workspace");
        Y = f(nb * nout, "vision workspace");
    }

    size_t bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    vector<uint8_t> read(const string& name) {
        const fbr::Tensor& t = m.get(name);
        vector<uint8_t> b(t.size);
        if (!t.read(0, t.size, b.data())) {
            fprintf(stderr, "cannot read %s\n", t.path.c_str());
            exit(1);
        }

        return b;
    }

    void place(Space* sp) {
        heap::Scope scope(heap::Vision);
        buffers([&](size_t n, const char* l) {
            uint8_t* p = sp->alloc(n, l);
            if (!p) {
                fprintf(stderr, "%s: out of space for %s\n", sp->name.c_str(), l);
                exit(1);
            }

            return p;
        });

        CK(cudaSetDevice(dev));
        auto up = [&](void* dst, const vector<uint8_t>& src) { CK(cudaMemcpy(dst, src.data(), src.size(), cudaMemcpyHostToDevice)); };
        for (int l = 0; l < nl; l++) {
            const string b = "v.blk." + to_string(l) + ".";
            Layer& y = L[l];
            up(y.qkv, read(b + "attn_qkv.weight"));
            up(y.qkv_b, read(b + "attn_qkv.bias"));
            up(y.o, read(b + "attn_out.weight"));
            up(y.o_b, read(b + "attn_out.bias"));
            up(y.gu, read(b + "ffn_gate.weight"));
            up((uint8_t*)y.gu + (size_t)FF * D * 2, read(b + "ffn_up.weight"));
            up(y.down, read(b + "ffn_down.weight"));
            up(y.ln1, read(b + "ln1.weight"));
            up(y.ln2, read(b + "ln2.weight"));
            op_f16_from_bf16(y.qkv, (size_t)3 * D * D, 0);
            op_f16_from_bf16(y.o, (size_t)D * D, 0);
            op_f16_from_bf16(y.gu, (size_t)2 * FF * D, 0);
            op_f16_from_bf16(y.down, (size_t)D * FF, 0);
        }

        {   // the patch embedding (f32 [D][3 x 14 x 14]) split into f16 hi + lo, zero padded to PK each
            const vector<uint8_t> w0(read("v.patch_embd.weight"));
            const float* a = (const float*)w0.data();
            const int K = 3 * PATCH * PATCH;
            vector<uint8_t> hl((size_t)D * 2 * PK * 2, 0);
            for (size_t i = 0; i < (size_t)D * K; i++) {
                const uint16_t hh = fbm::f16_from_soft(a[i]);
                const uint16_t ll = fbm::f16_from_soft(a[i] - fbm::f16_soft(hh));
                const size_t r = i / K, c = i % K;
                memcpy(&hl[(r * 2 * PK + c) * 2], &hh, 2);
                memcpy(&hl[(r * 2 * PK + PK + c) * 2], &ll, 2);
            }

            up(pe, hl);
        }

        up(pe_b, read("v.patch_embd.bias"));
        up(post, read("v.post_ln.weight"));
        up(mm1, read("mm.1.weight"));
        up(mm1_b, read("mm.1.bias"));
        up(mm2, read("mm.2.weight"));
        up(mm2_b, read("mm.2.bias"));
        op_f16_from_bf16(mm1, (size_t)nout * 9 * D, 0);
        op_f16_from_bf16(mm2, (size_t)nout * nout, 0);
        CK(cudaMemset(zero, 0, (size_t)std::max(2 * FF, nout) * 4));
        auto row = [&](const char* n) {
            const vector<uint8_t> b = read(n);
            return vector<float>((const float*)b.data(), (const float*)b.data() + nout);
        };
        start = row("v.token_embd.img_start");
        end = row("v.token_embd.img_end");
        newline = row("v.image_newline");
        CK(cudaDeviceSynchronize());
    }

    void encode(vis::Task& t, cudaStream_t st) {
        const int px = t.w / PATCH, py = t.h / PATCH, n = px * py, lw = grid(px), lh = grid(py), nb = lw * lh;
        CK(cudaMemcpyAsync(img, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        dsf_vis_patches(img, t.h, t.w, pt, st);
        op_hgemm(pt, pe, pe_b, X, n, D, 2 * PK, 0, 0, st);
        for (Layer& y : L) {   // the biases and the residual adds in the GEMMs
            dsf_vis_rms(X, y.ln1, Hn, n, eps, st);
            op_hgemm(Hn, y.qkv, y.qkv_b, QKV, n, 3 * D, D, 2, 0, st);
            dsf_vis_rope(QKV, n, px, st);
            op_vis_attn(QKV, A, n, HEADS, HD, st);
            op_hgemm(A, y.o, y.o_b, X, n, D, D, 1, 0, st);
            dsf_vis_rms(X, y.ln2, Hn, n, eps, st);
            op_hgemm(Hn, y.gu, zero, GU, n, 2 * FF, D, 2, 0, st);
            dsf_vis_swiglu(GU, U, n, st);
            op_hgemm(U, y.down, zero, X, n, D, FF, 1, 0, st);
        }

        dsf_vis_rms(X, post, Hn, n, eps, st);
        dsf_vis_unfold(Hn, px, py, M1, st);
        op_hgemm(M1, mm1, mm1_b, Z, nb, nout, 9 * D, 0, 0, st);
        dsf_gelu_h(Z, Zh, (size_t)nb * nout, st);
        op_hgemm(Zh, mm2, mm2_b, Y, nb, nout, nout, 0, 0, st);
        vector<float> rows((size_t)nb * nout);
        CK(cudaMemcpyAsync(rows.data(), Y, rows.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));

        // the block: [start] (lw rows, newline) x lh [end]
        t.nout = nout;
        t.emb.clear();
        t.emb.reserve(((size_t)lh * (lw + 1) + 2) * nout);
        t.emb.insert(t.emb.end(), start.begin(), start.end());
        for (int y = 0; y < lh; y++) {
            t.emb.insert(t.emb.end(), rows.begin() + (size_t)y * lw * nout, rows.begin() + (size_t)(y + 1) * lw * nout);
            t.emb.insert(t.emb.end(), newline.begin(), newline.end());
        }
        t.emb.insert(t.emb.end(), end.begin(), end.end());
    }
};

}   // namespace dsf
