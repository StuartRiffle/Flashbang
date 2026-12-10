#pragma once
// GLM 5.3 Flash's vision encoder (the mmproj GGUF, llama.cpp's glm5v: its glm4v graph with a clamped SwiGLU): a ViT of
// 24 pre-norm blocks of 1024 (RMSNorm; 16 heads of 64, q and k RMS-normed per head, then a 2-D rotary embedding and no
// position embeddings; a SwiGLU MLP of 4096) over 14 x 14 patches in merge order; then 2 x 2 patches merged (a
// convolution to 4096), a linear layer, LayerNorm and GELU, and a SwiGLU MLP of 10240 to the text model's 4096. Both
// SwiGLUs clamp: silu(min(g, 10)) clamp(u, -10, 10). An image with sides of multiples of 28 -> (w / 28) x (h / 28)
// tokens in raster order, which the text model reads as they are in place of its pad tokens. The package's matrices are
// q8_0, f16 here. Same interface as vis::Encoder (rt/vision.h); its kernels are rt/glm_vision.cu's.
#include "ops.h"

// ---- f16 activations, f32 sums and residual
// an RGB image (h x w x 3 bytes, sides multiples of 28) as f16 rows of 14 x 14 patches in merge order (the 2 x 2 blocks
// row-major, each block's patches row-major): [3][14][14] values (v / 255 - mean) / sd per channel, zeros to 608, each
// twice (1216 wide: for split weights)
void glm_vis_patches(const uint8_t* img, int h, int w, const float* mean, const float* sd, void* out, cudaStream_t st);
// q and k of f16 rows [q | k | v] of 3 x 1024: each head of 64 RMS-normed (weights qn, kn), then turned by the 2-D rotary
// embedding: pairs (i, i + 32), by the patch's row (i < 16) or column (n patches in merge order, px a row), base 10000 over 32
void glm_vis_qk(void* qkv, const float* qn, const float* kn, int n, int px, float eps, cudaStream_t st);
// h = silu(min(g, c)) clamp(u, -c, c) of f16 rows [gate f | up f] into rows of f
void glm_vis_swiglu(const void* gu, void* h, int rows, int f, float c, cudaStream_t st);
// y (f16) = GELU(LayerNorm(x; w, b)) (the erf form), rows of n (a multiple of 256, at most 4096)
void glm_vis_ln_gelu(const float* x, const float* w, const float* b, void* y, int rows, int n, float eps, cudaStream_t st);
// n values of q8_0 blocks as f16
void glm_vis_q8(const void* q, void* out, size_t n, cudaStream_t st);

#ifndef __CUDACC__
#include "vision.h"
#include "dsf_ops.h"

namespace glm {

struct Vision {
    static constexpr int PATCH = 14, D = 1024, HEADS = 16, HD = 64, FF = 4096, PK = 608;   // PK: a patch's values
    static constexpr int MFF = 10240;   // the merger MLP's width
    int nout = 4096;                    // the text model's width (and the merger's)
    int dev = 0;
    int max_tok = 1024;   // the largest image, in tokens (sizes the workspace)
    int nl = 0;
    float eps = 1e-5f;
    float clamp = 10.f;       // the SwiGLUs'
    float mean[3], sd[3];     // the pixels' normalization
    fbr::Model m;

    struct Layer {
        void *qkv, *o, *gu, *down;   // f16 [N][K]; gu: [gate | up]
        float *qkv_b, *o_b, *gu_b, *down_b;
        float *ln1, *ln2, *qn, *kn;
    };

    vector<Layer> L;
    void* pe;      // the patch embedding's two temporal kernels summed: f16 [D][hi PK | lo PK]
    float* pe_b;
    float* post;   // the last RMSNorm
    void* mrg;     // the 2 x 2 merge: f16 [nout][4 D], a patch's D columns after another's in merge order
    float* mrg_b;
    void *fc, *mgu, *mdn;   // the merger's linear layer and SwiGLU MLP (mgu: [gate | up]), f16, no biases
    float *ln_w, *ln_b;     // its LayerNorm
    float* zero;            // a zero bias (op_hgemm adds one)

    // workspace for max_tok tokens (4 patches each); f16 but for X; the merger's rows reuse it (below)
    uint8_t* img;   // the image
    void* pt;       // patch rows
    float* X;       // the residual
    void *Hn, *A;   // a normed copy, the attention output (D)
    void* QKV;      // 3 D
    void* GU;       // [gate | up] (2 FF); while placing, the q8_0 matrices' staging
    void* U;        // FF
    size_t gu_bytes = 0;

    // a request's image: nx x ny tokens of a w x h image
    bool valid(int nx, int ny, int w, int h) const { return nx > 0 && ny > 0 && nx * ny <= max_tok && w == nx * 28 && h == ny * 28; }

    bool load(const string& manifest, bool direct) {
        if (!m.load(manifest, false, direct) || !m.hp.count("clip.vision.block_count"))
            return false;

        nl = (int)m.hpi("clip.vision.block_count");
        eps = (float)m.hpf("clip.vision.attention.layer_norm_epsilon");
        nout = (int)m.hpi("clip.vision.projection_dim");
        clamp = (float)m.hpf("clip.vision.swiglu_clamp");
        for (int c = 0; c < 3; c++) {
            mean[c] = (float)m.hpf("clip.vision.image_mean", c);
            sd[c] = (float)m.hpf("clip.vision.image_std", c);
        }
        return m.find("mm.patch_merger.weight") != nullptr;
    }

    // the merger's rows in the tower's buffers, free by then: the merged rows (nout, f16) in A, the linear layer's (f32)
    // in X, normed in Hn, its MLP's in GU and U, the output (nout, f32) in QKV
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
            y.gu_b = f(2 * FF, "vision weights");
            y.down_b = f(D, "vision weights");
            y.ln1 = f(D, "vision weights");
            y.ln2 = f(D, "vision weights");
            y.qn = f(HD, "vision weights");
            y.kn = f(HD, "vision weights");
        }

        pe = h((size_t)D * 2 * PK, "vision weights");
        pe_b = f(D, "vision weights");
        post = f(D, "vision weights");
        mrg = h((size_t)nout * 4 * D, "vision weights");
        mrg_b = f(nout, "vision weights");
        fc = h((size_t)nout * nout, "vision weights");
        ln_w = f(nout, "vision weights");
        ln_b = f(nout, "vision weights");
        mgu = h((size_t)2 * MFF * nout, "vision weights");
        mdn = h((size_t)nout * MFF, "vision weights");
        zero = f(2 * MFF, "vision weights");
        const size_t nt = max_tok, n = nt * 4, mo = nt * nout;
        img = (uint8_t*)dv(n * PATCH * PATCH * 3, "vision workspace");
        pt = h(n * 2 * PK, "vision workspace");
        X = f(std::max(n * D, mo), "vision workspace");
        Hn = h(std::max(n * D, mo), "vision workspace");
        A = h(std::max(n * D, mo), "vision workspace");
        QKV = h(std::max(n * 3 * D, 2 * mo), "vision workspace");
        gu_bytes = std::max(n * 2 * FF, nt * 2 * MFF) * 2;
        GU = dv(gu_bytes, "vision workspace");
        U = h(std::max(n * FF, nt * MFF), "vision workspace");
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

    // the buffers from space sp, the weights into them (the q8_0 matrices as f16, staged through GU)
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
        auto mat = [&](void* dst, const string& name) {   // whole rows a chunk
            const fbr::Tensor& t = m.get(name);
            if (t.type != fb::T_Q8_0) {
                fprintf(stderr, "%s: not q8_0\n", name.c_str());
                exit(1);
            }

            const vector<uint8_t> b(read(name));
            const size_t rb = t.nb1(), rows = b.size() / rb, ch = gu_bytes / rb;
            for (size_t r = 0; r < rows; r += ch) {
                const size_t k = std::min(ch, rows - r);
                CK(cudaMemcpy(GU, b.data() + r * rb, k * rb, cudaMemcpyHostToDevice));
                glm_vis_q8(GU, (uint16_t*)dst + r * t.ne[0], k * t.ne[0], 0);
            }
        };

        for (int l = 0; l < nl; l++) {
            const string b = "v.blk." + to_string(l) + ".";
            Layer& y = L[l];
            mat(y.qkv, b + "attn_qkv.weight");
            up(y.qkv_b, read(b + "attn_qkv.bias"));
            mat(y.o, b + "attn_out.weight");
            up(y.o_b, read(b + "attn_out.bias"));
            mat(y.gu, b + "ffn_gate.weight");
            mat((uint16_t*)y.gu + (size_t)FF * D, b + "ffn_up.weight");
            up(y.gu_b, read(b + "ffn_gate.bias"));
            up(y.gu_b + FF, read(b + "ffn_up.bias"));
            mat(y.down, b + "ffn_down.weight");
            up(y.down_b, read(b + "ffn_down.bias"));
            up(y.ln1, read(b + "ln1.weight"));
            up(y.ln2, read(b + "ln2.weight"));
            up(y.qn, read(b + "attn_q_norm.weight"));
            up(y.kn, read(b + "attn_k_norm.weight"));
        }

        {   // the two temporal kernels of the patch embedding see the same frame: their sum (f32 [D][3 x 14 x 14]) split
            // into f16 hi + lo, zero padded to PK each
            const vector<uint8_t> w0(read("v.patch_embd.weight")), w1(read("v.patch_embd.weight.1"));
            const float *a = (const float*)w0.data(), *b = (const float*)w1.data();
            const int K = 3 * PATCH * PATCH;
            vector<uint8_t> hl((size_t)D * 2 * PK * 2, 0);
            for (size_t i = 0; i < (size_t)D * K; i++) {
                const float s = a[i] + b[i];
                const uint16_t hh = fbm::f16_from_soft(s);
                const uint16_t ll = fbm::f16_from_soft(s - fbm::f16_soft(hh));
                const size_t r = i / K, c = i % K;
                memcpy(&hl[(r * 2 * PK + c) * 2], &hh, 2);
                memcpy(&hl[(r * 2 * PK + PK + c) * 2], &ll, 2);
            }

            up(pe, hl);
        }

        {   // the merge's convolution (f32 [nout][D][ky][kx]) as a matrix over 4 patches' rows: f16 [nout][ky][kx][D]
            const vector<uint8_t> w(read("mm.patch_merger.weight"));
            const float* a = (const float*)w.data();
            vector<uint8_t> r((size_t)nout * 4 * D * 2);
            for (size_t o = 0; o < (size_t)nout; o++)
                for (int c = 0; c < D; c++)
                    for (int k = 0; k < 4; k++) {
                        const uint16_t v = fbm::f16_from_soft(a[(o * D + c) * 4 + k]);
                        memcpy(&r[((o * 4 + k) * D + c) * 2], &v, 2);
                    }
            up(mrg, r);
        }

        up(pe_b, read("v.patch_embd.bias"));
        up(post, read("v.post_ln.weight"));
        up(mrg_b, read("mm.patch_merger.bias"));
        mat(fc, "mm.model.fc.weight");
        up(ln_w, read("mm.post_norm.weight"));
        up(ln_b, read("mm.post_norm.bias"));
        mat(mgu, "mm.gate.weight");
        mat((uint16_t*)mgu + (size_t)MFF * nout, "mm.up.weight");
        mat(mdn, "mm.down.weight");
        CK(cudaMemset(zero, 0, (size_t)2 * MFF * 4));
        CK(cudaDeviceSynchronize());
    }

    // the image's embeddings into t.emb, on stream st
    void encode(vis::Task& t, cudaStream_t st) {
        const int px = t.w / PATCH, py = t.h / PATCH, n = px * py, T = n / 4;
        CK(cudaMemcpyAsync(img, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        glm_vis_patches(img, t.h, t.w, mean, sd, pt, st);
        op_hgemm(pt, pe, pe_b, X, n, D, 2 * PK, 0, 0, st);
        for (Layer& y : L) {   // the biases and the residual adds in the GEMMs
            dsf_vis_rms(X, y.ln1, Hn, n, eps, st);
            op_hgemm(Hn, y.qkv, y.qkv_b, QKV, n, 3 * D, D, 2, 0, st);
            glm_vis_qk(QKV, y.qn, y.kn, n, px, eps, st);
            op_vis_attn(QKV, A, n, HEADS, HD, st);
            op_hgemm(A, y.o, y.o_b, X, n, D, D, 1, 0, st);
            dsf_vis_rms(X, y.ln2, Hn, n, eps, st);
            op_hgemm(Hn, y.gu, y.gu_b, GU, n, 2 * FF, D, 2, 0, st);
            glm_vis_swiglu(GU, U, n, FF, clamp, st);
            op_hgemm(U, y.down, y.down_b, X, n, D, FF, 1, 0, st);
        }

        dsf_vis_rms(X, post, Hn, n, eps, st);
        op_hgemm(Hn, mrg, mrg_b, A, T, nout, 4 * D, 2, 0, st);   // 4 patches in merge order make one row of 4 D
        op_hgemm(A, fc, zero, X, T, nout, nout, 0, 0, st);
        glm_vis_ln_gelu(X, ln_w, ln_b, Hn, T, nout, 1e-5f, st);
        op_hgemm(Hn, mgu, zero, GU, T, 2 * MFF, nout, 2, 0, st);
        glm_vis_swiglu(GU, U, T, MFF, clamp, st);
        op_hgemm(U, mdn, zero, QKV, T, nout, MFF, 0, 0, st);
        t.nout = nout;
        t.emb.resize((size_t)T * nout);
        CK(cudaMemcpyAsync(t.emb.data(), QKV, t.emb.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
};

}   // namespace glm
#endif
