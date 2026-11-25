#pragma once
// Inkling 2's vision encoder (the mmproj GGUF, llama.cpp's inkling2v): a ViT of 23 pre-norm blocks of 1024 (LayerNorm,
// 16 heads of 64 with a 2-D rotary embedding, layer scales, a GELU MLP of 4096) over 20 x 20 patches of the image padded
// right and bottom to multiples of 40, a CLS token in front; then without the CLS token, 2 x 2 patches merged and a GELU
// MLP to the text model's 2304. A w x h image -> (w / 40) x (h / 40) tokens (rounded up) in raster order, which the text
// model reads as they are in place of its pad tokens. Same interface as vis::Encoder (rt/vision.h). Its kernels are
// rt/ink_vision.cu's (nvcc is C++17: it sees the ops only).
#include "ops.h"

// ---- f16 activations, f32 sums and residual; rows of 1024
// the px x py grid of 20 x 20 patches of an RGB image (h x w x 3 bytes) as f16 rows, row-major: [3][20][20] values (v -
// 127.5) / 127.5, v = -1 past the image's right and bottom edges, then zeros to 1216
void ink_vis_patches(const uint8_t* img, int h, int w, int px, int py, void* out, cudaStream_t st);
// X rows 1 .. px py (the patches) += the 32 x 32 position embeddings resized bilinearly (as ggml_interpolate: half-pixel
// centers) to px x py, X row 0 = cls; then each row LayerNorm(w, b)
void ink_vis_embed(float* X, const float* pos, const float* cls, const float* w, const float* b, int px, int py, float eps,
                   cudaStream_t st);
// X += s y, s a layer scale per column
void ink_vis_scale_add(float* X, const float* y, const float* s, int rows, cudaStream_t st);
// the 2 x 2 merge of the px x py patch rows: merged token (a, b) in raster order as f16
// [p(2a, 2b) | p(2a + 1, 2b) | p(2a, 2b + 1) | p(2a + 1, 2b + 1)]
void ink_vis_merge(const float* X, int px, int py, void* out, cudaStream_t st);

#ifndef __CUDACC__
#include "vision.h"

namespace ink {

struct Vision {
    static constexpr int PATCH = 20, D = 1024, HEADS = 16, HD = 64, FF = 4096, SIDE = 32, PK = 1216;   // PK: a patch's values
    int nout = 2304;
    int dev = 0;
    int max_tok = 1024;   // the largest image, in tokens (sizes the workspace)
    int nl = 0;
    float eps = 1e-5f;
    fbr::Model m;

    struct Layer {
        void *qkv, *o, *up, *down;   // f16 [N][K]; qkv: [q | k | v]
        float *qkv_b, *o_b, *up_b, *down_b;
        float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
        float *ls1, *ls2;   // the layer scales of the attention's and the MLP's outputs
    };

    vector<Layer> L;
    void* pe;               // the patch embedding, f16 [D][PK]
    float* pos;             // the position embeddings, SIDE x SIDE rows
    float* cls;             // the CLS token with its position embedding
    float *pre_w, *pre_b;   // the LayerNorm before the blocks
    void *mm1, *mm2;        // the projector: 4 patches -> GELU MLP (4 D) -> nout, f16, no biases
    float* zero;            // a zero bias (op_hgemm adds one)

    // workspace for max_tok tokens (4 patches each) and the CLS token; f16 but for X, R and Y
    uint8_t* img;   // the image
    void* pt;       // patch rows
    float* X;       // the residual
    float* R;       // the attention's or the MLP's output, before its layer scale
    void *Hn, *A;   // a normed copy, the attention output (D)
    void* QKV;      // 3 D
    void* U;        // FF
    void* M1;       // merged rows (4 D)
    void* Z;        // the projector's hidden rows (4 D)
    float* Y;       // its output (nout)

    // a request's image: nx x ny tokens of a w x h image
    bool valid(int nx, int ny, int w, int h) const {
        return w > 0 && h > 0 && nx * ny <= max_tok && nx == (w + 39) / 40 && ny == (h + 39) / 40;
    }

    bool load(const string& manifest, bool direct) {
        if (!m.load(manifest, false, direct) || !m.hp.count("clip.vision.block_count"))
            return false;

        nl = (int)m.hpi("clip.vision.block_count");
        eps = (float)m.hpf("clip.vision.attention.layer_norm_epsilon");
        nout = (int)m.hpi("clip.vision.projection_dim");
        return m.find("v.class_embd") != nullptr;
    }

    template <class F> void buffers(F dv) {
        auto f = [&](size_t n, const char* l) { return (float*)dv(n * 4, l); };
        auto h = [&](size_t n, const char* l) { return (void*)dv(n * 2, l); };
        L.resize(nl);
        for (Layer& y : L) {
            y.qkv = h((size_t)3 * D * D, "vision weights");
            y.o = h((size_t)D * D, "vision weights");
            y.up = h((size_t)FF * D, "vision weights");
            y.down = h((size_t)D * FF, "vision weights");
            y.qkv_b = f(3 * D, "vision weights");
            y.o_b = f(D, "vision weights");
            y.up_b = f(FF, "vision weights");
            y.down_b = f(D, "vision weights");
            y.ln1_w = f(D, "vision weights");
            y.ln1_b = f(D, "vision weights");
            y.ln2_w = f(D, "vision weights");
            y.ln2_b = f(D, "vision weights");
            y.ls1 = f(D, "vision weights");
            y.ls2 = f(D, "vision weights");
        }

        pe = h((size_t)D * PK, "vision weights");
        pos = f((size_t)SIDE * SIDE * D, "vision weights");
        cls = f(D, "vision weights");
        pre_w = f(D, "vision weights");
        pre_b = f(D, "vision weights");
        mm1 = h((size_t)16 * D * D, "vision weights");
        mm2 = h((size_t)nout * 4 * D, "vision weights");
        zero = f(4 * D, "vision weights");
        const size_t nt = max_tok, n = nt * 4 + 1;
        img = (uint8_t*)dv(nt * 40 * 40 * 3, "vision workspace");
        pt = h(nt * 4 * PK, "vision workspace");
        X = f(n * D, "vision workspace");
        R = f(n * D, "vision workspace");
        Hn = h(n * D, "vision workspace");
        A = h(n * D, "vision workspace");
        QKV = h(n * 3 * D, "vision workspace");
        U = h(n * FF, "vision workspace");
        M1 = h(nt * 4 * D, "vision workspace");
        Z = h(nt * 4 * D, "vision workspace");
        Y = f(nt * nout, "vision workspace");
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

    // the buffers from space sp, the weights into them (the matrices f16 as in the file)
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
            for (int k = 0; k < 3; k++) {
                const string n = b + "attn_" + "qkv"[k];
                up((uint8_t*)y.qkv + (size_t)k * D * D * 2, read(n + ".weight"));
                up(y.qkv_b + k * D, read(n + ".bias"));
            }

            up(y.o, read(b + "attn_out.weight"));
            up(y.o_b, read(b + "attn_out.bias"));
            up(y.up, read(b + "ffn_up.weight"));
            up(y.up_b, read(b + "ffn_up.bias"));
            up(y.down, read(b + "ffn_down.weight"));
            up(y.down_b, read(b + "ffn_down.bias"));
            up(y.ln1_w, read(b + "ln1.weight"));
            up(y.ln1_b, read(b + "ln1.bias"));
            up(y.ln2_w, read(b + "ln2.weight"));
            up(y.ln2_b, read(b + "ln2.bias"));
            up(y.ls1, read(b + "ls1.weight"));
            up(y.ls2, read(b + "ls2.weight"));
        }

        const vector<uint8_t> w(read("v.patch_embd.weight"));   // [D][3][20][20], each row padded with zeros to PK
        CK(cudaMemset(pe, 0, (size_t)D * PK * 2));
        CK(cudaMemcpy2D(pe, PK * 2, w.data(), 3 * PATCH * PATCH * 2, 3 * PATCH * PATCH * 2, D, cudaMemcpyHostToDevice));
        up(pos, read("v.position_embd.weight"));
        vector<uint8_t> c(read("v.class_embd"));
        const vector<uint8_t> cp(read("v.class_position_embd.weight"));
        for (int i = 0; i < D; i++)
            ((float*)c.data())[i] += ((const float*)cp.data())[i];
        up(cls, c);
        up(pre_w, read("v.pre_ln.weight"));
        up(pre_b, read("v.pre_ln.bias"));
        up(mm1, read("mm.1.weight"));
        up(mm2, read("mm.2.weight"));
        CK(cudaMemset(zero, 0, (size_t)4 * D * 4));
        CK(cudaDeviceSynchronize());
    }

    // the image's embeddings into t.emb, on stream st
    void encode(vis::Task& t, cudaStream_t st) {
        const int nx = (t.w + 39) / 40, ny = (t.h + 39) / 40, px = 2 * nx, py = 2 * ny, n = px * py + 1, T = nx * ny;
        CK(cudaMemcpyAsync(img, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        ink_vis_patches(img, t.h, t.w, px, py, pt, st);
        op_hgemm(pt, pe, zero, X + D, n - 1, D, PK, 0, 0, st);
        ink_vis_embed(X, pos, cls, pre_w, pre_b, px, py, eps, st);
        for (Layer& y : L) {   // the biases, the rotary embedding and GELU in the GEMMs
            op_layernorm(X, Hn, y.ln1_w, y.ln1_b, n, D, eps, st);
            op_hgemm(Hn, y.qkv, y.qkv_b, QKV, n, 3 * D, D, 6, px, st);
            op_vis_attn(QKV, A, n, HEADS, HD, st);
            op_hgemm(A, y.o, y.o_b, R, n, D, D, 0, 0, st);
            ink_vis_scale_add(X, R, y.ls1, n, st);
            op_layernorm(X, Hn, y.ln2_w, y.ln2_b, n, D, eps, st);
            op_hgemm(Hn, y.up, y.up_b, U, n, FF, D, 5, 0, st);
            op_hgemm(U, y.down, y.down_b, R, n, D, FF, 0, 0, st);
            ink_vis_scale_add(X, R, y.ls2, n, st);
        }

        ink_vis_merge(X + D, px, py, M1, st);   // the patches without the CLS token
        op_hgemm(M1, mm1, zero, Z, T, 4 * D, 4 * D, 5, 0, st);
        op_hgemm(Z, mm2, zero, Y, T, nout, 4 * D, 0, 0, st);
        t.nout = nout;
        t.emb.resize((size_t)T * nout);
        CK(cudaMemcpyAsync(t.emb.data(), Y, t.emb.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
};

}   // namespace ink
#endif
