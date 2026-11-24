#pragma once
// The vision encoder: Qwen3-VL's ViT and patch merger (the model's mmproj GGUF, exported to a raw tree with
// tool/export_gguf.py and tool/manifest.py). An RGB image with sides of multiples of 32 -> one embedding of the text
// model's width per 2 x 2 patches, in raster order; the text model reads them in place of its image pad tokens. It
// runs as a GPU job on one GPU's compute stream, between that GPU's step jobs (RUNTIME.md 9).
#include "../src/std.h"
#include "mem.h"
#include "model.h"
#include "ops.h"
#include <atomic>

namespace vis {

// an image to encode, and its embeddings when done
struct Task {
    vector<uint8_t> rgb;   // h x w x 3
    int h = 0, w = 0;
    vector<float> emb;   // (h / 32) x (w / 32) rows of the text model's width (nout)
    int nout = 0;
    atomic<int> state{ 0 };   // 0 waiting, 1 done
};

struct Encoder {
    static constexpr int PATCH = 16;   // patch side
    static constexpr int D = 1152;     // width
    static constexpr int HEADS = 16, HD = 72;
    static constexpr int FF = 4304;   // MLP width, padded to FFP (whole 64-row tiles: zero rows and columns)
    static constexpr int FFP = 4352;
    int nout = 2560;                  // the text model's width (the projection's)
    static constexpr int SIDE = 48;   // the position embeddings' grid

    int dev = 0;          // its GPU
    int max_tok = 1024;   // the largest image, in output tokens (sizes the workspace)
    int nl = 0;           // layers
    float eps = 1e-6f;    // LayerNorm epsilon
    fbr::Model m;

    struct Layer {
        void *qkv, *o, *up, *down;   // f16 [N][K] (bf16 in the file)
        float *qkv_b, *o_b, *up_b, *down_b;
        float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    };

    vector<Layer> L;
    void* pe;   // the patch embedding's two temporal kernels summed: [D][hi 768 | lo 768] f16
    float* pe_b;
    float* pos;               // the position embeddings, SIDE x SIDE rows
    float *post_w, *post_b;   // the last LayerNorm
    void *mm0, *mm2;          // the merger: 4 patches -> GELU MLP -> nout (f16)
    float *mm0_b, *mm2_b;

    // workspace for max_tok tokens (4 patches each); f16 but for the residual X and the output Y
    uint8_t* img;   // the image
    void* pt;       // patch rows (2 x 768)
    float* X;       // the residual (D)
    void *Hn, *A;   // a normed copy, the attention output (D)
    void* QKV;      // 3 D
    void* U;        // FFP
    void* M1;       // the merger's hidden rows (4 D)
    float* Y;       // its output (nout)

    // a request's image: nx x ny tokens of 2 x 2 patches of a w x h image
    bool valid(int nx, int ny, int w, int h) const { return nx * ny <= max_tok && w == nx * 32 && h == ny * 32; }

    bool load(const string& manifest, bool direct) {
        if (!m.load(manifest, false, direct))
            return false;

        nl = (int)m.hpi("clip.vision.block_count");
        eps = (float)m.hpf("clip.vision.attention.layer_norm_epsilon");
        nout = (int)m.hpi("clip.vision.projection_dim");
        return true;
    }

    // every buffer from dv(bytes, label)
    template <class F> void buffers(F dv) {
        auto f = [&](size_t n, const char* l) { return (float*)dv(n * 4, l); };
        auto h = [&](size_t n, const char* l) { return (void*)dv(n * 2, l); };
        L.resize(nl);
        for (Layer& y : L) {
            y.qkv = h((size_t)3 * D * D, "vision weights");
            y.o = h((size_t)D * D, "vision weights");
            y.up = h((size_t)FFP * D, "vision weights");
            y.down = h((size_t)D * FFP, "vision weights");
            y.qkv_b = f(3 * D, "vision weights");
            y.o_b = f(D, "vision weights");
            y.up_b = f(FFP, "vision weights");
            y.down_b = f(D, "vision weights");
            y.ln1_w = f(D, "vision weights");
            y.ln1_b = f(D, "vision weights");
            y.ln2_w = f(D, "vision weights");
            y.ln2_b = f(D, "vision weights");
        }

        pe = h((size_t)D * 1536, "vision weights");
        pe_b = f(D, "vision weights");
        pos = f((size_t)SIDE * SIDE * D, "vision weights");
        post_w = f(D, "vision weights");
        post_b = f(D, "vision weights");
        mm0 = h((size_t)16 * D * D, "vision weights");
        mm0_b = f(4 * D, "vision weights");
        mm2 = h((size_t)nout * 4 * D, "vision weights");
        mm2_b = f(nout, "vision weights");
        const size_t n = (size_t)max_tok * 4;
        img = (uint8_t*)dv(n * PATCH * PATCH * 3, "vision workspace");
        pt = h(n * 1536, "vision workspace");
        X = f(n * D, "vision workspace");
        Hn = h(n * D, "vision workspace");
        A = h(n * D, "vision workspace");
        QKV = h(n * 3 * D, "vision workspace");
        U = h(n * FFP, "vision workspace");
        M1 = h((size_t)max_tok * 4 * D, "vision workspace");
        Y = f((size_t)max_tok * nout, "vision workspace");
    }

    // what buffers() takes (each allocation rounded to 256 bytes), and 1 MiB
    size_t bytes() {
        size_t n = 0;
        buffers([&](size_t c, const char*) {
            n += (c + 255) / 256 * 256;
            return (uint8_t*)nullptr;
        });

        return n + (1u << 20);
    }

    // the q and k rows of each head as (0, 36, 1, 37, ..): each rotary pair in adjacent columns of the q / k / v GEMM, which
    // turns them in its epilogue (q . k is the same in any order of the dims both share; v keeps its order)
    static void pair_rows(vector<uint8_t>& v, size_t row) {
        vector<uint8_t> head(HD * row);
        for (int base = 0; base < 2 * D; base += HD) {
            memcpy(head.data(), v.data() + (size_t)base * row, head.size());
            for (int i = 0; i < HD; i++)
                memcpy(v.data() + (size_t)(base + i) * row, head.data() + ((i % 2 ? HD / 2 : 0) + i / 2) * row, row);
        }
    }

    // a tensor's bytes into host memory
    vector<uint8_t> read(const string& name, size_t padded = 0) {
        const fbr::Tensor& t = m.get(name);
        vector<uint8_t> b(std::max(t.size, padded));
        if (!t.read(0, t.size, b.data())) {
            fprintf(stderr, "cannot read %s\n", t.path.c_str());
            exit(1);
        }

        return b;
    }

    // the buffers from space sp, the weights into them (the bf16 matrices as f16, the MLP padded with zeros)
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
            vector<uint8_t> qkv(read(b + "attn_qkv.weight")), qkv_b(read(b + "attn_qkv.bias"));
            pair_rows(qkv, D * 2);
            pair_rows(qkv_b, 4);
            up(y.qkv, qkv);
            up(y.qkv_b, qkv_b);
            up(y.o, read(b + "attn_out.weight"));
            up(y.o_b, read(b + "attn_out.bias"));
            up(y.ln1_w, read(b + "ln1.weight"));
            up(y.ln1_b, read(b + "ln1.bias"));
            up(y.ln2_w, read(b + "ln2.weight"));
            up(y.ln2_b, read(b + "ln2.bias"));
            up(y.down_b, read(b + "ffn_down.bias"));
            up(y.up, read(b + "ffn_up.weight", (size_t)FFP * D * 2));   // padded rows stay zero
            up(y.up_b, read(b + "ffn_up.bias", (size_t)FFP * 4));
            auto w = read(b + "ffn_down.weight");
            CK(cudaMemset(y.down, 0, (size_t)D * FFP * 2));
            CK(cudaMemcpy2D(y.down, FFP * 2, w.data(), FF * 2, FF * 2, D, cudaMemcpyHostToDevice));
            op_f16_from_bf16(y.qkv, (size_t)3 * D * D, 0);
            op_f16_from_bf16(y.o, (size_t)D * D, 0);
            op_f16_from_bf16(y.up, (size_t)FFP * D, 0);
            op_f16_from_bf16(y.down, (size_t)D * FFP, 0);
        }

        {   // the two temporal kernels of the patch embedding see the same frame: their sum, split into f16 hi + lo
            const vector<uint8_t> w0(read("v.patch_embd.weight")), w1(read("v.patch_embd.weight.1"));
            const float *a = (const float*)w0.data(), *b = (const float*)w1.data();
            vector<uint8_t> hl((size_t)D * 1536 * 2);
            for (size_t i = 0; i < (size_t)D * 768; i++) {
                const float s = a[i] + b[i];
                const uint16_t hh = fbm::f16_from_soft(s);
                const uint16_t ll = fbm::f16_from_soft(s - fbm::f16_soft(hh));
                const size_t r = i / 768, c = i % 768;
                memcpy(&hl[(r * 1536 + c) * 2], &hh, 2);
                memcpy(&hl[(r * 1536 + 768 + c) * 2], &ll, 2);
            }

            up(pe, hl);
        }

        up(pe_b, read("v.patch_embd.bias"));
        up(pos, read("v.position_embd.weight"));
        up(post_w, read("v.post_ln.weight"));
        up(post_b, read("v.post_ln.bias"));
        up(mm0, read("mm.0.weight"));
        up(mm0_b, read("mm.0.bias"));
        up(mm2, read("mm.2.weight"));
        up(mm2_b, read("mm.2.bias"));
        op_f16_from_bf16(mm0, (size_t)16 * D * D, 0);
        op_f16_from_bf16(mm2, (size_t)nout * 4 * D, 0);
        CK(cudaDeviceSynchronize());
    }

    // the image's embeddings into t.emb, on stream st (its copy back waits for the stream)
    void encode(Task& t, cudaStream_t st) {
        const int py = t.h / PATCH, px = t.w / PATCH, n = py * px, T = n / 4;
        CK(cudaMemcpyAsync(img, t.rgb.data(), t.rgb.size(), cudaMemcpyHostToDevice, st));
        op_vis_patches(img, t.h, t.w, pt, st);
        op_hgemm(pt, pe, pe_b, X, n, D, 1536, 0, 0, st);
        op_vis_pos(pos, SIDE, py, px, X, D, st);
        for (Layer& y : L) {   // the biases, GELU and the residual adds in the GEMMs
            op_layernorm(X, Hn, y.ln1_w, y.ln1_b, n, D, eps, st);
            op_hgemm(Hn, y.qkv, y.qkv_b, QKV, n, 3 * D, D, 4, px, st);   // and the rotary embedding
            op_vis_attn(QKV, A, n, HEADS, HD, st);
            op_hgemm(A, y.o, y.o_b, X, n, D, D, 1, 0, st);
            op_layernorm(X, Hn, y.ln2_w, y.ln2_b, n, D, eps, st);
            op_hgemm(Hn, y.up, y.up_b, U, n, FFP, D, 3, 0, st);
            op_hgemm(U, y.down, y.down_b, X, n, D, FFP, 1, 0, st);
        }

        op_layernorm(X, Hn, post_w, post_b, n, D, eps, st);
        op_hgemm(Hn, mm0, mm0_b, M1, T, 4 * D, 4 * D, 3, 0, st);   // 4 patches in merge order make one row of 4 D
        op_hgemm(M1, mm2, mm2_b, Y, T, nout, 4 * D, 0, 0, st);
        t.nout = nout;
        t.emb.resize((size_t)T * nout);
        CK(cudaMemcpyAsync(t.emb.data(), Y, t.emb.size() * 4, cudaMemcpyDeviceToHost, st));
        CK(cudaStreamSynchronize(st));
    }
};

}   // namespace vis
