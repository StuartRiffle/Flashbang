#pragma once
// GLM 5.3 Flash (GLM, llama.cpp's glm5-next): 320B MoE, 18B active a token, a 1M context. Its shape is compile time:
// rt/glm.h sizes its buffers and kernels from it.
#include "info.h"

namespace glm {

constexpr int D = 4096;               // width of one residual copy
constexpr int NB = 4;                 // residual copies (hyper-connections)
constexpr int DR = D * NB;            // the residual, floats per token
constexpr int NL = 45;                // layers
constexpr int NDENSE = 3;             // the first layers' FFN is dense, the others' routed
constexpr int NE = 288;               // routed experts
constexpr int TOPK = 8;               // experts per token
constexpr int FF = 2048;              // FFN width of an expert (and of the shared expert)
constexpr int DFF = 12288;            // FFN width of a dense layer
constexpr int KH = 64, KD = 128;      // KDA heads, head size (q, k and v alike)
constexpr int KQ = KH * KD;           // KDA q (k, v) width
constexpr int AH = 64;                // MLA heads, over one shared latent (K = V)
constexpr int AQ = 256;               // a head's q (and output) size before absorption, no rotary dims
constexpr int AD = 512;               // latent size
constexpr int QR = 1536;              // q low rank
constexpr int IH = 32, ID = 128;      // indexer heads, head size
constexpr int POOL = 4;               // positions a pooled index key
constexpr int ITOP = 512;             // pools a query keeps (2048 positions)
constexpr int NV = 154880;            // vocabulary
constexpr int MIX = (2 + NB) * NB;    // hyper-connection coefficients a sublayer: pre, post, comb
constexpr bool is_attn(int l) { return l % 4 == 3; }   // MLA layers; the others KDA
constexpr int attn_before(int l) { return l / 4; }   // MLA layers below l
constexpr int kda_before(int l) { return l - attn_before(l); }
constexpr int NATT = attn_before(NL), NKDA = NL - NATT;

}   // namespace glm

inline constexpr ModelInfo glm53_flash = {
    .id = "glm",
    .name = "GLM 5.3 Flash",
    .stem = "GLM-5.3-Flash",
    .arch = Arch::GLM,
    .shape = { glm::D, glm::NL, glm::FF, glm::KH, glm::AH, 1, glm::NV },
    .image_pad = 154854,
};
