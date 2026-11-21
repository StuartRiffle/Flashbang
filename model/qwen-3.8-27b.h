#pragma once
// Qwen3.8 27B: dense GDN / attention hybrid with its own nextn (MTP) layer
#include "info.h"

inline constexpr ModelInfo qwen38_27b = {
    .id = "27b",
    .name = "Qwen3.8 27B",
    .stem = "Qwen-3.8-27B",
    .arch = Arch::DENSE,
    .shape = {
        .width = 5120,
        .layers = 64,
        .ffn = 17408,
        .gdn_v_heads = 48,
        .attn_heads = 24,
        .attn_kv_heads = 4,
        .vocab = 248320,
    },
    .image_pad = 248056,
};
