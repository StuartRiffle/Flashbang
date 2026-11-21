#pragma once
// Qwen3.5 9B: dense GDN / attention hybrid with a nextn (MTP) layer (Unsloth's MTP export)
#include "info.h"

inline constexpr ModelInfo qwen35_9b = {
    .id = "9b",
    .name = "Qwen3.5 9B",
    .stem = "Qwen-3.5-9B",
    .arch = Arch::DENSE,
    .shape = {
        .width = 4096,
        .layers = 32,
        .ffn = 12288,
        .gdn_v_heads = 32,
        .attn_heads = 16,
        .attn_kv_heads = 4,
        .vocab = 248320,
    },
    .image_pad = 248056,
};
