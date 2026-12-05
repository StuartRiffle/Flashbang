# A DFlash2 drafter (RadixArk's DFlash2DraftModel safetensors and config.json) as a GGUF for a package's "dflash"
# group: the tensors renamed under "dflash.", q | k | v and gate | up joined into one matrix each (rows in that order),
# matrices as BF16 (--quant q8_0: Q8_0 but the selector's codebooks, whose rows the engine reads as BF16), the norms and
# the convolutions' base kernels as F32, unchanged otherwise. The config becomes dflash2.* metadata; target_layers are
# the target layers whose mixer reads are tapped (the config's ids + 1).
#   python -I tool/dflash_pack.py --src <folder with model.safetensors and config.json> --out <dflash.gguf> [--quant q8_0]
import argparse, json, struct
from pathlib import Path
import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType, quants

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--quant", choices=["bf16", "q8_0"], default="bf16")
a = ap.parse_args()
src = Path(a.src)
cfg = json.loads((src / "config.json").read_text())
dc = cfg["dflash_config"]
if cfg["architectures"] != ["DFlash2DraftModel"] or dc["attention_mode"] != "gqa" or cfg.get("use_gemma_norm"):
    raise SystemExit("not a DFlash2 GQA drafter")

f = open(src / "model.safetensors", "rb")
n = struct.unpack("<Q", f.read(8))[0]
head = json.loads(f.read(n))
head.pop("__metadata__", None)
base = 8 + n


def raw(name):   # a BF16 tensor's bits (uint16)
    t = head.pop(name)
    if t["dtype"] != "BF16":
        raise SystemExit(f"{name}: {t['dtype']}, not BF16")
    b0, b1 = t["data_offsets"]
    f.seek(base + b0)
    return np.frombuffer(f.read(b1 - b0), np.uint16).reshape(t["shape"])


def f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


NL, D = cfg["num_hidden_layers"], cfg["hidden_size"]
wr = GGUFWriter(a.out, "dflash2")
wr.add_string("dflash2.source", "RadixArk/Qwen4-35B-A3B-Dflash2 model.safetensors (DFlash2DraftModel, BF16)")
wr.add_uint32("dflash2.layers", NL)
wr.add_uint32("dflash2.width", D)
wr.add_uint32("dflash2.ffn", cfg["intermediate_size"])
wr.add_uint32("dflash2.heads", cfg["num_attention_heads"])
wr.add_uint32("dflash2.kv_heads", cfg["num_key_value_heads"])
wr.add_uint32("dflash2.head_dim", cfg["head_dim"])
wr.add_uint32("dflash2.window", cfg["sliding_window"])
wr.add_uint32("dflash2.block_size", dc["block_size"])
wr.add_uint32("dflash2.mask_token_id", dc["mask_token_id"])
wr.add_uint32("dflash2.conv_kernel", dc["conv_kernel_size"])
wr.add_uint32("dflash2.conv_group", dc["conv_group_size"])
wr.add_uint32("dflash2.selector_rank", dc["selector_rank"])
wr.add_uint32("dflash2.selector_top_k", dc["selector_top_k"])
wr.add_uint32("dflash2.vocab", cfg["vocab_size"])
wr.add_float32("dflash2.rope_theta", float(cfg["rope_theta"]))
wr.add_float32("dflash2.rms_eps", float(cfg["rms_norm_eps"]))
wr.add_array("dflash2.target_layers", [i + 1 for i in dc["target_layer_ids"]])


def mat(name, bits, keep=False):   # keep: BF16 whatever --quant says
    if a.quant == "q8_0" and not keep:
        q = quants.quantize(f32(bits), GGMLQuantizationType.Q8_0)
        wr.add_tensor("dflash." + name, q, raw_shape=q.shape, raw_dtype=GGMLQuantizationType.Q8_0)
        print(f"{name:40s} {str(list(bits.shape)):18s} q8_0", flush=True)
        return
    wr.add_tensor("dflash." + name, bits, raw_shape=bits.shape, raw_dtype=GGMLQuantizationType.BF16)
    print(f"{name:40s} {str(list(bits.shape)):18s} bf16", flush=True)


def vec(name, bits):
    wr.add_tensor("dflash." + name, f32(bits))
    print(f"{name:40s} {str(list(bits.shape)):18s} f32", flush=True)


mat("fc.weight", raw("fc.weight"))
vec("hidden_norm.weight", raw("hidden_norm.weight"))
for l in range(NL):
    p, o = f"layers.{l}.", f"blk.{l}."
    vec(o + "attn_norm.weight", raw(p + "input_layernorm.weight"))
    mat(o + "attn_qkv.weight", np.concatenate([raw(p + "self_attn.q_proj.weight"), raw(p + "self_attn.k_proj.weight"),
                                               raw(p + "self_attn.v_proj.weight")]))
    vec(o + "attn_q_norm.weight", raw(p + "self_attn.q_norm.weight"))
    vec(o + "attn_k_norm.weight", raw(p + "self_attn.k_norm.weight"))
    mat(o + "attn_output.weight", raw(p + "self_attn.o_proj.weight"))
    vec(o + "attn_conv_base", raw(p + "attention_conv.base_kernel"))   # [side][tap][channel]
    mat(o + "attn_conv_proj.weight", raw(p + "attention_conv.kernel_projection.weight"))   # rows [side][tap][group]
    vec(o + "ffn_norm.weight", raw(p + "post_attention_layernorm.weight"))
    mat(o + "ffn_gate_up.weight", np.concatenate([raw(p + "mlp.gate_proj.weight"), raw(p + "mlp.up_proj.weight")]))
    mat(o + "ffn_down.weight", raw(p + "mlp.down_proj.weight"))
    vec(o + "ffn_conv_base", raw(p + "mlp_conv.base_kernel"))
    mat(o + "ffn_conv_proj.weight", raw(p + "mlp_conv.kernel_projection.weight"))
vec("output_norm.weight", raw("norm.weight"))
mat("selector_hidden.weight", raw("candidate_selector.hidden_projection.weight"))
mat("selector_prev.weight", raw("candidate_selector.predecessor_codebook"), True)
mat("selector_next.weight", raw("candidate_selector.successor_codebook"), True)
if head:
    raise SystemExit(f"unused tensors: {sorted(head)}")

wr.write_header_to_file()
wr.write_kv_data_to_file()
wr.write_tensors_to_file()
wr.close()
print("wrote", a.out)
