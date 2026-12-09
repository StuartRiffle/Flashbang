# A DSpark drafter of Inkling 2 Mini (a checkpoint with the tensors of its mtp.safetensors: the original, or a retrained
# one) as a GGUF to compare with the packages' (TUNING.md; a copy of a package takes it through `tool/model_zip.py
# --update-mtp` with the recipe's "mtp" naming it), laid out as a llama.cpp GGUF of the original (--like: its metadata, tensor
# order and types; Q8_0 through gguf-py as llama.cpp's converter) and converted as llama.cpp's Inkling2DSparkModel does:
# fuse_weight's softmax rows as the layers' ctx_mix and the Markov head's (the original's as the llama.cpp GGUF has them
# but a few within an ulp, the rest of it bit for bit), mask_embed once for each of the block's 7 masks,
# markov_w1 over the tokenizer's rows, markov_w2 = unembed @ hidden_out and its bias unembed @ hidden_out.bias (fp64, the
# target's unembed over the tokenizer's rows), the target's embed_norm as token_embd_norm.
#   python -I tool/dspark_pack.py --src <checkpoint.safetensors> --target <folder with target-manifest.json> --like <gguf>
#       --out <gguf> [--source <where it is from>]
# the target folder: the target's model.llm.unembed.weight and model.llm.embed_norm.weight as raw BF16 (their byte ranges of its
# safetensors shards) and target-manifest.json, a list of their name, file and shape
import argparse, json, struct
from pathlib import Path
import numpy as np
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, GGUFValueType, quants

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--target", required=True)
ap.add_argument("--like", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--source", default="thinkingmachines/Inkling-2-Mini mtp.safetensors (DSpark, BF16)")
a = ap.parse_args()

f = open(a.src, "rb")
n = struct.unpack("<Q", f.read(8))[0]
head = json.loads(f.read(n))
head.pop("__metadata__", None)


def ck(name):   # a checkpoint tensor as f32
    t = head.pop(name)
    if t["dtype"] != "BF16":
        raise SystemExit(f"{name}: {t['dtype']}, not BF16")
    b0, b1 = t["data_offsets"]
    f.seek(8 + n + b0)
    return (np.frombuffer(f.read(b1 - b0), np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])


tdir = Path(a.target)
target = {t["name"]: t for t in json.loads((tdir / "target-manifest.json").read_text())}


def tg(name):   # a target tensor (BF16) as f32
    t = target[name]
    return (np.fromfile(tdir / t["file"], np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(t["shape"])


like = GGUFReader(a.like)
NV = int(next(t for t in like.tensors if t.name.endswith("markov_w1.weight")).shape[1])   # the tokenizer's rows
NB = int(like.fields["dflash.block_count"].contents())
BS = int(like.fields["dflash.block_size"].contents())

LAYER = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
         "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm", "attn_k_ctx": "self_attn.k_proj_ctx",
         "attn_v_ctx": "self_attn.v_proj_ctx", "attn_k_ctx_norm": "self_attn.k_norm_ctx", "ctx_norm": "dflare_norm",
         "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj",
         "ffn_down": "mlp.down_proj"}
fuse = ck("fuse_weight")
if fuse.shape[0] != NB + 1:
    raise SystemExit(f"fuse_weight {fuse.shape}: not {NB} layers and the Markov head")
e = np.exp(fuse.astype(np.float64) - fuse.max(1, keepdims=True))   # in f64, rounded once: the same file on any machine
mix = (e / e.sum(1, keepdims=True)).astype(np.float32)             # (llama.cpp's f32 softmax: within an ulp)
unembed = tg("model.llm.unembed.weight")[:NV]
hw, hb = ck("markov_head.hidden_out.weight").astype(np.float64), ck("markov_head.hidden_out.bias").astype(np.float64)
w2 = np.empty((NV, hw.shape[1]), np.float32)
for r in range(0, NV, 4096):
    w2[r:r + 4096] = unembed[r:r + 4096].astype(np.float64) @ hw
b2 = (unembed.astype(np.float64) @ hb).astype(np.float32)


def value(name):   # the GGUF tensor's values as f32, in its shape
    base = name.rsplit(".", 1)[0]
    if name.startswith("blk."):
        i, k = name.split(".")[1:3]
        if k == "ctx_mix":
            return mix[int(i)]
        return ck(f"layers.{i}.{LAYER[k]}.{name.rsplit('.', 1)[1]}")
    return {"token_embd_norm": lambda: tg("model.llm.embed_norm.weight"), "output_norm": lambda: ck("norm.weight"),
            "markov_w1": lambda: ck("markov_head.markov_w1.weight")[:NV], "markov_ctx_norm": lambda: ck("markov_head.dflare_norm.weight"),
            "markov_ctx_mix": lambda: mix[NB], "mask_embd": lambda: np.repeat(ck("mask_embed")[None], BS - 1, 0),
            "markov_w2": lambda: w2 if name.endswith("weight") else b2,
            "joint_proj": lambda: ck("markov_head.rnn_proj." + name.rsplit(".", 1)[1])}[base]()


wr = GGUFWriter(a.out, like.fields["general.architecture"].contents())
for k, fl in like.fields.items():
    if k.startswith("GGUF.") or k == "general.architecture":
        continue
    t = fl.types[0]
    wr.add_key_value(k, fl.contents(), t, fl.types[-1] if t == GGUFValueType.ARRAY else None)
wr.add_string("flashbang.dspark.source", a.source)
for t in like.tensors:
    shape = [int(x) for x in reversed(t.shape)]   # rows first
    v = np.ascontiguousarray(value(t.name), np.float32)
    if list(v.shape) != shape:
        raise SystemExit(f"{t.name}: {list(v.shape)}, the GGUF's {shape}")
    q = t.tensor_type
    wr.add_tensor(t.name, v if q == GGMLQuantizationType.F32 else quants.quantize(v, q), raw_dtype=q)
if head:
    raise SystemExit(f"tensors not converted: {sorted(head)}")
wr.write_header_to_file()
wr.write_kv_data_to_file()
wr.write_tensors_to_file()
wr.close()
print(f"{a.out}: {len(like.tensors)} tensors")
