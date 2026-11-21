# The MTP draft layer as a GGUF, from the checkpoint's 31 BF16 `mtp.*` tensors (listed in
# mtp-manifest.json). The routed experts are quantized to IQ4_NL (32-value blocks, per-block scale search as in
# ggml's quantize_row_iq4_nl, weights x^2), keeping the fused layout: gate_up_proj [512, 1280, 2560] (gate rows
# 0..639, up rows 640..1279), down_proj [512, 2560, 640]. Matrices stay BF16. The 1-D norm weights are written as F32
# with the "+1" of zero-centered RMSNorm applied, like the main model's export.
#   python tool/mtp_pack.py --src <folder with mtp-manifest.json and the tensors> --out <mtp.gguf>   (tool/model_zip.py runs it)
import argparse, json, time
from pathlib import Path
import numpy as np
from gguf import GGUFWriter, GGMLQuantizationType

KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], np.float32)
MID = (KV[1:] + KV[:-1]) / 2


def iq4_nl(x):
    """rows of float32 (K % 32 == 0) -> IQ4_NL bytes, 18 per 32 values"""
    b = x.reshape(-1, 32).astype(np.float32)
    w = b * b + 1e-12
    amx = np.abs(b).max(1)
    mx = np.take_along_axis(b, np.abs(b).argmax(1)[:, None], 1)[:, 0]   # the value with the largest magnitude
    mx = np.where(amx > 0, mx, 1.0)
    best = np.full(len(b), -1.0, np.float32)
    d = np.zeros(len(b), np.float32)
    L = np.zeros(b.shape, np.int64)
    for t in range(-7, 8):   # inverse scales around the one that maps the largest value onto the codebook's end
        idx = np.searchsorted(MID, b * ((t + KV[0]) / mx)[:, None])
        q = KV[idx]
        sqx, sq2 = (w * q * b).sum(1), (w * q * q).sum(1)
        score = np.where(sq2 > 0, sqx * sqx / np.maximum(sq2, 1e-30), -1.0)
        m = score > best
        best = np.where(m, score, best)
        d = np.where(m, sqx / np.maximum(sq2, 1e-30), d)
        L[m] = idx[m]
    out = np.empty((len(b), 18), np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = (L[:, :16] | (L[:, 16:] << 4)).astype(np.uint8)
    rel = np.sqrt(((d[:, None] * KV[L] - b) ** 2).sum() / max((b * b).sum(), 1e-30))
    return out, rel


ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
src = Path(a.src)
man = json.loads((src / "mtp-manifest.json").read_text())
wr = GGUFWriter(a.out, "qwen4exp-mtp")
wr.add_string("flashbang.mtp.source", "Qwen3.8-Flash-Next BF16 checkpoint, mtp.* tensors (Strata-data/mtp/tensors)")
wr.add_string("flashbang.mtp.expert_format", "iq4_nl")
wr.add_string("flashbang.mtp.gate_up_layout", "gate rows 0..639, up rows 640..1279")
wr.add_bool("flashbang.mtp.norms_plus_one", True)
for t in man:
    name, shape = t["name"], t["shape"]
    raw = np.fromfile(src / t["file"].replace("\\", "/"), np.uint16).reshape(shape)
    f32 = (raw.astype(np.uint32) << 16).view(np.float32)
    t0 = time.time()
    if len(shape) == 1:
        wr.add_tensor(name, f32 + 1.0)
        kind = "f32 (+1)"
    elif "experts." in name:
        parts, err = [], []
        for e in range(shape[0]):
            q, rel = iq4_nl(f32[e])
            parts.append(q)
            err.append(rel)
        wr.add_tensor(name, np.concatenate(parts).reshape(shape[0], shape[1], shape[2] // 32 * 18), raw_dtype=GGMLQuantizationType.IQ4_NL)   # a byte shape
        kind = f"iq4_nl, relative rms error {np.mean(err):.4f}"
    else:
        wr.add_tensor(name, raw, raw_shape=shape, raw_dtype=GGMLQuantizationType.BF16)
        kind = "bf16"
    print(f"{name:66s} {str(shape):18s} {kind}  ({time.time() - t0:.1f} s)", flush=True)
wr.write_header_to_file()
wr.write_kv_data_to_file()
wr.write_tensors_to_file()
wr.close()
print("wrote", a.out)
