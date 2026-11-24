# A plain numpy reference of DeepSeek V4.1 Flash's forward pass (rt/dsf.h; DeepSeek's inference/model.py without its
# fp8 / fp4 activation rounding, as llama.cpp and the engine), over the GGUF shards, for short prompts: every query sees
# its whole window and every visible latent (no indexer selection below 512 latents). Slow: the routed experts are
# dequantized per layer.
#   python -I tool/dsf_ref.py <gguf folder> --ids 0,1234,... | --text "..." [--tokenizer tokenizer.json] [--dump out.npz]
# prints the argmax and the top logits of the last position, and with --dump each layer's residual for the engine's
# FB_DSF_DUMP comparison (rt/dsf.h)
import argparse, math
from pathlib import Path
import numpy as np
from gguf import GGUFReader
from gguf import quants

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--ids")
ap.add_argument("--text")
ap.add_argument("--tokenizer")
ap.add_argument("--dump")
ap.add_argument("--layers", type=int, default=40)
a = ap.parse_args()

T = {}   # name -> tensor
meta = {}
for p in sorted(Path(a.folder).glob("*.gguf")):
    if "mmproj" in p.name or "dspark" in p.name:
        continue
    r = GGUFReader(p)
    for k, f in r.fields.items():
        if k.startswith("deepseek41.") or k.startswith("split."):
            meta[k] = f.contents()
    for t in r.tensors:
        T[t.name] = t


def W(name):   # a whole tensor as f32, numpy shape (.., ne1, ne0)
    t = T[name]
    return quants.dequantize(t.data, t.tensor_type).reshape(list(reversed([int(n) for n in t.shape]))).astype(np.float32)


def rows(name, idx):   # rows of a 2-D table, or expert slices of a 3-D one (first axis)
    t = T[name]
    return quants.dequantize(np.asarray(t.data[idx]), t.tensor_type).astype(np.float32)


def rms(x, w=None, eps=1e-20):
    y = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + eps).astype(np.float32)
    return y * w if w is not None else y


def sig(x):
    return 1 / (1 + np.exp(-x))


eps = float(meta["deepseek41.attention.layer_norm_rms_epsilon"])
heps = float(meta["deepseek41.hyper_connection.epsilon"])
iters = int(meta["deepseek41.hyper_connection.sinkhorn_iterations"])
ratios = [int(v) for v in meta["deepseek41.attention.compress_ratios"]]
kvs = [int(v) for v in meta["deepseek41.attention.kv_source_layers"]]
NL, D, NB, AH, AD, RD, WIN = 40, 5120, 4, 64, 512, 64, 128


def freqs(base, yarn):
    f = 1.0 / base ** (np.arange(0, RD, 2) / RD)
    if yarn:
        orig, factor = 65536, 16
        dim = lambda r: RD * math.log(orig / (r * 2 * math.pi)) / (2 * math.log(base))
        lo, hi = max(math.floor(dim(32)), 0), min(math.ceil(dim(1)), RD - 1)
        ramp = np.clip((np.arange(RD // 2) - lo) / max(hi - lo, 1e-3), 0, 1)
        f = f / factor * ramp + f * (1 - ramp)
    return f.astype(np.float32)


FR = [freqs(float(meta["deepseek41.rope.freq_base"]), False), freqs(float(meta["deepseek41.attention.compress_rope_freq_base"]), True)]


def rope(x, pos, fr, inv=False):   # the last 64 dims, interleaved pairs; x [.., n, hd], pos [n]
    x = x.copy()
    ang = np.outer(pos, fr).astype(np.float32)   # [n, 32]
    c, s = np.cos(ang), np.sin(ang) * (-1 if inv else 1)
    shape = [1] * (x.ndim - 2) + [len(pos), 32]
    c, s = c.reshape(shape), s.reshape(shape)
    a, b = x[..., -RD::2].copy(), x[..., -RD + 1::2].copy()
    x[..., -RD::2] = a * c - b * s
    x[..., -RD + 1::2] = a * s + b * c
    return x


def hc_mix(R, l, which):   # R [n, 4, D] -> pre [n, 4], post [n, 4], comb [n, 4, 4]
    fn, base, sc = W(f"blk.{l}.hc_{which}_fn.weight"), W(f"blk.{l}.hc_{which}_base.weight"), W(f"blk.{l}.hc_{which}_scale.weight")
    flat = R.reshape(len(R), -1)
    m = flat @ fn.T / np.sqrt(np.mean(flat.astype(np.float64) ** 2, -1, keepdims=True) + eps).astype(np.float32)
    pre = sig(m[:, :4] * sc[0] + base[:4]) + heps
    post = 2 * sig(m[:, 4:8] * sc[1] + base[4:8])
    c = (m[:, 8:] * sc[2] + base[8:]).reshape(-1, 4, 4)
    c = np.exp(c - c.max(-1, keepdims=True))
    c = c / c.sum(-1, keepdims=True) + heps
    c = c / (c.sum(-2, keepdims=True) + heps)
    for _ in range(iters - 1):
        c = c / (c.sum(-1, keepdims=True) + heps)
        c = c / (c.sum(-2, keepdims=True) + heps)
    return pre, post, c


def hc_post(y, R, post, comb):
    return post[:, :, None] * y[:, None, :] + np.einsum("njk,njd->nkd", comb, R)


ids = [int(v) for v in a.ids.split(",")] if a.ids else None
if ids is None:
    from tokenizers import Tokenizer
    ids = Tokenizer.from_file(a.tokenizer).encode(a.text, add_special_tokens=False).ids
n = len(ids)
pos = np.arange(n)
print("tokens", n, ids[:16])

# Engram hash ids (rt/dsf.h ngram_rows)
tmap = np.array(meta["deepseek41.engram.token_map"], np.int64)
mult = np.array(meta["deepseek41.ple.layer_multipliers"], np.uint64)
offs = np.array(meta["deepseek41.ple.head_offsets"], np.uint64)
vs = np.array(meta["deepseek41.ple.head_vocab_sizes"], np.uint64)
pad = int(tmap[int(meta["deepseek41.engram.pad_token_id"])])
elayers = [int(v) for v in meta["deepseek41.ple.layers"]]


def engram_rows(e):
    out = np.zeros((n, 24), np.int64)
    for i in range(n):
        tk, blocked = [], False
        for s in range(4):
            blocked = blocked or i - s < 0
            tk.append(pad if blocked else int(tmap[ids[i - s]]))
        roll = np.uint64(tk[0]) * mult[e * 4]
        for o in range(1, 4):
            roll ^= np.uint64(tk[o]) * mult[e * 4 + o]
            for h in range(8):
                c = (o - 1) * 8 + h
                out[i, c] = int(roll % vs[e * 24 + c] + offs[e * 24 + c])
    return out


emb = rows("token_embd.weight", np.array(ids))
R = np.repeat(emb[:, None, :], NB, 1)
P = np.zeros((n, NB), np.float32)
P[:, 0] = 1
lat = {}   # kv source layer -> its latents [j, 512] (rotated)
dump = {}
for l in range(a.layers):
    b = f"blk.{l}."
    if l in elayers:
        e = elayers.index(l)
        er = rows("per_layer_token_embd.weight", engram_rows(e).reshape(-1)).reshape(n, -1)
        kv = er @ W(b + "engram_kv.weight").T
        key, val = kv[:, :NB * D].reshape(n, NB, D), kv[:, NB * D:]
        g = W(b + "engram_gate.weight")   # [4, D]
        dot = (rms(R) * rms(key) * g[None]).sum(-1) / np.sqrt(D)
        gate = sig(np.sign(dot + (dot == 0)) * np.sqrt(np.maximum(np.abs(dot), 1e-6)))
        R = R + gate[:, :, None] * val[:, None, :]

    # attention
    pre_a, post_a, comb_a = hc_mix(R, l, "attn")
    x = rms((P[:, :, None] * R).sum(1), W(b + "attn_norm.weight"), eps)
    r, fr = ratios[l], FR[1 if ratios[l] else 0]
    qr = rms(x @ W(b + "attn_q_a.weight").T, W(b + "attn_q_a_norm.weight"), eps)
    q = rope((qr @ W(b + "attn_q_b.weight").T).reshape(n, AH, AD).transpose(1, 0, 2), pos, fr)   # [h, n, d]
    kvw = rope(rms(x @ W(b + "attn_kv.weight").T, W(b + "attn_kv_a_norm.weight"), eps), pos, fr)  # [n, d]
    if r and l in kvs:
        ckv = x @ W(b + "attn_compressor_kv.weight").T
        cn = W(b + "attn_compressor_norm.weight")
        if r == 2:
            cg = x @ W(b + "attn_compressor_gate.weight").T
            m = n // 2
            k2, s2 = ckv[:2 * m].reshape(m, 2, AD), cg[:2 * m].reshape(m, 2, AD)
            w2 = np.exp(s2 - s2.max(1, keepdims=True))
            c = (k2 * w2 / w2.sum(1, keepdims=True)).sum(1)
        else:
            c = ckv
        lat[l] = rope(rms(c, cn, eps), np.arange(len(c)) * r, fr)
    sink = W(b + "attn_sinks.weight")
    o = np.zeros((AH, n, AD), np.float32)
    src = None
    if r:
        src = max(s for s in kvs if s <= l)
    for i in range(n):
        keys = kvw[max(0, i - WIN + 1):i + 1]
        if r:
            keys = np.concatenate([keys, lat[src][:(i + 1) // r]])
        sc = q[:, i, :] @ keys.T / np.sqrt(AD)   # [h, k]
        mx = sc.max(-1, keepdims=True)
        p = np.exp(sc - mx)
        o[:, i] = (p @ keys) / (p.sum(-1, keepdims=True) + np.exp(sink[:, None] - mx))
    o = rope(o, pos, fr, inv=True).transpose(1, 0, 2).reshape(n, 8, 8 * AD)   # [n, g, 4096]
    oa = W(b + "attn_output_a.weight").reshape(8, 1024, 8 * AD)
    y = np.einsum("ngk,grk->ngr", o, oa).reshape(n, -1) @ W(b + "attn_output_b.weight").T
    R = hc_post(y, R, post_a, comb_a)

    # MoE
    P, post_f, comb_f = hc_mix(R, l, "ffn")
    xf = rms((pre_a[:, :, None] * R).sum(1), W(b + "ffn_norm.weight"), eps)
    lg = xf @ W(b + "ffn_gate_inp.weight").T
    s = np.sqrt(np.logaddexp(0, lg))
    sel = np.argsort(-(s + W(b + "exp_probs_b.bias")), -1, kind="stable")[:, :6]
    wt = np.take_along_axis(s, sel, -1)
    wt = wt / (wt.sum(-1, keepdims=True) + 1e-20) * 1.5
    yf = np.zeros((n, D), np.float32)
    for ex in np.unique(sel):
        tok, k = np.nonzero(sel == ex)
        g, u, dn = rows(b + "ffn_gate_exps.weight", ex), rows(b + "ffn_up_exps.weight", ex), rows(b + "ffn_down_exps.weight", ex)
        hx = xf[tok]
        gg, uu = np.minimum(hx @ g.T, 10), np.clip(hx @ u.T, -10, 10)
        yf[tok] += wt[tok, k, None] * ((gg * sig(gg) * uu) @ dn.T)
    gg = np.minimum(xf @ W(b + "ffn_gate_shexp.weight").T, 10)
    uu = np.clip(xf @ W(b + "ffn_up_shexp.weight").T, -10, 10)
    yf += (gg * sig(gg) * uu) @ W(b + "ffn_down_shexp.weight").T
    R = hc_post(yf, R, post_f, comb_f)
    dump[f"R{l}"] = R
    print(f"layer {l}: |R| {np.sqrt((R ** 2).mean()):.4f}  R[-1,0,:4] {R[-1, 0, :4]}", flush=True)

h = rms((P[:, :, None] * R).sum(1), W("output_norm.weight"), eps)
logits = h[-1] @ W("output.weight").T
top = np.argsort(-logits)[:8]
print("argmax", int(top[0]), "top", [(int(t), round(float(logits[t]), 3)) for t in top])
if a.dump:
    np.savez(a.dump, logits=logits, **dump)
