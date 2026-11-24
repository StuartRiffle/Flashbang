# A plain numpy reference of DeepSeek V4.1 Flash's DSpark drafter (DeepSeek's inference/model.py forward_spec, without
# its fp8 / fp4 activation rounding), over the target rows the engine dumps (FB_DSPARK_DUMP, rt/dsf.h): for every
# position s of a dumped sequence (every --stride-th), the drafter's block at s + 1 .. s + 5 from the window of target
# rows up to s and the token at s + 1, its five drafts (the Markov head's argmax chain) and their confidences; then
# how many of each block's drafts match the sequence's own tokens (greedy: what verification keeps).
#   python -I tool/dspark_ref.py <package> <dump> [--drafter <dflash gguf>] [--prompt-lens 45,52,..] [--stride 4] [--save out.npz]
# --drafter: the drafter's tensors from a GGUF of DSpark (llama.cpp's dflash names) instead of the package's mtp part
import argparse, struct, zipfile
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType as Q, quants

ap = argparse.ArgumentParser()
ap.add_argument("package")
ap.add_argument("dump")
ap.add_argument("--drafter")
ap.add_argument("--prompt-lens", help="each sequence's prompt tokens: drafts from its last prompt position on (default: from 0)")
ap.add_argument("--stride", type=int, default=4)
ap.add_argument("--save")
a = ap.parse_args()

D, NB, AH, AD, RD, WIN, BS, NOISE = 5120, 4, 64, 512, 64, 128, 5, 128799
EXT = {"fp32": "F32", "fp16": "F16"}   # a package entry's type suffix -> its GGML name (else the suffix in capitals)


class Package:   # tensors of a stored ZIP's manifests, read in place
    def __init__(self, path):
        self.path, self.z, self.t, self.hp = path, zipfile.ZipFile(path), {}, {}
        for man in ("manifest.txt", "mtp.manifest.txt"):
            for ln in self.z.read(man).decode("utf-8", "replace").splitlines():
                p = ln.split()
                if p and p[0] == "t":
                    self.t[p[1]] = (Q[EXT.get(p[2], p[2].upper())], [int(v) for v in p[3:-1]], p[-1])
                elif p and p[0] == "hp":
                    self.hp[p[1]] = p[2:]

    def data(self, name):
        qt, ne, ent = self.t[name]
        zi = self.z.getinfo(ent)
        with open(self.path, "rb") as f:
            f.seek(zi.header_offset)
            n, e = struct.unpack("<HH", f.read(30)[26:30])
        bs, ts = quants.GGML_QUANT_SIZES[qt]
        rows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        raw = np.memmap(self.path, np.uint8, "r", zi.header_offset + 30 + n + e, zi.file_size)
        return raw.reshape(rows, ne[0] // bs * ts), qt, ne


class Gguf:   # a dflash GGUF's tensors under the package's mtp. names
    def __init__(self, path):
        self.t = {"mtp." + t.name: t for t in GGUFReader(path).tensors}

    def data(self, name):
        t = self.t[name]
        ne = [int(v) for v in t.shape]
        return np.asarray(t.data).reshape(int(np.prod(ne[1:])) if len(ne) > 1 else 1, -1), t.tensor_type, ne


pkg = Package(a.package)
src = Gguf(a.drafter) if a.drafter else pkg


def W(name, rows=None):   # f32, numpy shape (.., ne1, ne0); rows: those rows of a table, or expert slices
    s = src if name.startswith("mtp.") else pkg
    d, qt, ne = s.data(name)
    if rows is not None and len(ne) == 3:
        d = d.reshape(ne[2], ne[1], -1)[rows]
        return quants.dequantize(np.ascontiguousarray(d).reshape(-1, d.shape[-1]), qt).reshape(ne[1], ne[0]).astype(np.float32)
    if rows is not None:
        d = d[rows]
    return quants.dequantize(np.ascontiguousarray(d), qt).reshape(-1, ne[0]).astype(np.float32).reshape(
        list(reversed(ne)) if rows is None else (-1, ne[0]))


def rms(x, w=None, eps=1e-20):
    y = x / np.sqrt(np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + eps).astype(np.float32)
    return y * w if w is not None else y


def sig(x):
    return 1 / (1 + np.exp(-x))


FR = (1.0 / 10000.0 ** (np.arange(0, RD, 2) / RD)).astype(np.float32)   # a window-only layer's: no YaRN


def rope(x, pos, inv=False):   # the last 64 dims, interleaved pairs; x [.., n, hd], pos [n]
    x = x.copy()
    ang = np.outer(pos, FR).astype(np.float32)
    c, s = np.cos(ang), np.sin(ang) * (-1 if inv else 1)
    shape = [1] * (x.ndim - 2) + [len(pos), 32]
    c, s = c.reshape(shape), s.reshape(shape)
    p, q = x[..., -RD::2].copy(), x[..., -RD + 1::2].copy()
    x[..., -RD::2] = p * c - q * s
    x[..., -RD + 1::2] = p * s + q * c
    return x


heps, iters = 1e-6, 20


def hc_mix(R, b, which):   # as tool/dsf_ref.py's
    fn, base, sc = W(f"{b}hc_{which}_fn.weight"), W(f"{b}hc_{which}_base.weight"), W(f"{b}hc_{which}_scale.weight")
    flat = R.reshape(len(R), -1)
    m = flat @ fn.T / np.sqrt(np.mean(flat.astype(np.float64) ** 2, -1, keepdims=True) + 1e-20).astype(np.float32)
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


# the dump: rows of (position, token, slot, 3 x D); a sequence per slot, a new one where a slot's positions restart
rec = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("slot", "<i4"), ("h", "<f4", (3 * D,))])
rows = np.fromfile(a.dump, rec)
seqs, cur = [], {}
for r in rows:
    s = cur.get(int(r["slot"]))
    if s is None or r["pos"] < s["last"]:
        s = cur[int(r["slot"])] = {"tok": {}, "h": {}, "last": -1}
        seqs.append(s)
    s["tok"][int(r["pos"])], s["h"][int(r["pos"])], s["last"] = int(r["tok"]), r["h"], int(r["pos"])
print(f"{len(rows)} rows, {len(seqs)} sequences: " + ", ".join(str(len(s["tok"])) for s in seqs))

fc, enc = W("mtp.fc.weight"), W("mtp.enc.output_norm.weight")
emb_noise = W("token_embd.weight", np.array([NOISE]))[0]
out, onorm = W("output.weight"), W("mtp.output_norm.weight")
m1, m2, conf = W("mtp.markov_w1.weight"), W("mtp.markov_w2.weight"), W("mtp.conf_proj.weight").reshape(-1)
blocks = [f"mtp.blk.{b}." for b in range(3)]
Wb = [{k: W(b + k + ".weight") for k in ("attn_norm", "ffn_norm", "attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv", "attn_kv_a_norm",
                                         "attn_output_a", "attn_output_b", "attn_sinks", "ffn_gate_inp", "ffn_gate_shexp",
                                         "ffn_up_shexp", "ffn_down_shexp")} | {"bias": W(b + "exp_probs_b.bias")} for b in blocks]

# every sequence's blocks in one batch (each expert read once a block); attention per block over its own window
plen = [int(v) for v in a.prompt_lens.split(",")] if a.prompt_lens else []
S, SQ, toks, mkv = [], [], [], [[] for _ in Wb]
for si, sq in enumerate(seqs):
    L = max(sq["tok"]) + 1
    have = np.array([p in sq["tok"] for p in range(L)])
    tok = np.array([sq["tok"].get(p, -1) for p in range(L)])
    H = np.stack([sq["h"].get(p, np.zeros(3 * D, np.float32)) for p in range(L)])
    mx = rms(H @ fc.T, enc)                                           # main_x [L, D]
    for bi, w in enumerate(Wb):                                       # each block's window latents of main_x [L, 512]
        mkv[bi].append(rope(rms(mx @ w["attn_kv"].T, w["attn_kv_a_norm"]), np.arange(L)))
    start = plen[si] - 1 if si < len(plen) else 0
    for s in range(max(start, 0), L - 1 - BS, a.stride):
        if have[max(0, s - WIN + 1):s + 2 + BS].all():
            S.append(s), SQ.append(si)
    toks.append(tok)
S, SQ = np.array(S), np.array(SQ)
n = len(S) * BS
pos = (S[:, None] + 1 + np.arange(BS)[None]).reshape(-1)              # [n]
x0 = np.repeat(emb_noise[None, None], len(S), 0).repeat(BS, 1)
x0[:, 0] = W("token_embd.weight", np.array([toks[q][s + 1] for q, s in zip(SQ, S)]))
R = np.repeat(x0.reshape(n, 1, D), NB, 1)
P = np.zeros((n, NB), np.float32)
P[:, 0] = 1
for bi, (b, w) in enumerate(zip(blocks, Wb)):
    pre_a, post_a, comb_a = hc_mix(R, b, "attn")
    x = rms((P[:, :, None] * R).sum(1), w["attn_norm"])
    qr = rms(x @ w["attn_q_a"].T, w["attn_q_a_norm"])
    q = rope((qr @ w["attn_q_b"].T).reshape(n, AH, AD).transpose(1, 0, 2), pos)   # [h, n, d]
    kb = rope(rms(x @ w["attn_kv"].T, w["attn_kv_a_norm"]), pos)                  # [n, d]
    o = np.zeros((AH, n, AD), np.float32)
    for j, (q_, s) in enumerate(zip(SQ, S)):
        keys = np.concatenate([mkv[bi][q_][max(0, s - WIN + 1):s + 1], kb[j * BS:(j + 1) * BS]])
        sc = q[:, j * BS:(j + 1) * BS] @ keys.T / np.sqrt(AD)                         # [h, 5, k]
        m = sc.max(-1, keepdims=True)
        p = np.exp(sc - m)
        o[:, j * BS:(j + 1) * BS] = (p @ keys) / (p.sum(-1, keepdims=True) + np.exp(w["attn_sinks"][:, None, None] - m))
    o = rope(o, pos, inv=True).transpose(1, 0, 2).reshape(n, 8, 8 * AD)
    y = np.einsum("ngk,grk->ngr", o, w["attn_output_a"].reshape(8, 1024, 8 * AD)).reshape(n, -1) @ w["attn_output_b"].T
    R = hc_post(y, R, post_a, comb_a)

    P, post_f, comb_f = hc_mix(R, b, "ffn")
    xf = rms((pre_a[:, :, None] * R).sum(1), w["ffn_norm"])
    lg = xf @ w["ffn_gate_inp"].T
    sp = np.sqrt(np.logaddexp(0, lg))
    sel = np.argsort(-(sp + w["bias"]), -1, kind="stable")[:, :3]
    wt = np.take_along_axis(sp, sel, -1)
    wt = wt / (wt.sum(-1, keepdims=True) + 1e-20) * 1.5
    yf = np.zeros((n, D), np.float32)
    for ex in np.unique(sel):
        t, k = np.nonzero(sel == ex)
        g, u, dn = (W(b + f"ffn_{m}_exps.weight", ex) for m in ("gate", "up", "down"))
        gg, uu = np.minimum(xf[t] @ g.T, 10), np.clip(xf[t] @ u.T, -10, 10)
        yf[t] += wt[t, k, None] * ((gg * sig(gg) * uu) @ dn.T)
    gg, uu = np.minimum(xf @ w["ffn_gate_shexp"].T, 10), np.clip(xf @ w["ffn_up_shexp"].T, -10, 10)
    yf += (gg * sig(gg) * uu) @ w["ffn_down_shexp"].T
    R = hc_post(yf, R, post_f, comb_f)
    print(f"block {bi}: {len(np.unique(sel))} experts", flush=True)

xc = (P[:, :, None] * R).sum(1)                                       # the collapse, before the head's norm
logits = (rms(xc, onorm) @ out.T).reshape(len(S), BS, -1)
xc = xc.reshape(len(S), BS, D)
ids = np.zeros((len(S), BS + 1), np.int64)
ids[:, 0] = [toks[q][s + 1] for q, s in zip(SQ, S)]
cf = np.zeros((len(S), BS), np.float32)
for i in range(BS):
    e = m1[ids[:, i]]                                                 # [S, 256]
    ids[:, i + 1] = np.argmax(logits[:, i] + e @ m2.T, -1)
    cf[:, i] = sig(xc[:, i] @ conf[:D] + e @ conf[D:])
d, c = ids[:, 1:], cf
t = np.array([toks[q][s + 2:s + 2 + BS] for q, s in zip(SQ, S)])
for si in range(len(seqs)):
    k = SQ == si
    if k.any():
        acc = np.cumprod(d[k] == t[k], 1)
        print(f"sequence {si}: {k.sum()} blocks from {S[k][0]}, accepted {acc.sum(1).mean():.2f} of 5; per position " +
              " ".join(f"{v:.2f}" for v in acc.mean(0)))
acc = np.cumprod(d == t, 1)
surv = np.cumprod(c, 1)
print(f"all: {len(d)} blocks, accepted {acc.sum(1).mean():.2f} of 5 (match rate of the first draft {acc[:, 0].mean():.2f})")
for pm in (0.0, 0.3, 0.5, 0.7):
    k = (surv >= pm).sum(1) if pm else np.full(len(d), BS)
    kept = (acc * (np.arange(BS)[None] < k[:, None])).sum(1)
    print(f"  p_min {pm:.1f}: verify {k.mean():.2f} drafts, keep {kept.mean():.2f}; tokens a step {1 + kept.mean():.2f}")
print("confidence calibration (draft i's survival vs its acceptance):",
      " ".join(f"{surv[:, i].mean():.2f}/{acc[:, i].mean():.2f}" for i in range(BS)))
if a.save:
    np.savez(a.save, drafts=d, conf=c, truth=t, seq=SQ, pos=S)
