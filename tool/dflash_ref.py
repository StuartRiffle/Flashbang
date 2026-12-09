# A plain numpy reference of a package's DFlash2 drafter (RUNTIME.md 2.1) over the rows the engine dumps
# (FB_DFLASH_DUMP=<file>, rt/qfn.h): for each block the engine drafted (<file>.drafts), the same block from the dumped
# taps of the positions before it, its drafts and their probabilities over the 16 candidates; how often they match the
# engine's, and how many of each block's drafts the sequence's own tokens keep (greedy: what verification keeps).
# Dump with --waves 1: several waves write a long prompt's chunks out of order.
#   python -I tool/dflash_ref.py <package> <dump> [--drafter <dflash gguf>] [--blocks 200] [--save out.npz]
# --drafter: the drafter's tensors from a GGUF of tool/dflash_pack.py instead of the package's dflash group
import argparse, os, struct, zipfile
import numpy as np
from gguf import GGUFReader, GGMLQuantizationType as Q, quants

ap = argparse.ArgumentParser()
ap.add_argument("package")
ap.add_argument("dump")
ap.add_argument("--drafter")
ap.add_argument("--blocks", type=int, default=200, help="at most this many blocks, spread over the dump")
ap.add_argument("--save")
a = ap.parse_args()

NL, HD, BS, WIN, NT, CG, TOPK = 5, 128, 8, 2048, 5, 16, 16
EXT = {"fp32": "F32", "fp16": "F16"}   # a package entry's type suffix -> its GGML name (else the suffix in capitals)


class Package:   # tensors of a stored ZIP's manifests, read in place
    def __init__(self, path):
        self.path, self.z, self.t, self.hp = path, zipfile.ZipFile(path), {}, {}
        for man in ("manifest.txt", "dflash.manifest.txt"):
            for ln in self.z.read(man).decode("utf-8", "replace").splitlines():
                p = ln.split()
                if p and p[0] == "t":
                    self.t[p[1]] = (p[2], [int(v) for v in p[3:-1]], p[-1])
                elif p and p[0] == "hp":
                    self.hp[p[1]] = p[2:]

    def data(self, name):
        qt, ne, ent = self.t[name]
        qt = Q[EXT.get(qt, qt.upper())]
        zi = self.z.getinfo(ent)
        with open(self.path, "rb") as f:
            f.seek(zi.header_offset)
            n, e = struct.unpack("<HH", f.read(30)[26:30])
        bs, ts = quants.GGML_QUANT_SIZES[qt]
        rows = int(np.prod(ne[1:])) if len(ne) > 1 else 1
        raw = np.memmap(self.path, np.uint8, "r", zi.header_offset + 30 + n + e, zi.file_size)
        return raw.reshape(rows, ne[0] // bs * ts), qt, ne


class Gguf:   # a dflash GGUF's tensors (already under dflash. names)
    def __init__(self, path):
        self.t = {t.name: t for t in GGUFReader(path).tensors}

    def data(self, name):
        t = self.t[name]
        ne = [int(v) for v in t.shape]
        return np.asarray(t.data).reshape(int(np.prod(ne[1:])) if len(ne) > 1 else 1, -1), t.tensor_type, ne


pkg = Package(a.package)
D, NH, NKV, FF = (int(pkg.hp["dflash2." + k][0]) for k in ("width", "heads", "kv_heads", "ffn"))
SEES = np.tril(np.ones((BS, BS), bool)) if int(pkg.hp.get("dflash2.causal", ["1"])[0]) else np.ones((BS, BS), bool)   # a block's rows of its own
src = Gguf(a.drafter) if a.drafter else pkg


def W(name, rows=None):   # f32, numpy shape (.., ne1, ne0); rows: those rows of a table
    d, qt, ne = (src if name.startswith("dflash.") else pkg).data(name)
    if rows is not None:
        return quants.dequantize(np.ascontiguousarray(d[rows]), qt).reshape(-1, ne[0]).astype(np.float32)
    return quants.dequantize(np.ascontiguousarray(d), qt).reshape(list(reversed(ne))).astype(np.float32)


def rms(x, w, eps=1e-6):
    return x / np.sqrt(np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + eps).astype(np.float32) * w


FR = (float(pkg.hp["dflash2.rope_theta"][0]) ** (-np.arange(0, HD, 2) / HD)).astype(np.float64)


def rope(x, pos):   # NeoX over all HD dims; x [.., n, HD], pos [n]
    ang = np.outer(pos, FR)
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    x0, x1 = x[..., :HD // 2], x[..., HD // 2:]
    return np.concatenate([x0 * c - x1 * s, x1 * c + x0 * s], -1)


def conv(x, dyn, base, s):   # x [8, D]; dyn [8, D / 4] as [side][tap][group]; base [side][tap][D]
    d = dyn.reshape(BS, 2, 2, D // CG)[:, s]
    k0 = base[s, 0][None] + np.repeat(d[:, 0], CG, -1)
    k1 = base[s, 1][None] + np.repeat(d[:, 1], CG, -1)
    y = k0 * x
    y[1:] += k1[1:] * x[:-1]
    return y


# the dumps: rows of (position, token, slot, NT x D taps), blocks of (slot, position, BS ids, BS - 1 probabilities)
rec = np.dtype([("pos", "<i4"), ("tok", "<i4"), ("slot", "<i4"), ("h", "<f4", (NT * D,))])
blk = np.dtype([("slot", "<i4"), ("pos", "<i4"), ("ids", "<i4", (BS,)), ("conf", "<f4", (BS - 1,))])
rows = np.memmap(a.dump, rec, "r", shape=(os.path.getsize(a.dump) // rec.itemsize,))   # (a run cut short: whole rows)
blocks = np.fromfile(a.dump + ".drafts", blk)


def split(pos, slot):   # each slot's sequences, in order: a new one where its positions fall back by more than a block
    seq, last, out = {}, {}, []
    for i, (p, s) in enumerate(zip(pos, slot)):
        if s not in last or p < last[s] - BS:
            seq[s] = len(out)
            out.append([])
        out[seq[s]].append(i)
        last[s] = p
    return out


rseq, bseq = split(rows["pos"], rows["slot"]), split(blocks["pos"], blocks["slot"])
rslot = [int(rows["slot"][s[0]]) for s in rseq]
bslot = [int(blocks["slot"][s[0]]) for s in bseq]
pairs = []   # (rows of a sequence, its blocks): the k-th sequence of a slot in each dump
for s in set(rslot):
    rs, bs_ = [q for q, x in zip(rseq, rslot) if x == s], [q for q, x in zip(bseq, bslot) if x == s]
    pairs += list(zip(rs, bs_))
print(f"{len(rows)} rows, {len(blocks)} blocks, {len(pairs)} sequences")

fc, hn, on = W("dflash.fc.weight"), W("dflash.hidden_norm.weight"), W("dflash.output_norm.weight")
L = [{k: W(f"dflash.blk.{l}.{k}" + ("" if k.endswith("base") else ".weight"))
      for k in ("attn_norm", "attn_qkv", "attn_q_norm", "attn_k_norm", "attn_output", "attn_conv_base", "attn_conv_proj", "ffn_norm",
                "ffn_gate_up", "ffn_down", "ffn_conv_base", "ffn_conv_proj")} for l in range(NL)]
sel, cprev, cnext = W("dflash.selector_hidden.weight"), W("dflash.selector_prev.weight"), W("dflash.selector_next.weight")
out = W("output.weight")
mask = W("token_embd.weight", np.array([int(pkg.hp.get("dflash2.mask_token_id", ["248077"])[0])]))[0]
print("weights loaded", flush=True)

total = sum(len(b) for _, b in pairs)
stride = max(1, total // a.blocks)
match, conf_d, keep_ref, keep_eng, n = np.zeros(BS - 1), [], [], [], 0
saved = []
for rs, bs_ in pairs:
    tok, taps = {}, {}
    for i in rs:   # the latest row of each position (a rejected draft's row is replaced by the next step's)
        tok[int(rows["pos"][i])], taps[int(rows["pos"][i])] = int(rows["tok"][i]), i
    ps = sorted(taps)   # each position's context row c, once
    at = {p: k for k, p in enumerate(ps)}
    call = np.concatenate([rms(np.asarray(rows["h"][[taps[p] for p in ps[k:k + 256]]]) @ fc.T, hn) for k in range(0, len(ps), 256)])
    for j in bs_[::stride]:
        P, ids = int(blocks["pos"][j]), blocks["ids"][j]
        ctx = np.arange(max(0, P - (WIN - 1)), P)
        if not all(p in taps for p in ctx):
            continue
        c = call[[at[int(p)] for p in ctx]]   # [nc, D]
        x = np.concatenate([W("token_embd.weight", np.array([ids[0]])), np.repeat(mask[None], BS - 1, 0)])
        pos = P + np.arange(BS)
        for w in L:
            kv = c @ w["attn_qkv"][NH * HD:].T
            kc = rope(rms(kv[:, :NKV * HD].reshape(-1, NKV, HD), w["attn_k_norm"]).transpose(1, 0, 2), ctx)   # [kv head, nc, HD]
            vc = kv[:, NKV * HD:].reshape(-1, NKV, HD).transpose(1, 0, 2)
            an = rms(x, w["attn_norm"])
            dy = an @ w["attn_conv_proj"].T
            qkv = conv(an, dy, w["attn_conv_base"], 0) @ w["attn_qkv"].T
            q = rope(rms(qkv[:, :NH * HD].reshape(BS, NH, HD), w["attn_q_norm"]).transpose(1, 0, 2), pos)   # [head, 8, HD]
            kb = rope(rms(qkv[:, NH * HD:(NH + NKV) * HD].reshape(BS, NKV, HD), w["attn_k_norm"]).transpose(1, 0, 2), pos)
            vb = qkv[:, (NH + NKV) * HD:].reshape(BS, NKV, HD).transpose(1, 0, 2)
            o = np.zeros((NH, BS, HD), np.float32)
            for h in range(NH):
                g = h // (NH // NKV)
                k, v = np.concatenate([kc[g], kb[g]]), np.concatenate([vc[g], vb[g]])
                sc = q[h] @ k.T / np.sqrt(HD)                                        # [8, nc + 8]
                lo = P + np.arange(BS)[:, None] - (WIN - 1)                          # window: p_q - p_k <= WIN - 1
                ok = np.concatenate([ctx[None] >= lo, SEES], 1)
                sc = np.where(ok, sc, -np.inf)
                p = np.exp(sc - sc.max(-1, keepdims=True))
                o[h] = (p / p.sum(-1, keepdims=True)) @ v
            x = x + conv(o.transpose(1, 0, 2).reshape(BS, -1) @ w["attn_output"].T, dy, w["attn_conv_base"], 1)
            m = rms(x, w["ffn_norm"])
            dy = m @ w["ffn_conv_proj"].T
            gu = conv(m, dy, w["ffn_conv_base"], 0) @ w["ffn_gate_up"].T
            hdn = gu[:, :FF] / (1 + np.exp(-gu[:, :FF])) * gu[:, FF:]
            x = x + conv(hdn @ w["ffn_down"].T, dy, w["ffn_conv_base"], 1)
        hs = rms(x, on)[1:]
        u, gate = hs @ out.T, hs @ sel.T                                             # [7, vocab], [7, 256]
        d, cf, pred = [], [], int(ids[0])
        for i in range(BS - 1):
            cand = np.lexsort((np.arange(u.shape[1]), -u[i]))[:TOPK]                 # value desc, token asc
            e = u[i, cand] + (cprev[pred] * gate[i]) @ cnext[cand].T
            best = int(np.argmax(e))
            d.append(int(cand[best]))
            cf.append(float(1 / np.exp(e - e[best]).sum()))
            pred = d[-1]
        d = np.array(d)
        truth = np.array([tok.get(P + 1 + i, -1) for i in range(BS - 1)])
        first = np.argmax(d != ids[1:]) if (d != ids[1:]).any() else BS - 1
        match[:first] += 1
        conf_d += list(np.abs(np.array(cf[:first]) - blocks["conf"][j][:first]))
        keep_ref.append(int(np.cumprod(d == truth).sum()))
        keep_eng.append(int(np.cumprod(ids[1:] == truth).sum()))
        saved.append((P, d, cf, ids[1:], blocks["conf"][j], truth))
        n += 1
        if n % 20 == 0:
            print(f"{n} blocks", flush=True)

print(f"{n} blocks (every {stride}th): the engine's drafts as the reference's, by position (up to the first difference): " +
      " ".join(f"{v / n:.3f}" for v in match))
print(f"  probability differences while they match: mean {np.mean(conf_d) if conf_d else 0:.4f}, max {np.max(conf_d) if conf_d else 0:.4f}")
print(f"  drafts the sequence keeps of 7: reference {np.mean(keep_ref):.2f}, engine {np.mean(keep_eng):.2f}")
if a.save:
    np.savez(a.save, blocks=np.array(saved, dtype=object), allow_pickle=True)
