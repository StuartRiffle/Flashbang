# A plain numpy reference of Inkling 2 Mini's forward pass (rt/ink.h; llama.cpp's inkling2 / inkling2_loop graph) over
# one GGUF (Unsloth's mainline layout), for short prompts from an empty state. Slow: each visit dequantizes the experts
# its tokens route to.
#   python tool/ink_ref.py <gguf> --ids 1,2,3 [--gen N] [--dump out.npz]
# prints the argmax and the top logits of the last position (with --gen, greedy tokens, each step over the whole
# prefix again); --dump writes each visit's output rows (v00 .. v47) and the final normed rows for FB_INK_DUMP
# comparisons
import argparse, math
import numpy as np
from gguf import GGUFReader
from gguf import quants

ap = argparse.ArgumentParser()
ap.add_argument("gguf")
ap.add_argument("--ids", required=True)
ap.add_argument("--gen", type=int, default=0)
ap.add_argument("--dump")
a = ap.parse_args()

r = GGUFReader(a.gguf)
meta = {k: f.contents() for k, f in r.fields.items() if k.startswith("inkling2_loop.")}
hp = lambda k: meta["inkling2_loop." + k]
T = {t.name: t for t in r.tensors}

D, NL = hp("embedding_length"), hp("block_count")
NH, NKV, HD = 24, 8, hp("attention.key_length")
NE, TOPK, FF = hp("expert_count"), hp("expert_used_count"), hp("expert_feed_forward_length")
NREL, EXT, WIN = hp("attention.relative_length"), hp("attention.relative_extent"), hp("attention.sliding_window")
NC, BLK = hp("shortconv.l_cache"), hp("attn_res.block_size")
CS, CE, NP = hp("loop.start"), hp("loop.end"), hp("loop.count")
SWA = hp("attention.sliding_window_pattern")
EPS, QKC, RELC = hp("attention.layer_norm_rms_epsilon"), hp("attention.qk_clip"), hp("attention.relative_clip")
LSF, LSA = hp("attention.log_scale_floor"), hp("attention.log_scale_alpha")
BETA, LBETA, WSCALE = hp("activation.situ_beta"), hp("activation.situ_linear_beta"), hp("expert_weights_scale")
CAP, NVU = hp("final_logit_softcapping"), hp("vocab_size_unpadded")


def deq(t):   # numpy array in GGUF order reversed (rows last-fast), f32
    if t.tensor_type.name in ("F32", "F16"):
        return np.asarray(t.data, dtype=np.float32).reshape([int(x) for x in reversed(t.shape)])
    raw = np.asarray(t.data).view(np.uint8)
    return quants.dequantize(raw, t.tensor_type).astype(np.float32).reshape([int(x) for x in reversed(t.shape)])


W = {}
def w(name):
    if name not in W:
        W[name] = deq(T[name])
    return W[name]


def expert(name, e):   # one expert's matrix of a 3-D expert tensor, f32
    t = T[name]
    ne = [int(x) for x in t.shape]
    if t.tensor_type.name in ("F32", "F16"):
        return np.asarray(t.data).reshape(ne[2], -1)[e].astype(np.float32).reshape(ne[1], ne[0])
    raw = np.asarray(t.data).view(np.uint8).reshape(ne[2], -1)[e]
    return quants.dequantize(raw, t.tensor_type).astype(np.float32).reshape(ne[1], ne[0])


def rms(x, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def clip(x, thr):   # each last-axis vector to an L2 norm of at most thr
    return x * thr / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), thr)


def mix(blocks, cur, query):   # [nq, T, D]: softmax over the normed states of state . query / sqrt(D)
    s = rms(np.stack(blocks + [cur]), 1e-6)            # [S, T, D]
    q = query.reshape(-1, D)                           # [nq, D]
    sc = np.einsum("std,qd->qts", s, q) / math.sqrt(D)
    sc = np.exp(sc - sc.max(-1, keepdims=True))
    sc /= sc.sum(-1, keepdims=True)
    return np.einsum("qts,std->qtd", sc, s)


def conv(x, wgt, taps=None):   # causal conv of [T, C] (empty history), wgt [C][NC]; taps [T, heads, NC] (lag order)
    n = x.shape[0]
    xp = np.concatenate([np.zeros((NC - 1, x.shape[1]), np.float32), x])
    out = sum(xp[k:k + n] * wgt[:, k] for k in range(NC))
    if taps is not None:
        h = taps.shape[1]
        for lag in range(NC):
            win = xp[NC - 1 - lag:NC - 1 - lag + n].reshape(n, h, -1)
            out = out + (win * taps[:, :, lag:lag + 1]).reshape(n, -1)
    return (x + out) / math.sqrt(NC * (2 if taps is not None else 1) + 1)


def control(x, msg, l, c):
    g = np.concatenate([rms(x), rms(msg)], -1) @ w(f"blk.{l}.loop_{c}_ctrl_down.weight").T
    gain = np.tanh(g @ w(f"blk.{l}.loop_{c}_ctrl_gain.weight").T)
    forget = np.tanh(g @ w(f"blk.{l}.loop_{c}_ctrl_forget.weight").T)
    return x - forget * x + gain * msg


def layer(l, ip, cur, blocks, pos, msgs=None):
    n = cur.shape[0]
    p = f"blk.{l}."
    swa = SWA[l]
    inp = [cur, cur, cur]
    if l > 0:
        m = mix(blocks, cur, w(p + "attn_res_query.weight"))
        inp = [m[0 if swa else j] for j in range(3)]
    if msgs is not None:
        inp = [control(inp[j], msgs[j], l, "qkv"[j]) for j in range(3)]
    if swa:
        inp = [rms(x, EPS) * w(p + "attn_norm.weight") for x in inp]
    else:
        inp = [rms(inp[j], EPS) * w(p + f"attn_{'qkv'[j]}_inp_norm.weight") for j in range(3)]
    xq, xk, xv = inp
    q = (xq @ w(p + "attn_q.weight").T).reshape(n, NH, HD)
    kt = None if swa else (xk @ w(p + "attn_k_conv_proj.weight").T).reshape(n, NKV, NC)
    vt = None if swa else (xv @ w(p + "attn_v_conv_proj.weight").T).reshape(n, NKV, NC)
    k = conv(xk @ w(p + "attn_k.weight").T, w(p + "attn_k_conv.weight"), kt).reshape(n, NKV, HD)
    v = conv(xv @ w(p + "attn_v.weight").T, w(p + "attn_v_conv.weight"), vt).reshape(n, NKV, HD)
    rr = (xq @ w(p + "attn_rel.weight").T).reshape(n, NH, NREL)
    q = clip(q * w(p + "attn_q_clip.weight"), QKC)
    k = clip(k, QKC)
    v = rms(v, EPS)
    rr = clip(rr * w(p + "attn_rel_clip.weight"), RELC)
    if not swa:
        tau = 1 + LSA * np.log(np.maximum(1.0, (pos + 1) / LSF))
        q = q * tau[:, None, None]
        rr = rr * tau[:, None, None]
    sink = xq @ w(p + "attn_sink_proj.weight").T                         # [n, NH]
    rel = w(p + "attn_rel_bias.weight")                                 # [extent, NREL]
    table = np.einsum("thr,er->the", rr, rel)                           # [n, NH, extent]
    out = np.zeros((n, NH, HD), np.float32)
    for t in range(n):
        d = pos[t] - pos[:t + 1]
        keep = d < WIN if swa else np.ones_like(d, bool)
        idx = np.nonzero(keep)[0]
        for h in range(NH):
            kv = h // (NH // NKV)
            lg = k[idx, kv] @ q[t, h] / math.sqrt(HD)
            dd = d[idx]
            lg = lg + np.where(dd < EXT, table[t, h, np.minimum(dd, EXT - 1)], 0.0) - sink[t, h]
            mx = max(lg.max(), 0.0)
            e = np.exp(lg - mx)
            out[t, h] = (e @ v[idx, kv]) / (e.sum() + math.exp(-mx))
    o = out.reshape(n, NH * HD) / (1 + np.exp(-(xq @ w(p + "attn_gate.weight").T)))
    o = conv(o @ w(p + "attn_output.weight").T, w(p + "attn_post_conv.weight"))
    if ip % BLK == 0:
        blocks.append(cur)
        cur = o
    else:
        cur = cur + o
    ffn_inp = cur
    x = mix(blocks, cur, w(p + "ffn_res_query.weight"))[0]
    if msgs is not None:
        x = control(x, msgs[3], l, "ffn")
    x = rms(x, EPS) * w(p + "ffn_norm.weight")
    sc = 1 / (1 + np.exp(-(x @ w(p + "ffn_gate_inp.weight").T)))         # [n, NE]
    sel = np.argsort(-(sc + w(p + "exp_probs_b.bias")), axis=1, kind="stable")[:, :TOPK]
    wt = np.take_along_axis(sc, sel, 1)
    wt = wt / np.maximum(wt.sum(1, keepdims=True), 1e-20) * WSCALE
    gs = T.get(p + "ffn_gate_up_exps.scale")
    ds = T.get(p + "ffn_down_exps.scale")
    gs = np.asarray(gs.data, np.float32) if gs is not None else np.ones(NE, np.float32)
    ds = np.asarray(ds.data, np.float32) if ds is not None else np.ones(NE, np.float32)
    y = np.zeros((n, D), np.float32)
    for e in np.unique(sel):
        rows, ks = np.nonzero(sel == e)
        gu = (x[rows] @ expert(p + "ffn_gate_up_exps.weight", e).T) * gs[e]
        g, u = gu[:, :FF], gu[:, FF:]
        h = BETA * np.tanh(g / BETA) / (1 + np.exp(-g)) * (LBETA * np.tanh(u / LBETA))
        y[rows] += (h @ expert(p + "ffn_down_exps.weight", e).T) * (ds[e] * wt[rows, ks])[:, None]
    y = conv(y, w(p + "ffn_post_conv.weight"))
    return ffn_inp + y


def forward(ids, dump=None):
    n = len(ids)
    pos = np.arange(n)
    emb = w("token_embd.weight")[ids]
    cur = rms(emb, EPS) * w("token_embd_norm.weight")
    blocks, visit = [], 0
    def keep(c):
        nonlocal visit
        if dump is not None:
            dump[f"v{visit:02d}"] = c.copy()
        visit += 1
    for l in range(CS):
        cur = layer(l, l, cur, blocks, pos)
        keep(cur)
    prelude, pre_blocks = cur, list(blocks)
    for p_ in range(NP):
        if p_ > 0:
            bank, bank_out = blocks[len(pre_blocks) + 1:], cur
            cur, blocks = prelude, list(pre_blocks)
        for l in range(CS, CE):
            msgs = None if p_ == 0 else mix(bank, bank_out, w(f"blk.{l}.loop_msg_query.weight"))
            cur = layer(l, l, cur, blocks, pos, msgs)
            keep(cur)
    for l in range(CE, NL):
        cur = layer(l, l, cur, blocks, pos)
        keep(cur)
    x = rms(mix(blocks, cur, w("output_res_query.weight"))[0], EPS) * w("output_norm.weight")
    if dump is not None:
        dump["final"] = x.copy()
    lg = x[-1] @ w("output.weight").T
    lg = CAP * np.tanh(lg / CAP)
    return lg[:NVU]


ids = [int(x) for x in a.ids.split(",")]
dump = {} if a.dump else None
lg = forward(ids, dump)
top = np.argsort(-lg)[:8]
print("argmax", int(top[0]), "top", [(int(i), round(float(lg[i]), 3)) for i in top], flush=True)
if a.dump:
    np.savez(a.dump, ids=np.array(ids), **dump)
out = []
for _ in range(a.gen):
    out.append(int(np.argmax(lg)))
    ids.append(out[-1])
    lg = forward(ids)
    print("gen", out, flush=True)
