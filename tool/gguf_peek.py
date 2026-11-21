# a remote (or local) GGUF's metadata and tensor types, from its header only: python -I gguf_peek.py <url|path> [key-filter]
import struct, sys, urllib.request, collections, re

T = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 9: "q8_1", 10: "q2_K", 11: "q3_K", 12: "q4_K", 13: "q5_K",
     14: "q6_K", 15: "q8_K", 16: "iq2_xxs", 17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s", 23: "iq4_xs",
     24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64", 29: "iq1_m", 30: "bf16", 34: "tq1_0", 35: "tq2_0", 39: "mxfp4", 40: "nvfp4", 42: "q2_0"}

class Src:
    def __init__(self, u):
        self.u, self.buf = u, b""
    def need(self, n):
        while len(self.buf) < n:
            want = max(n, 2 * len(self.buf), 4 << 20)
            if self.u.startswith("http"):
                r = urllib.request.Request(self.u, headers={"Range": "bytes=%d-%d" % (len(self.buf), want - 1)})
                self.buf += urllib.request.urlopen(r, timeout=120).read()
            else:
                with open(self.u, "rb") as f:
                    f.seek(len(self.buf))
                    self.buf += f.read(want - len(self.buf))

src, o = Src(sys.argv[1]), 0
def rd(fmt):
    global o
    n = struct.calcsize(fmt)
    src.need(o + n)
    v = struct.unpack_from("<" + fmt, src.buf, o)
    o += n
    return v[0] if len(v) == 1 else v
def rstr():
    global o
    n = rd("Q")
    src.need(o + n)
    s = src.buf[o:o + n].decode("utf-8", "replace")
    o += n
    return s
SC = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
def val(t):
    if t in SC:
        return rd(SC[t])
    if t == 8:
        return rstr()
    et, n = rd("I"), rd("Q")
    if n > 64:   # skip big arrays (the vocabulary)
        for _ in range(n):
            val(et)
        return "[%d x %s]" % (n, et)
    return [val(et) for _ in range(n)]

magic, ver, nt, nkv = rd("4s"), rd("I"), rd("Q"), rd("Q")
flt = sys.argv[2] if len(sys.argv) > 2 else ""
for _ in range(nkv):
    k, t = rstr(), rd("I")
    v = val(t)
    if re.search(flt, k) and not k.startswith("tokenizer.ggml.") or k in ("tokenizer.ggml.model", "tokenizer.ggml.pre"):
        print("hp", k, v)
types, by = collections.Counter(), collections.defaultdict(collections.Counter)
names = []
for _ in range(nt):
    name, nd = rstr(), rd("I")
    dims = [rd("Q") for _ in range(nd)]
    ty = T.get(rd("I"), "?")
    rd("Q")
    names.append((name, dims, ty))
    types[ty] += 1
    by[re.sub(r"blk\.\d+\.", "blk.N.", name)][ty] += 1
print("tensors", nt, dict(types))
for k in sorted(by):
    print("   %-45s %s" % (k, dict(by[k])))
