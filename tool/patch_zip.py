# A patch package: replacement tensors for a model package, applied by the engine at load (--patch), so a variant of a
# model (an abliterated one) is a download of the tensors it changes rather than a second package. The recipe
# (model_sources.json "patches") names its base package and the published GGUFs the tensors come from, at pinned
# revisions; only the tensors' byte ranges are downloaded. Each base tensor the patch's pattern matches is taken from
# the first source holding it in the base's own type, else from the one holding it in the fewest bits per weight that
# are at least the base type's (the engine sizes each tensor by its own type).
#   python -I tool/patch_zip.py <patch key | model | all> [--out <dir>] [--pin]
# The ZIP holds patch.manifest.txt (its tensors as a package manifest's lines, and per tensor "base <name> <sha256>":
# the base entry it replaces, which the engine checks), the tensors at 4096-byte boundaries, sha256sums.json,
# sources.json and the base model's LICENSE.
import argparse, hashlib, json, re, struct, sys, tempfile, threading, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))   # (python -I: the tools beside it)
from export_gguf import EXTENSIONS, digest_range, tensor_path
from model_zip import HERE, MODELS, SOURCES, download, entry, spans, verify

TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K",
         13: "Q5_K", 14: "Q6_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S",
         22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M", 30: "BF16", 39: "MXFP4", 42: "Q2_0"}
BLOCK = {"F32": (1, 4), "F16": (1, 2), "BF16": (1, 2), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
         "Q8_0": (32, 34), "Q2_K": (256, 84), "Q3_K": (256, 110), "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
         "IQ2_XXS": (256, 66), "IQ2_XS": (256, 74), "IQ3_XXS": (256, 98), "IQ1_S": (256, 50), "IQ4_NL": (32, 18),
         "IQ3_S": (256, 110), "IQ2_S": (256, 82), "IQ4_XS": (256, 136), "IQ1_M": (256, 56), "MXFP4": (32, 17), "Q2_0": (64, 18)}
CHUNK = 32 << 20   # bytes a range request
ext = lambda t: EXTENSIONS.get(t, t.lower())
bpw = lambda t: BLOCK[t][1] * 8 / BLOCK[t][0]
GGUF = {ext(t): t for t in BLOCK}   # a package's type extension -> its GGUF type


def ranged(url, start, n, out=None, at=0):   # bytes start .. start + n of a URL (into a file at at, else returned)
    req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + n - 1}", "User-Agent": "flashbang"})
    with urllib.request.urlopen(req, timeout=120) as r:
        if r.status != 206 or not r.headers.get("Content-Range", "").startswith(f"bytes {start}-{start + n - 1}/"):
            raise ValueError(f"{url}: no range {start}+{n}")
        b = r.read()
    if len(b) != n:
        raise ValueError(f"{url}: short range {start}+{n}")
    if out is None:
        return b
    out.seek(at)
    out.write(b)


def header(url):   # a GGUF's tensors from its header: name -> (type, shape, offset, bytes)
    buf, o = bytearray(), 0
    def need(n):
        while len(buf) < n:
            buf.extend(ranged(url, len(buf), max(n - len(buf), 8 << 20)))
    def rd(fmt):
        nonlocal o
        need(o + struct.calcsize(fmt))
        v = struct.unpack_from("<" + fmt, buf, o)
        o += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v
    def rstr():
        nonlocal o
        n = rd("Q")
        need(o + n)
        o += n
        return bytes(buf[o - n:o]).decode()
    def skip(t):   # a metadata value
        nonlocal o
        if t == 8:
            rstr()
        elif t == 9:
            et, n = rd("I"), rd("Q")
            for _ in range(n):
                skip(et)
        else:
            rd({0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}[t])
    magic, _, nt, nkv = rd("4s"), rd("I"), rd("Q"), rd("Q")
    if magic != b"GGUF":
        raise ValueError(f"{url}: not a GGUF")
    align = 32
    for _ in range(nkv):
        k, t = rstr(), rd("I")
        if k == "general.alignment":
            align = rd("I") if t == 4 else rd("Q")
        else:
            skip(t)
    ts = {}
    for _ in range(nt):
        name = rstr()
        shape = [rd("Q") for _ in range(rd("I"))]
        ty, off = TYPES[rd("I")], rd("Q")
        be, bb = BLOCK[ty]
        n = 1
        for d in shape:
            n *= d
        ts[name] = (ty, shape, off, n // be * bb)
    data = (o + align - 1) // align * align
    return {k: (ty, sh, data + off, n) for k, (ty, sh, off, n) in ts.items()}


def base_package(recipe, dirs):   # the base package's tensors: name -> (type, shape, entries) and its entries' SHA-256
    name = SOURCES["models"][recipe["base"]]["name"] + ".flashbang.zip"
    path = next((d / name for d in dirs if (d / name).is_file()), None)
    if not path:
        raise FileNotFoundError(f"the base package {name} is not in {', '.join(map(str, dirs))}")
    with zipfile.ZipFile(path) as z:
        sums = json.loads(z.read("sha256sums.json"))
        ts = {p[1]: (p[2], [int(v) for v in p[3:-1]], p[-1].split("+")) for p in
              (l.split() for l in z.read("manifest.txt").decode().splitlines()) if p[:1] == ["t"]}
    return path, ts, sums


def build(key, args):
    recipe = SOURCES["patches"][key]
    out = args.out / (recipe["name"] + ".flashbang.zip")
    if out.exists():
        raise FileExistsError(f"already exists: {out}")
    base, bts, bsums = base_package(recipe, [args.out, *args.base_dir])
    rx = re.compile(recipe["tensors"])
    targets = [n for n in bts if rx.search(n)]
    srcs = [(s, header(s["url"])) for s in recipe["from"]]
    plan = []   # (name, source url, type, shape, offset, bytes)
    for n in targets:
        have = [(s, h[n]) for s, h in srcs if n in h]
        if not have:
            raise ValueError(f"{n}: in no source")
        own = GGUF[bts[n][0].lower()]
        fit = [(s, t) for s, t in have if t[0] == own] or \
            sorted(((s, t) for s, t in have if bpw(t[0]) >= bpw(own)), key=lambda st: bpw(st[1][0]))
        if not fit:
            raise ValueError(f"{n}: in no source as {own} or a type of as many bits per weight")
        s, (ty, shape, off, size) = fit[0]
        if shape != bts[n][1]:
            raise ValueError(f"{n}: shape {shape}, the base's {bts[n][1]}")
        plan.append((n, s["url"], ty, shape, off, size))
    changed = [(n, bts[n][0], ext(ty)) for n, _, ty, *_ in plan if ext(ty) != bts[n][0].lower()]
    print(f"{key}: {len(plan)} tensors, {sum(p[5] for p in plan) / 1e9:.2f} GB, {len(changed)} in another type"
          + "".join(f"\n  {n}: {a} -> {b}" for n, a, b in changed), flush=True)

    # the tensors' bytes, CHUNK-sized ranges on parallel connections, each tensor checked against its pin
    work = args.out / ".downloads" / key
    work.mkdir(parents=True, exist_ok=True)
    pins = recipe.get("pins", {})
    files = {n: work / (n + ".bin") for n, *_ in plan}
    todo = [p for p in plan if not (files[p[0]].is_file() and files[p[0]].stat().st_size == p[5] and
                                    pins.get(p[0]) == digest_range(files[p[0]], 0, p[5]))]
    locks = {n: threading.Lock() for n, *_ in todo}
    handles = {}
    for n, url, ty, shape, off, size in todo:
        handles[n] = open(files[n], "wb+")
        handles[n].truncate(size)
    jobs = [(n, url, off + a, min(CHUNK, size - a), a) for n, url, ty, shape, off, size in todo for a in range(0, size, CHUNK)]
    done = [0]
    def fetch(job):
        n, url, start, k, at = job
        for tries in range(20):
            try:
                b = ranged(url, start, k)
                break
            except Exception as error:
                if tries == 19:
                    raise
                print(f"retry {n} @{at}: {error}", flush=True)
        with locks[n]:
            handles[n].seek(at)
            handles[n].write(b)
            done[0] += k
        if done[0] // (1 << 30) != (done[0] - k) // (1 << 30):
            print(f"  {done[0] / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(args.streams) as ex:
        list(ex.map(fetch, jobs))
    for h in handles.values():
        h.close()
    digests = {}
    for n, url, ty, shape, off, size in plan:
        digests[n] = digest_range(files[n], 0, size)
        if n in pins and pins[n] != digests[n]:
            raise ValueError(f"{n}: SHA-256 {digests[n]}, pinned {pins[n]}")
    if args.pin:
        recipe["pins"] = digests
        (HERE / "model_sources.json").write_text(json.dumps(SOURCES, indent=2) + "\n")
        print("pinned", len(digests), "tensors in model_sources.json", flush=True)
    elif len(pins) != len(plan):
        raise ValueError(f"{key}: {len(plan) - len(pins)} tensors not pinned (--pin pins what was downloaded)")

    lic = download(SOURCES["models"][recipe["base"]]["license"], args.out / ".downloads" / "assets" / recipe["model"] / "LICENSE")
    with tempfile.NamedTemporaryFile(dir=args.out, prefix=out.name + ".", suffix=".partial.zip", delete=False) as f:
        temp = Path(f.name)
    try:
        hashes = {}
        lines = ["root .", f"hp flashbang.patch.base {SOURCES['models'][recipe['base']]['name']}"]
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for n, url, ty, shape, off, size in plan:
                name = "patch/" + tensor_path(n, ext(ty))
                parts = spans(size, shape)
                names = [name if len(parts) == 1 else f"{name}.{k}" for k in range(len(parts))]
                for e, (a, k) in zip(names, parts):
                    with entry(z, e, k) as o:
                        hashes[e] = digest_range(files[n], a, k, o)
                lines.append(f"base {n} {'+'.join(bsums[e] for e in bts[n][2])}")
                lines.append(f"t {n} {ext(ty)} {' '.join(map(str, shape))} {'+'.join(names)}")
            z.writestr("patch.manifest.txt", "\n".join(lines) + "\n")
            z.writestr("LICENSE", lic.read_bytes())
            z.writestr("sources.json", json.dumps(dict(patch=recipe, base=SOURCES["models"][recipe["base"]]["text"]), indent=2) + "\n")
            z.writestr("sha256sums.json", json.dumps(hashes, indent=2) + "\n")
        verify(temp, ["patch.manifest.txt", "sha256sums.json", "LICENSE"])
        temp.rename(out)
    finally:
        temp.unlink(missing_ok=True)
    if not args.keep:
        for p in files.values():
            p.unlink(missing_ok=True)
    print(f"ready {out} ({out.stat().st_size / 1e9:.2f} GB) over {base.name}", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build a patch package: a model package's replacement tensors, from published GGUFs.")
    patches = SOURCES.get("patches", {})
    ap.add_argument("patch", choices=[*patches, *{p["model"] for p in patches.values()}, "all"], help="a patch, a model's or all")
    ap.add_argument("--out", type=Path, default=MODELS, help=f"where the patches go, and the base packages are looked for (default {MODELS})")
    ap.add_argument("--base-dir", type=Path, action="append", default=[], help="another folder with the base packages")
    ap.add_argument("--streams", type=int, default=16, help="range requests at once")
    ap.add_argument("--pin", action="store_true", help="pin the downloaded tensors' SHA-256 in model_sources.json")
    ap.add_argument("--keep", action="store_true", help="keep the downloaded tensors after packing")
    args = ap.parse_args()
    for key in [k for k, p in patches.items() if args.patch in (k, p["model"], "all")]:
        build(key, args)


if __name__ == "__main__":
    sys.exit(main())
