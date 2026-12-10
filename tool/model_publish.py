# Packages into the app's catalog (fe/catalog.json) and, with --upload, onto the Hugging Face Hub: one public model
# repo per model (<namespace>/<repo>, e.g. Qwen3.8-Flash-Next-Flashbang) with its card, its license and, per package,
# the .flashbang.zip and a .torrent whose web seed is the Hub URL. The catalog pins each package's URL to the
# revision that uploaded it and carries its size, SHA-256 and the bytes that want RAM or VRAM for full speed.
#   python tool/model_publish.py <recipe|model|all> --dir <packages> [--upload --namespace <user>]
import argparse, hashlib, json, re, subprocess, urllib.request, zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCES = json.loads((HERE / "model_sources.json").read_text())
CATALOG = ROOT / "fe/catalog.json"
REPOS = {"qfn": "Qwen3.8-Flash-Next-Flashbang", "35b": "Qwen4-35B-A3B-Flashbang", "27b": "Qwen3.8-27B-Flashbang",
         "9b": "Qwen3.5-9B-Flashbang", "dsf": "DeepSeek-V4.1-Flash-1017-Flashbang", "ink": "Inkling-2-Mini-Flashbang",
         "glm": "GLM-5.3-Flash-Flashbang"}
BASE = {"qfn": "Qwen/Qwen3.8-Flash-Next", "35b": "Qwen/Qwen4-35B-A3B", "27b": "Qwen/Qwen3.8-27B", "9b": "Qwen/Qwen3.5-9B",
        "dsf": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "ink": "thinkingmachines/Inkling-2-Mini", "glm": "zai-org/GLM-5.3-Flash"}
PIECE = 16 << 20   # torrent piece length


def core(path):   # tensor bytes that want RAM or VRAM: every tensor but the Qwen MoE models' n-gram table
    with zipfile.ZipFile(path) as z:
        names = {e for m in ("manifest.txt", "vision.manifest.txt", "mtp.manifest.txt") if m in z.namelist()
                 for l in z.read(m).decode().splitlines() if l.startswith("t ") and not l.startswith("t per_layer_token_embd")
                 for e in l.split()[-1].split("+")}
        return sum(z.getinfo(n).file_size for n in names)


def digests(path):   # SHA-256 of the file and the SHA-1 of each torrent piece, in one read
    h, pieces = hashlib.sha256(), []
    with open(path, "rb") as f:
        while b := f.read(PIECE):
            h.update(b)
            pieces.append(hashlib.sha1(b).digest())
    return h.hexdigest(), b"".join(pieces)


def bencode(v):
    if isinstance(v, int):
        return b"i%de" % v
    if isinstance(v, (bytes, str)):
        b = v.encode() if isinstance(v, str) else v
        return b"%d:%s" % (len(b), b)
    if isinstance(v, list):
        return b"l" + b"".join(map(bencode, v)) + b"e"
    return b"d" + b"".join(bencode(k) + bencode(v[k]) for k in sorted(v)) + b"e"


def source(recipe):   # the GGUF a package repackages: its repo and file (without a shard's suffix)
    url = recipe["text"][0]["url"].split("huggingface.co/")[1]
    repo, rest = url.split("/resolve/")
    name = re.sub(r"-\d{5}-of-\d{5}$", "", rest.rsplit("/", 1)[1].removesuffix(".gguf"))
    return f"{repo} {name}"


def card(model, recipes, ns):
    lic = {"qfn": "license: other\nlicense_name: qwen-community-1.0\nlicense_link: LICENSE", "dsf": "license: mit", "glm": "license: mit"}.get(model, "license: apache-2.0")
    link = lambda r: "[{0}](https://huggingface.co/{0}) {1}".format(*source(r).split(" ", 1))
    rows = "\n".join(f"| {r['quant']} | `{r['name']}.flashbang.zip` | {link(r)} |" for r in recipes)
    mtp = {"dsf": " (a Q2_K DSpark drafter)", "ink": " (its Q8_0 DSpark drafter)", "glm": " (not run yet)"}.get(model, "")
    drafter = ""   # a DFlash2 drafter's credit (incoai's for Flash Next and GLM, RadixArk's for the 35B, z-lab's for the 27B)
    if "dflash" in recipes[0]:
        d, s = recipes[0]["dflash"], SOURCES[recipes[0]["dflash"]["source"]]
        repo, rev = s["repo"].split("huggingface.co/")[1].rstrip("/").split("/resolve/")
        how = f"its matrices as in `{d['quants']['name']}`" if "quants" in d else "its matrices converted to Q8_0"
        when = {"qfn": "by default from 0.8.9 on (`dflash`)", "glm": "by default (`dflash`)"}.get(model, "when `dflash` is on (MTP stays the default)")
        drafter = (f"\nThe packages also carry the DFlash2 drafter of [{repo}](https://huggingface.co/{repo}) (revision "
                   f"`{rev[:8]}`), {how}; Flashbang drafts with it {when}. Its license: {s['license']}.\n")
    return f"""---
{lic}
base_model: {BASE[model]}
tags: [flashbang]
---
# {REPOS[model].removesuffix('-Flashbang')} for Flashbang

Packages of [{BASE[model]}](https://huggingface.co/{BASE[model]}) for the Flashbang inference engine: each is one
uncompressed ZIP with the GGUF's tensor bytes as they are, the MTP layer{mtp}, the vision encoder, the tokenizer
and the chat template. The Flashbang app downloads them; a `.torrent` beside each uses this repository as its web seed.

| quant | package | repackages |
|---|---|---|
{rows}

The weights are those of the quantized GGUFs named above, under the license of the base model (LICENSE here).
{drafter}"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("which", help="a recipe, a model or all")
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--upload", action="store_true")
    ap.add_argument("--namespace", default="StuartRiffle")
    ap.add_argument("--hf", default="hf")
    a = ap.parse_args()
    cat = json.loads(CATALOG.read_text()) if CATALOG.exists() else {"packages": []}
    have = {p["key"]: p for p in cat["packages"]}
    keys = [k for k, r in SOURCES["models"].items() if a.which in (k, r["model"], "all")]

    def save(e):   # the catalog after each step, in the recipes' order
        have[e["key"]] = e
        order = list(SOURCES["models"])
        cat["packages"] = sorted(have.values(), key=lambda p: order.index(p["key"]))
        CATALOG.write_text(json.dumps(cat, indent=2) + "\n")

    for key in keys:
        r = SOURCES["models"][key]
        path = a.dir / f"{r['name']}.flashbang.zip"
        if not path.exists():
            print("missing", path)
            continue
        e = have.get(key, {})
        if e.get("size") != path.stat().st_size or not e.get("sha256"):
            print("hashing", path, flush=True)
            sha, pieces = digests(path)
            e = {"key": key, "file": path.name, "url": "", "size": path.stat().st_size, "sha256": sha, "core": core(path),
                 "source": source(r)}
            torrent = a.dir / (path.name + ".torrent")
            torrent.write_bytes(bencode({"info": {"name": path.name, "length": path.stat().st_size, "piece length": PIECE,
                                                  "pieces": pieces}, "url-list": [""], "created by": "flashbang"}))
            save(e)
        if a.upload and not e["url"]:
            repo = f"{a.namespace}/{REPOS[r['model']]}"
            work = a.dir / ".publish" / r["model"]
            work.mkdir(parents=True, exist_ok=True)
            (work / "README.md").write_text(card(r["model"], [s for s in SOURCES["models"].values() if s["model"] == r["model"]], a.namespace))
            (work / "LICENSE").write_bytes(urllib.request.urlopen(r["license"]["url"]).read())
            subprocess.run([a.hf, "repos", "create", repo, "--public", "--exist-ok"], check=True)
            subprocess.run([a.hf, "upload", repo, str(work), ".", "--commit-message", f"Card and license for {r['name']}"], check=True)
            subprocess.run([a.hf, "upload", repo, str(path), path.name, "--commit-message", f"Add {path.name}"], check=True)
            rev = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}"))["sha"]
            e["url"] = f"https://huggingface.co/{repo}/resolve/{rev}/{path.name}"
            torrent = a.dir / (path.name + ".torrent")   # its web seed: the pinned URL
            t = torrent.read_bytes().replace(b"8:url-listl0:e", b"8:url-listl" + bencode(e["url"]) + b"e")
            torrent.write_bytes(t)
            subprocess.run([a.hf, "upload", repo, str(torrent), torrent.name, "--commit-message", f"Add {torrent.name}"], check=True)
            save(e)
        print(key, e["size"], e["sha256"][:12], e["url"] or "(not uploaded)", flush=True)


if __name__ == "__main__":
    main()
