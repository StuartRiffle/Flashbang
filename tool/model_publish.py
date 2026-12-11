# Packages into the app's catalog (fe/catalog.json) and, with --upload, onto the Hugging Face Hub: one public model
# repo per model (<namespace>/<repo>, e.g. Qwen3.8-Flash-Next-Flashbang) with its card, its license and, per package,
# the .flashbang.zip. The catalog pins each package's URL to the
# revision that uploaded it and carries its size, SHA-256 and the bytes that want RAM or VRAM for full speed. A patch
# (tool/patch_zip.py: a package's abliterated variant) goes in the catalog under its own key and into its model's
# repository beside the packages, the card's section on the variants listing it.
#   python tool/model_publish.py <recipe|patch|model|all> --dir <packages> [--upload --namespace <user>]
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


def core(path):   # tensor bytes that want RAM or VRAM: every tensor but the Qwen MoE models' n-gram table
    with zipfile.ZipFile(path) as z:
        names = {e for m in ("manifest.txt", "vision.manifest.txt", "mtp.manifest.txt") if m in z.namelist()
                 for l in z.read(m).decode().splitlines() if l.startswith("t ") and not l.startswith("t per_layer_token_embd")
                 for e in l.split()[-1].split("+")}
        return sum(z.getinfo(n).file_size for n in names)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(16 << 20):
            h.update(b)
    return h.hexdigest()


def patched_core(path, base):   # a patch's: its package's, with the tensors it replaces swapped for its own
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(base) as b:
        mine = {p[1]: sum(z.getinfo(e).file_size for e in p[-1].split("+")) for p in
                (l.split() for l in z.read("patch.manifest.txt").decode().splitlines()) if p[:1] == ["t"]}
        theirs = {p[1]: sum(b.getinfo(e).file_size for e in p[-1].split("+")) for p in
                  (l.split() for l in b.read("manifest.txt").decode().splitlines()) if p[:1] == ["t"] and p[1] in mine}
    return core(base) + sum(mine.values()) - sum(theirs.values())


def source(recipe):   # the GGUF a package repackages (a patch: those it takes its tensors from): repo and files (without shard suffixes)
    names = []
    for s in recipe["text"][:1] if "text" in recipe else recipe["from"]:
        repo, rest = s["url"].split("huggingface.co/")[1].split("/resolve/")
        name = re.sub(r"-\d{5}-of-\d{5}$", "", rest.rsplit("/", 1)[1].removesuffix(".gguf"))
        names += [name] if name not in names else []
    return f"{repo} {', '.join(names)}"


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
and the chat template. The Flashbang app downloads them.

| quant | package | repackages |
|---|---|---|
{rows}

The weights are those of the quantized GGUFs named above, under the license of the base model (LICENSE here).
{drafter}{variants(model)}"""


def variants(model):   # the card's section on a model's patches (abliterated variants), if it has any
    recipes = [r for r in SOURCES.get("patches", {}).values() if r["model"] == model]
    if not recipes:
        return ""
    rows = "\n".join(f"| {SOURCES['models'][r['base']]['quant']} | `{r['name']}.flashbang.zip` | `{SOURCES['models'][r['base']]['name']}.flashbang.zip` | {source(r)} |"
                     for r in recipes)
    abouts = {}   # what each is, with the quants it is so for
    for r in recipes:
        abouts.setdefault(r["about"], []).append(SOURCES["models"][r["base"]]["quant"])
    about = "\n\n".join((f"{', '.join(q)}: " if len(abouts) > 1 else "") + f"{t}." for t, q in abouts.items())
    return f"""
## Abliterated variants

The `-Abliterated` files are patches over the packages: each holds the tensors an abliteration changes, at the quant's
own types, and Flashbang reads them in place of the package's as the model loads (its Model page offers them under
each package; downloading one downloads its package too). The engine checks that each replaces the very tensor it was
made for.

{about}

| quant | patch | over | tensors from |
|---|---|---|---|
{rows}

**The variants' refusals are removed: they have no built-in guardrails and will answer requests the stock model
declines.** Use them where you can supply your own moderation. Their weights are under the license of the base model.
"""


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
    recipes = {**SOURCES["models"], **SOURCES.get("patches", {})}
    keys = [k for k, r in recipes.items() if a.which in (k, r["model"], "all")]

    def save(e):   # the catalog after each step, in the recipes' order
        have[e["key"]] = e
        order = list(recipes)
        cat["packages"] = sorted(have.values(), key=lambda p: order.index(p["key"]))
        CATALOG.write_text(json.dumps(cat, indent=2) + "\n")

    for key in keys:
        r = recipes[key]
        patch = "base" in r
        path = a.dir / f"{r['name']}.flashbang.zip"
        if not path.exists():
            print("missing", path)
            continue
        e = have.get(key, {})
        if e.get("size") != path.stat().st_size or not e.get("sha256"):
            print("hashing", path, flush=True)
            sha = sha256(path)
            base = a.dir / f"{SOURCES['models'][r['base']]['name']}.flashbang.zip" if patch else None
            e = {"key": key, "file": path.name, "url": "", "size": path.stat().st_size, "sha256": sha,
                 "core": patched_core(path, base) if patch else core(path), "source": source(r)}
            if patch:
                e.update(base=r["base"], variant=r["variant"], about=r["about"])
            save(e)
        if a.upload and not e["url"]:
            repo = f"{a.namespace}/{REPOS[r['model']]}"
            work = a.dir / ".publish" / r["model"]
            work.mkdir(parents=True, exist_ok=True)
            (work / "README.md").write_text(card(r["model"], [s for s in SOURCES["models"].values() if s["model"] == r["model"]], a.namespace))
            (work / "LICENSE").write_bytes(urllib.request.urlopen((SOURCES["models"][r["base"]] if patch else r)["license"]["url"]).read())
            subprocess.run([a.hf, "repos", "create", repo, "--public", "--exist-ok"], check=True)
            subprocess.run([a.hf, "upload", repo, str(work), ".", "--commit-message", f"Card and license for {r['name']}"], check=True)
            subprocess.run([a.hf, "upload", repo, str(path), path.name, "--commit-message", f"Add {path.name}"], check=True)
            rev = json.load(urllib.request.urlopen(f"https://huggingface.co/api/models/{repo}"))["sha"]
            e["url"] = f"https://huggingface.co/{repo}/resolve/{rev}/{path.name}"
            save(e)
        print(key, e["size"], e["sha256"][:12], e["url"] or "(not uploaded)", flush=True)


if __name__ == "__main__":
    main()
