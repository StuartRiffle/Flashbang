import argparse, json, os, shutil, struct, subprocess, sys, tempfile, urllib.request, zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from export_gguf import digest_range, inspect_file
import histograms

HERE = Path(__file__).resolve().parent
SOURCES = json.loads((HERE / "model_sources.json").read_text())
MODELS = Path(os.environ.get("FLASHBANG_MODEL_PATH") or Path.home() / ".cache/flashbang/models")   # as the app
CHUNK = 8 << 20


def matches(path, source):
    return (path.is_file() and path.stat().st_size == source["size"] and
            digest_range(path, 0, source["size"]) == source["sha256"])


def download(source, dest, byte_range=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if matches(dest, source):
        return dest
    print("download", source["url"], flush=True)
    partial = dest.with_name(dest.name + ".part")
    if byte_range is None and shutil.which("aria2c"):
        subprocess.run(["aria2c", "-x", "16", "-s", "16", "-c", "--auto-file-renaming=false",
                        "--allow-overwrite=true", "--summary-interval=30", "--console-log-level=warn",
                        "--checksum=sha-256=" + source["sha256"], "-d", str(dest.parent), "-o", partial.name,
                        source["url"]], check=True)   # aria2 checks the SHA-256
    else:
        headers = {"Range": f"bytes={byte_range[0]}-{byte_range[1]}"} if byte_range else {}
        with urllib.request.urlopen(urllib.request.Request(source["url"], headers=headers), timeout=120) as r:
            if byte_range and (r.status != 206 or not r.headers.get("Content-Range", "").startswith(
                    f"bytes {byte_range[0]}-{byte_range[1]}/")):
                raise ValueError("server did not honor the MTP byte range")
            with partial.open("wb") as f:
                left = source["size"]
                while left:
                    b = r.read(min(left, CHUNK))
                    if not b:
                        raise ValueError(f"short download: {dest}")
                    f.write(b)
                    left -= len(b)
                if r.read(1):
                    raise ValueError(f"oversized download: {dest}")
        if not matches(partial, source):
            raise ValueError(f"SHA-256 mismatch: {partial}")
    partial.replace(dest)
    return dest


def find_local(source, folders):
    for folder in folders:
        for path in folder.rglob(source["name"]):
            print("check local", path, flush=True)
            if matches(path, source):
                return path
    return None


def mtp_gguf(dest, recipe):
    if matches(dest, recipe):
        return dest
    if "url" in recipe:   # a published drafter GGUF (DSF's DSpark), packed as it is
        return download(recipe, dest)
    src = dest.parent / "mtp-source"
    mtp = SOURCES["qfn_mtp"]
    for t in mtp["tensors"]:
        download(dict(url=mtp["repo"] + t["shard"], size=t["bytes"], sha256=t["sha256"]),
                 src / t["file"], (t["start"], t["end"]))
    (src / "mtp-manifest.json").write_text(json.dumps(mtp["tensors"]))
    subprocess.run([sys.executable, str(HERE / "mtp_pack.py"), "--src", str(src), "--out", str(dest)], check=True)
    if not matches(dest, recipe):
        raise ValueError("packed MTP differs from the known-good IQ4_NL GGUF")
    return dest


def entry(z, name, size):
    info = zipfile.ZipInfo(name)
    info.compress_type = zipfile.ZIP_STORED
    info.file_size = size
    # ZipFile adds 20 bytes for the ZIP64 local size fields. Pad tensor starts to a direct-I/O sector.
    pad = -(z.fp.tell() + 30 + len(name.encode("utf-8")) + 20 + 4) % 4096
    info.extra = struct.pack("<HH", 0xFB01, pad) + bytes(pad)
    return z.open(info, "w", force_zip64=True)


def add_group(z, paths, group, hashes, prefix="", borrowed=()):
    # prefix: before every tensor name of the group (DSF's DSpark drafter, whose names are its own blk.0 .. blk.2);
    # borrowed: shards of another set standing in for one of this set's (a source's "replaces")
    lines = ["root ."]
    names = set()
    template = None
    for index, path in enumerate(paths):
        source, tensors, stamp = inspect_file(path)
        meta = source["metadata"]
        if group == "text" and path not in borrowed and meta.get("split.count", {}).get("value", 1) != len(paths):
            raise ValueError("incomplete GGUF shard set")
        if index == 0:
            template = meta.get("tokenizer.chat_template", {}).get("value")
            for k, m in meta.items():
                v = m.get("value")
                vals = v if isinstance(v, list) else [v]
                if vals and all(isinstance(x, (int, float)) for x in vals):
                    lines.append(f"hp {k} " + " ".join(str(int(x) if isinstance(x, bool) else x) for x in vals))
        print("pack", path, len(tensors), "tensors", flush=True)
        for t in tensors:
            name, tn = group + "/" + t["file"], prefix + t["name"]
            if tn in names:
                raise ValueError(f"duplicate tensor: {tn}")
            names.add(tn)
            with entry(z, name, t["size_bytes"]) as out:
                hashes[name] = digest_range(path, t["source_offset"], t["size_bytes"], out)
            lines.append(f"t {tn} {t['extension']} {' '.join(map(str, t['shape']))} {name}")
        if stamp != (path.stat().st_size, path.stat().st_mtime_ns):
            raise ValueError(f"GGUF changed while packing: {path}")
    dense = any(n.endswith(".ffn_down.weight") for n in names)   # (the MoE models' experts are *_exps)
    if group == "text" and dense and not any("nextn.eh_proj.weight" in n for n in names):
        raise ValueError("dense GGUF is missing its MTP layer")
    manifest = "manifest.txt" if group == "text" else group + ".manifest.txt"
    z.writestr(manifest, "\n".join(lines) + "\n")
    return template


def verify(path, required):   # the layout; the tensors' SHA-256 are of the very bytes written (digest_range)
    with zipfile.ZipFile(path) as z, path.open("rb") as raw:
        if len(z.namelist()) != len(set(z.namelist())) or any(i.compress_type != zipfile.ZIP_STORED for i in z.infolist()):
            raise ValueError("archive must have unique, uncompressed entries")
        for name in required:
            z.getinfo(name)
        hashes = json.loads(z.read("sha256sums.json"))
        for info in z.infolist():
            if info.filename in hashes:
                raw.seek(info.header_offset + 26)
                nl, xl = struct.unpack("<HH", raw.read(4))
                if (info.header_offset + 30 + nl + xl) % 4096:
                    raise ValueError(f"unaligned tensor: {info.filename}")
            else:
                z.read(info)  # ZIP CRC checks the small assets and manifests.
    print("verified", path, flush=True)


def provenance(recipe):
    p = dict(model=recipe, assets=recipe.get("assets", SOURCES["assets"]))
    if recipe["model"] == "qfn":
        p["qfn_mtp"] = SOURCES["qfn_mtp"]
    return json.dumps(p, indent=2) + "\n"


def update_mtp(key, args):
    # an existing package's MTP group swapped for its recipe's in place: the entries before it stay where they are,
    # the ones after it (vision, assets, histograms) move up behind the new group
    recipe = SOURCES["models"][key]
    out = args.out / (recipe["name"] + ".flashbang.zip")
    gguf = find_local(recipe["mtp"], args.gguf_dir) or mtp_gguf(args.out / ".downloads" / key / recipe["mtp"]["name"], recipe["mtp"])
    with zipfile.ZipFile(out) as z:
        infos = z.infolist()
        cut = min(i.header_offset for i in infos if i.filename.startswith("mtp/"))
        keep = [i for i in infos if i.header_offset < cut]
        tail = [(i.filename, z.read(i)) for i in infos if i.header_offset > cut and not i.filename.startswith("mtp")]
        hashes = {k: v for k, v in json.loads(z.read("sha256sums.json")).items() if not k.startswith("mtp/")}
    old = out.with_name(out.name + ".tail")   # the bytes from the cut on, put back if this fails
    with out.open("rb") as f, old.open("wb") as b:
        f.seek(cut)
        shutil.copyfileobj(f, b, CHUNK)
    try:
        with out.open("r+b") as f:
            f.seek(cut)
            f.truncate()
            with zipfile.ZipFile(f, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
                z.filelist, z.NameToInfo = keep, {i.filename: i for i in keep}
                add_group(z, [gguf], "mtp", hashes, recipe["mtp"].get("prefix", ""))
                for name, b in tail:
                    if name in hashes:   # a tensor: aligned as packed
                        with entry(z, name, len(b)) as o:
                            o.write(b)
                    else:
                        z.writestr(name, provenance(recipe) if name == "sources.json" else
                                   json.dumps(hashes, indent=2) + "\n" if name == "sha256sums.json" else b)
        verify(out, ["manifest.txt", "mtp.manifest.txt", "sha256sums.json"])
    except BaseException:
        with out.open("r+b") as f, old.open("rb") as b:
            f.seek(cut)
            shutil.copyfileobj(b, f, CHUNK)
            f.truncate()
        raise
    finally:
        old.unlink(missing_ok=True)
    print(f"ready {out} ({out.stat().st_size / 1e9:.2f} GB)", flush=True)


def build(key, args):
    recipe = SOURCES["models"][key]
    out = args.out / (recipe["name"] + ".flashbang.zip")
    if out.exists():
        raise FileExistsError(f"already exists: {out}")
    work = args.out / ".downloads" / key
    work.mkdir(parents=True, exist_ok=True)
    groups = {}
    borrowed = set()
    for group in ("text", "mtp", "vision"):
        if group not in recipe:
            continue
        sources = recipe[group] if group != "mtp" else [recipe[group]]
        groups[group] = []
        with ThreadPoolExecutor(8) as ex:   # each local GGUF's check is a whole SHA-256 read: the shards in parallel
            local = list(ex.map(lambda s: find_local(s, args.gguf_dir), sources))
        for source, path in zip(sources, local):
            if path is None:
                dest = work / source["name"]
                path = mtp_gguf(dest, source) if group == "mtp" else download(source, dest)
            groups[group].append(path)
            if "replaces" in source:
                borrowed.add(path)
    # the front end's assets: the shared ones, or the recipe's own (an asset with "content" is that JSON, written as it is)
    asset_list = recipe.get("assets", SOURCES["assets"])
    assets = {s["name"]: (json.dumps(s["content"], indent=2) + "\n").encode() if "content" in s else
              download(s, args.out / ".downloads" / "assets" / (recipe["model"] if "assets" in recipe else "") / s["name"])
              for s in asset_list}
    assets["LICENSE"] = download(recipe["license"], args.out / ".downloads" / "assets" / recipe["model"] / "LICENSE")   # the model's
    need = sum(p.stat().st_size for ps in groups.values() for p in ps) + (128 << 20)
    if shutil.disk_usage(args.out).free < need:
        raise OSError(f"need about {need / 1e9:.1f} GB free for the archive")
    with tempfile.NamedTemporaryFile(dir=args.out, prefix=out.name + ".", suffix=".partial.zip", delete=False) as f:
        temp = Path(f.name)
    try:
        hashes = {}
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
            for group, paths in groups.items():
                template = add_group(z, paths, group, hashes, recipe[group].get("prefix", "") if group == "mtp" else "", borrowed)
                if group == "text" and recipe.get("gguf_template"):
                    if not template:
                        raise ValueError("GGUF has no chat template")
                    z.writestr("chat_template.jinja", template)
            for name, path in assets.items():
                if name != "chat_template.jinja" or not recipe.get("gguf_template"):
                    z.writestr(name, path if isinstance(path, bytes) else path.read_bytes())
            z.writestr("sources.json", provenance(recipe))
            z.writestr("sha256sums.json", json.dumps(hashes, indent=2) + "\n")
        histograms.add(temp)
        verify(temp, ["manifest.txt", *(g + ".manifest.txt" for g in groups if g != "text"), "chat_template.jinja", *assets])
        temp.rename(out)
    finally:
        temp.unlink(missing_ok=True)
    if not args.keep_gguf:
        # Only our private download directory; borrowed GGUFs are never deleted.
        for path in work.rglob("*"):
            if path.is_file() and path.resolve().is_relative_to(work.resolve()):
                path.unlink()
    print(f"ready {out} ({out.stat().st_size / 1e9:.2f} GB)", flush=True)


def main():
    ap = argparse.ArgumentParser(description="Build one stored ZIP per model, including MTP, vision and frontend assets.")
    models = sorted({r["model"] for r in SOURCES["models"].values()})
    ap.add_argument("model", choices=[*SOURCES["models"], *models, "all"], help="a recipe (<model>-q2 / -q3 / -q4), a model (its quants) or all")
    ap.add_argument("--out", type=Path, default=MODELS, help=f"where the packages go (default {MODELS})")
    ap.add_argument("--gguf-dir", type=Path, action="append", default=[], help="reuse matching local GGUFs (searched recursively, never deleted)")
    ap.add_argument("--keep-gguf", action="store_true", help="keep downloaded GGUFs and MTP intermediates after successful verification")
    ap.add_argument("--update-mtp", action="store_true", help="swap an existing package's MTP group for the recipe's, in place")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for key in [k for k, r in SOURCES["models"].items() if args.model in (k, r["model"], "all")]:
        (update_mtp if args.update_mtp else build)(key, args)


if __name__ == "__main__":
    main()
