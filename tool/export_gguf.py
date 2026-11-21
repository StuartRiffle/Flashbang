#!/usr/bin/env python3
"""Lossless tensor-byte export from a complete GGUF/shard set. Python 3.10+."""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import struct
import sys
import tempfile

try:
    import yaml
    from gguf import GGUFReader, GGMLQuantizationType, GGUFValueType
    from gguf.constants import GGML_QUANT_SIZES
except ImportError as exc:
    raise SystemExit("Install dependencies: python -m pip install -U gguf PyYAML") from exc

# tensor types this project writes that the gguf package does not know (id: name, block elements, block bytes; as
# src/common.h), registered only where the package lacks them
CUSTOM_TYPES = {42: ("Q2_0", 64, 18)}
for _id, (_name, _block, _bytes) in CUSTOM_TYPES.items():
    if _id not in GGMLQuantizationType._value2member_map_:
        _m = int.__new__(GGMLQuantizationType, _id)
        _m._name_, _m._value_ = _name, _id
        GGMLQuantizationType._value2member_map_[_id] = _m
        GGMLQuantizationType._member_map_[_name] = _m
        GGML_QUANT_SIZES[_m] = (_block, _bytes)

FORMAT = "gguf-raw-tree-v2"
CHUNK = 8 * 1024 * 1024
SHARD = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$", re.I)
EXTENSIONS = {"F32": "fp32", "F16": "fp16", "F64": "fp64", "BF16": "bf16",
              "I8": "int8", "I16": "int16", "I32": "int32", "I64": "int64"}


def fail(message):
    raise ValueError(message)


class Dumper(yaml.SafeDumper):
    pass


# Lists of scalars (shapes, layer indices) on one line.
Dumper.add_representer(list, lambda d, v: d.represent_sequence(
    "tag:yaml.org,2002:seq", v, flow_style=all(not isinstance(x, (list, dict)) for x in v)))


def digest_range(path, offset, size, output=None):
    """Bounded memory; never view floating-point data through NumPy."""
    h = hashlib.sha256()
    with Path(path).open("rb") as src:
        src.seek(offset)
        while size:
            data = src.read(min(size, CHUNK))
            if not data:
                fail(f"Unexpected EOF in {path}")
            h.update(data)
            if output is not None:
                output.write(data)
            size -= len(data)
    return h.hexdigest()


def safe_component(text):
    # Reversible UTF-8 percent encoding, including %, slash, backslash and dot.
    # Dots between name components are restored by tensor_path().
    return "".join(chr(b) if (48 <= b <= 57 or 65 <= b <= 90 or
                              97 <= b <= 122 or b in (45, 95)) else f"%{b:02X}"
                   for b in text.encode("utf-8")) or "%EMPTY"


def tensor_path(name, extension):
    parts = name.split(".")
    # Keep the entire remaining tensor name, including .weight/.bias.
    if len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit():
        prefix = ["blk", safe_component(parts[1])]
        parts = parts[2:]
    else:
        prefix = ["global"]
    leaf = ".".join(map(safe_component, parts)) + "." + extension
    # Windows reserved device filenames are unsafe even with an extension.
    if re.fullmatch(r"(?i)(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", leaf.split('.')[0]):
        leaf = "%" + f"{ord(leaf[0]):02X}" + leaf[1:]
    return "/".join(prefix + [leaf])


def discover(inputs):
    paths = [Path(p).expanduser().resolve(strict=True) for p in inputs]
    if len(paths) == 1:
        m = SHARD.match(paths[0].name)
        if m:
            total = int(m[3])
            if not 1 <= total <= 99999:
                fail("Invalid shard count in filename")
            paths = [paths[0].with_name(f"{m[1]}-{i:05d}-of-{total:05d}.gguf")
                     for i in range(1, total + 1)]
    if len(set(paths)) != len(paths):
        fail("Duplicate input files")
    for p in paths:
        if not p.is_file():
            fail(f"Missing GGUF shard: {p}")
    return paths


def decoded_metadata(field):
    """Decode GGUF values ourselves to retain empty/nested array element types."""
    raw = b"".join(p.tobytes() for p in field.parts)
    # Scalar parts already carry source byte order; raw is original file bytes.
    return raw


def parse_value(raw, pos, type_id, endian):
    kind = GGUFValueType(type_id).name
    def unpack(fmt):
        nonlocal pos
        n = struct.calcsize(fmt)
        v = struct.unpack_from(endian + fmt, raw, pos)[0]
        pos += n
        return v
    formats = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
               7: "?", 10: "Q", 11: "q", 12: "d"}
    if type_id in formats:
        return {"type": kind, "value": unpack(formats[type_id])}, pos
    if type_id == 8:
        n = unpack("Q")
        data = raw[pos:pos+n]
        if len(data) != n:
            fail("Truncated metadata string")
        pos += n
        try:
            value = data.decode("utf-8")
        except UnicodeDecodeError:
            return {"type": kind, "encoding": "base64", "value": base64.b64encode(data).decode()}, pos
        return {"type": kind, "value": value}, pos
    if type_id == 9:
        sub_type, count = unpack("I"), unpack("Q")
        values = []
        for _ in range(count):
            item, pos = parse_value(raw, pos, sub_type, endian)
            # Strings with non-UTF8 contents and nested arrays need explicit tags.
            values.append(item if sub_type == 9 or "encoding" in item else item["value"])
        return {"type": kind, "element_type": GGUFValueType(sub_type).name,
                "value": values}, pos
    fail(f"Unsupported metadata type {type_id}")


def inspect_file(path):
    stat = path.stat()
    try:
        reader = GGUFReader(path, mode="r")
    except Exception as exc:
        fail(f"Cannot read {path}: {exc}. For a new quantization, upgrade the gguf package; no tensors were skipped.")
    try:
        endian_name = "little" if reader.endianess.name == "LITTLE" else "big"
        endian = "<" if endian_name == "little" else ">"
        metadata, raw_entries = {}, []
        # Only on-disk KV entries; GGUFReader injects three synthetic header fields.
        for key, field in reader.fields.items():
            if field.offset < 24:
                continue
            raw = decoded_metadata(field)
            name_len = struct.unpack_from(endian + "Q", raw)[0]
            type_pos = 8 + name_len
            type_id = struct.unpack_from(endian + "I", raw, type_pos)[0]
            value, end = parse_value(raw, type_pos + 4, type_id, endian)
            if end != len(raw):
                fail(f"Metadata size mismatch: {key}")
            metadata[key] = value
            raw_entries.append(raw)
        raw_kv = b"".join(raw_entries)
        expected_kv = int(reader.fields["GGUF.kv_count"].contents())
        if expected_kv != len(metadata):
            fail(f"Metadata count mismatch in {path}")
        source = {
            "filename": path.name, "size_bytes": stat.st_size,
            "gguf_version": int(reader.fields["GGUF.version"].contents()),
            "byte_order": endian_name, "alignment": int(reader.alignment),
            "tensor_data_offset": int(reader.data_offset),
            "tensor_count": int(reader.fields["GGUF.tensor_count"].contents()),
            "metadata_count": expected_kv, "metadata": metadata,
            "metadata_raw": raw_kv,
            "metadata_sha256": hashlib.sha256(raw_kv).hexdigest(),
        }
        tensors = []
        for t in reader.tensors:
            shape = [int(n) for n in t.shape]
            if not shape or any(n <= 0 for n in shape):
                fail(f"Invalid tensor shape: {t.name}: {shape}")
            elements = math.prod(shape)
            block, size = map(int, GGML_QUANT_SIZES[t.tensor_type])
            if shape[0] % block:
                fail(f"Quantization block does not divide first dimension: {t.name}")
            nbytes = elements // block * size
            offset = int(t.data_offset)
            if nbytes != int(t.n_bytes) or nbytes != int(t.data.nbytes):
                fail(f"Tensor byte-size mismatch: {t.name}")
            if offset < reader.data_offset or offset + nbytes > stat.st_size:
                fail(f"Tensor outside source file: {t.name}")
            if (offset - reader.data_offset) % reader.alignment:
                fail(f"Unaligned tensor: {t.name}")
            quant = t.tensor_type.name
            extension = EXTENSIONS.get(quant, quant.lower())
            tensors.append({
                "name": t.name, "file": tensor_path(t.name, extension),
                "shape": shape, "numpy_shape": list(reversed(shape)),
                "ggml_type": quant, "ggml_type_id": int(t.tensor_type),
                "extension": extension, "elements": elements, "size_bytes": nbytes,
                "quantization_block_elements": block, "quantization_block_bytes": size,
                "source_offset": offset,
                "source_relative_offset": offset - int(reader.data_offset),
            })
        if len(tensors) != source["tensor_count"]:
            fail(f"Tensor count mismatch in {path}")
        ordered = sorted(tensors, key=lambda t: t["source_offset"])
        for a, b in zip(ordered, ordered[1:]):
            if a["source_offset"] + a["size_bytes"] > b["source_offset"]:
                fail(f"Overlapping tensors: {a['name']} and {b['name']}")
        return source, tensors, (stat.st_size, stat.st_mtime_ns)
    finally:
        # No mmap-backed objects escape this function.
        reader.data._mmap.close()


def metadata_value(source, key, default=None):
    return source["metadata"].get(key, {}).get("value", default)


def plan(inputs):
    paths = discover(inputs)
    records = [(p, *inspect_file(p)) for p in paths]
    counts = [metadata_value(s, "split.count", 1) for _, s, _, _ in records]
    if any(c != len(records) for c in counts):
        fail(f"Incomplete or mixed shard set: split.count={counts}, supplied={len(records)}")
    if len(records) > 1:
        numbers = [metadata_value(s, "split.no") for _, s, _, _ in records]
        if any(type(n) is not int for n in numbers) or sorted(numbers) != list(range(len(records))):
            fail("split.no must cover every shard exactly once (zero-based)")
        records.sort(key=lambda r: metadata_value(r[1], "split.no"))
        for key in ("general.architecture", "general.name"):
            values = {str(metadata_value(s, key)) for _, s, _, _ in records
                      if key in s["metadata"]}
            if len(values) > 1:
                fail(f"Mixed models: conflicting {key}")
    sources, tensors, paths, stamps = [], [], [], []
    names, files = set(), set()
    for i, (path, source, ts, stamp) in enumerate(records):
        # Standard shard filenames must agree with embedded shard metadata.
        m = SHARD.match(path.name)
        if m and (int(m[3]) != len(records) or int(m[2]) != i + 1):
            fail(f"Shard filename/metadata disagreement: {path}")
        sources.append(source)
        paths.append(path)
        stamps.append(stamp)
        for t in ts:
            if t["name"] in names or t["file"].casefold() in files:
                fail(f"Duplicate tensor name or filesystem path collision: {t['name']}")
            names.add(t["name"])
            files.add(t["file"].casefold())
            t["source_index"] = i
            tensors.append(t)
    for s in sources:
        total = metadata_value(s, "split.tensors.count")
        if total is not None and total != len(tensors):
            fail(f"Incomplete tensor set: expected {total}, got {len(tensors)}")
    # Raw KV records and large tokenizer arrays go to side files; metadata keeps a stub.
    extra, tokens = {}, {}
    for i, s in enumerate(sources):
        extra[f"metadata.{i}.bin"] = s.pop("metadata_raw")
        s["metadata_raw_file"] = f"metadata.{i}.bin"
        for key, value in s["metadata"].items():
            if key.startswith("tokenizer.") and value["type"] == "ARRAY":
                if key in tokens:
                    fail(f"Tokenizer key in multiple shards: {key}")
                tokens[key] = value["value"]
                s["metadata"][key] = {"type": "ARRAY", "element_type": value["element_type"],
                                      "count": len(value["value"]), "file": "tokens.json"}
    if tokens:
        extra["tokens.json"] = json.dumps(tokens, ensure_ascii=False, indent=0).encode("utf-8")
    # One entry per tensor class: shape once, layers grouped by quantization type.
    types, glob, blk = {}, {}, {}
    for t in tensors:
        types[t["ggml_type"]] = {"id": t["ggml_type_id"], "extension": t["extension"],
                                 "block_elements": t["quantization_block_elements"],
                                 "block_bytes": t["quantization_block_bytes"]}
        parts = t["name"].split(".")
        if len(parts) >= 3 and parts[0] == "blk" and parts[1].isdigit():
            c = blk.setdefault(".".join(parts[2:]), {"shape": t["shape"], "layers": {}})
            if c["shape"] != t["shape"]:
                fail(f"Shape differs from other layers: {t['name']}")
            c["layers"].setdefault(t["ggml_type"], []).append(int(parts[1]))
        else:
            glob[t["name"]] = {"shape": t["shape"], "type": t["ggml_type"]}
    config = {
        "format": FORMAT, "exporter_version": "2.0.0",
        "gguf_python_version": importlib.metadata.version("gguf"),
        "storage": {"tensor_headers": False, "tensor_padding": False,
                    "encoding": "original GGML bytes; no transpose, conversion or dequantization",
                    "shape_order": "GGUF ne[0] first (fastest varying); reverse for NumPy",
                    "byte_order": "preserved per source; see sources[].byte_order",
                    "tensor_files": "blk.<n>.<class> -> blk/<n>/<class>.<ext>, others -> global/<name>.<ext>",
                    "metadata_raw": "metadata.<i>.bin: exact ordered GGUF KV records of source i, excluding header",
                    "tokens": "tokenizer.* arrays are stored in tokens.json",
                    "checksums": "sha256sums.txt covers every file except config.yaml",
                    "quantization_note": "block scales, minima and packed values are part of each blob"},
        "tensor_count": len(tensors), "total_tensor_bytes": sum(t["size_bytes"] for t in tensors),
        "sources": sources,
        "types": dict(sorted(types.items(), key=lambda kv: kv[1]["id"])),
        "tensors": {"global": glob, "blk": blk},
    }
    return config, tensors, extra, paths, stamps


def tensor_files(config):
    types, out = config["types"], {}
    def add(name, shape, kind):
        t = types[kind]
        out[tensor_path(name, t["extension"])] = math.prod(shape) // t["block_elements"] * t["block_bytes"]
    for name, c in config["tensors"]["global"].items():
        add(name, c["shape"], c["type"])
    for cls, c in config["tensors"]["blk"].items():
        for kind, layers in c["layers"].items():
            for n in layers:
                add(f"blk.{n}.{cls}", c["shape"], kind)
    return out


def check_unchanged(paths, stamps):
    for path, stamp in zip(paths, stamps):
        st = path.stat()
        if (st.st_size, st.st_mtime_ns) != stamp:
            fail(f"Source changed while exporting/verifying: {path}")


def blob_path(root, relative):
    p = PurePosixPath(relative)
    if p.is_absolute() or ".." in p.parts or "\\" in relative:
        fail(f"Unsafe blob path: {relative}")
    candidate = root.joinpath(*p.parts)
    if not candidate.resolve().is_relative_to(root.resolve()):
        fail(f"Blob escapes output directory: {relative}")
    return candidate


def verify(root, inputs=None):
    root = Path(root).resolve()
    with (root / "config.yaml").open(encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if config.get("format") != FORMAT:
        fail("Unrecognized config format")
    lines = (root / "sha256sums.txt").read_text(encoding="utf-8").splitlines()
    sums = {rel: h for h, rel in (line.split("  ", 1) for line in lines)}
    sizes = tensor_files(config)
    if len(sizes) != config["tensor_count"]:
        fail("Manifest tensor count / names mismatch")
    if sum(sizes.values()) != config["total_tensor_bytes"]:
        fail("Manifest total byte count mismatch")
    if not sizes.keys() <= sums.keys():
        fail("Tensor files missing from sha256sums.txt")
    for source in config["sources"]:
        if sums.get(source["metadata_raw_file"]) != source["metadata_sha256"]:
            fail("Raw metadata checksum mismatch")
    for rel, h in sums.items():
        p = blob_path(root, rel)
        if p.is_symlink() or not p.is_file() or p.stat().st_size != sizes.get(rel, p.stat().st_size):
            fail(f"Missing, linked or wrong-size file: {rel}")
        if digest_range(p, 0, p.stat().st_size) != h:
            fail(f"Checksum mismatch: {rel}")
    expected = set(sums) | {"config.yaml", "sha256sums.txt"}
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() or p.is_symlink()}
    if actual != expected:
        fail(f"Unexpected/missing files: {sorted(actual ^ expected)[:10]}")
    if inputs:
        original, tensors, extra, paths, stamps = plan(inputs)
        # Ignore gguf package version; compare all source facts and tensor descriptors.
        for key in ("sources", "types", "tensors", "tensor_count", "total_tensor_bytes"):
            # YAML normalizes NaNs; serialized comparison gives stable NaN equality.
            if yaml.safe_dump(original[key], sort_keys=True) != yaml.safe_dump(config[key], sort_keys=True):
                fail(f"Source comparison failed: {key}")
        for rel, data in extra.items():
            if hashlib.sha256(data).hexdigest() != sums.get(rel):
                fail(f"Source comparison failed: {rel}")
        for t in tensors:
            if digest_range(paths[t["source_index"]], t["source_offset"], t["size_bytes"]) != sums[t["file"]]:
                fail(f"Source tensor checksum mismatch: {t['name']}")
        check_unchanged(paths, stamps)
    print(f"Verified {len(sizes)} tensors, {config['total_tensor_bytes']:,} bytes"
          + (" against source GGUFs." if inputs else "."))


def export(inputs, output, readback=False, dry_run=False):
    config, tensors, extra, paths, stamps = plan(inputs)
    total = config["total_tensor_bytes"]
    print(f"{len(paths)} source(s); {config['tensor_count']} tensors; {total:,} bytes ({total/2**30:.2f} GiB)")
    if dry_run:
        for s in config["sources"]:
            print(f"  {s['filename']}: {s['tensor_count']} tensors, {s['metadata_count']} metadata keys")
        return
    dest = Path(output).expanduser().absolute()
    if dest.exists() or dest.is_symlink():
        fail(f"Destination already exists; choose a new directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(dest.parent).free < total:
        fail(f"Insufficient free disk space; tensor payload alone requires {total:,} bytes")
    stage = Path(tempfile.mkdtemp(prefix=f".{dest.name}.partial-", dir=dest.parent))
    try:
        sums = []
        for i, t in enumerate(tensors, 1):
            target = blob_path(stage, t["file"])
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as dst:
                h = digest_range(paths[t["source_index"]], t["source_offset"], t["size_bytes"], dst)
            sums.append(f"{h}  {t['file']}\n")
            print(f"[{i}/{config['tensor_count']}] {t['file']}  {t['size_bytes']:,} bytes", flush=True)
        check_unchanged(paths, stamps)
        for rel, data in extra.items():
            with (stage / rel).open("xb") as f:
                f.write(data)
            sums.append(f"{hashlib.sha256(data).hexdigest()}  {rel}\n")
        with (stage / "sha256sums.txt").open("xb") as f:
            f.write("".join(sums).encode("utf-8"))
        with (stage / "config.yaml").open("x", encoding="utf-8") as f:
            yaml.dump(config, f, Dumper=Dumper, sort_keys=False, allow_unicode=True, width=120)
        if readback:
            verify(stage)
        # Reserve the destination exclusively, then move into that empty directory.
        # Refuse to overwrite even if a competing export created it during copying.
        dest.mkdir()
        try:
            for child in stage.iterdir():
                child.rename(dest / child.name)
        except BaseException:
            shutil.rmtree(dest)
            raise
        stage.rmdir()
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    print(f"Exported to {dest}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    ex = sub.add_parser("export", help="Export all tensors; discover standard split filenames automatically")
    ex.add_argument("inputs", nargs="+", help="One GGUF / one standard shard, or all explicitly named shards")
    ex.add_argument("-o", "--output", required=True, help="New output directory (never overwritten)")
    ex.add_argument("--verify", action="store_true", help="Read back every exported blob and check SHA-256")
    ex.add_argument("--dry-run", action="store_true", help="Validate inventory and show sizes without exporting")
    ve = sub.add_parser("verify", help="Check all blobs and optionally compare the original GGUF inventory and bytes")
    ve.add_argument("directory")
    ve.add_argument("--source", nargs="+", help="Original GGUF or complete shard set")
    args = parser.parse_args(argv)
    try:
        if args.command == "export":
            export(args.inputs, args.output, args.verify, args.dry_run)
        else:
            verify(args.directory, args.source)
    except (ValueError, OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted; incomplete export cleaned up.", file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
