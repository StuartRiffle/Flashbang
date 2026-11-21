# config.yaml of a gguf-raw-tree -> manifest.txt, a line format the C++ side reads without a YAML/JSON parser:
#   hp <key> <numbers...>                         numeric metadata (scalars and arrays)
#   t <name> <type> <ne0> [ne1 [ne2]] <path>      tensors, path relative to the tree (first line: root <tree>)
# usage: python tool/manifest.py <tree dir> <out.txt>
import sys
from pathlib import Path
import yaml


def main():
    root = Path(sys.argv[1])
    cfg = yaml.safe_load((root / "config.yaml").read_text(encoding="utf-8"))
    ext = {k: v["extension"] for k, v in cfg["types"].items()}
    out = [f"root {root.resolve().as_posix()}"]
    for key, m in cfg["sources"][0]["metadata"].items():
        v = m.get("value")
        vals = v if isinstance(v, list) else [v]
        if vals and all(isinstance(x, (int, float)) for x in vals):
            out.append(f"hp {key} " + " ".join(str(int(x) if isinstance(x, bool) else x) for x in vals))
    for name, t in cfg["tensors"]["global"].items():
        e = ext[t["type"]]
        out.append(f"t {name} {e} {' '.join(map(str, t['shape']))} global/{name}.{e}")
    for cls, t in cfg["tensors"]["blk"].items():
        for typ, layers in t["layers"].items():
            e = ext[typ]
            for L in layers:
                out.append(f"t blk.{L}.{cls} {e} {' '.join(map(str, t['shape']))} blk/{L}/{cls}.{e}")
    Path(sys.argv[2]).write_text("\n".join(out) + "\n", encoding="utf-8")
    print(len(out), "lines ->", sys.argv[2])


if __name__ == "__main__":
    main()
