# GPU kernel x-ray, static side (TUNING.md): resource use and SASS of the engine's kernels, from the compiled objects.
#   python tool/sass.py --list                 every kernel: registers, shared and local (spill) bytes, by object
#   python tool/sass.py k_attn [--count]       the SASS of kernels whose demangled name contains the pattern
#                                              (--count: instruction mix instead of the listing)
#   --obj FILE ...                             other objects (default: the runtime's ops and fbcu objects)
import argparse, collections, glob, os, re, shutil, subprocess, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
WIN = os.name == "nt"
DEF = ([R / "build" / "ops.obj", R / "build" / "fbcu_rt.obj"] if WIN else
       [R / "build" / "rt" / "ops.o", R / "build" / "rt" / "fbcu_rt.o"])


def tool(name):   # cuobjdump / cu++filt: PATH, else the newest CUDA toolkit (they read sm_86 code of any version)
    p = shutil.which(name)
    if p:
        return p
    roots = sorted(glob.glob(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v*\bin" if WIN else "/usr/local/cuda*/bin"))
    for r in reversed(roots):
        q = Path(r) / (name + (".exe" if WIN else ""))
        if q.exists():
            return str(q)
    sys.exit(f"{name} not found (install a CUDA toolkit)")


ap = argparse.ArgumentParser()
ap.add_argument("pattern", nargs="?")
ap.add_argument("--list", action="store_true")
ap.add_argument("--count", action="store_true")
ap.add_argument("--obj", nargs="*")
a = ap.parse_args()
objs = [Path(o) for o in a.obj] if a.obj else [o for o in DEF if o.exists()]
dump, filt = tool("cuobjdump"), tool("cu++filt")


def demangle(names):
    if not names:
        return {}
    out = subprocess.run([filt], input="\n".join(names), capture_output=True, text=True).stdout.splitlines()
    return dict(zip(names, out))


if a.list or not a.pattern:
    for o in objs:
        txt = subprocess.run([dump, "-res-usage", str(o)], capture_output=True, text=True).stdout
        rows = re.findall(r"Function (\S+):\s*\n?\s*REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)", txt)
        dm = demangle([r[0] for r in rows])
        print(f"{o.name}: {len(rows)} kernels   (REG per thread, STACK / SHARED / LOCAL bytes; LOCAL > 0 means spills)")
        for name, reg, stack, shared, local in sorted(rows, key=lambda r: dm[r[0]]):
            print(f"  {reg:>4} reg {stack:>5} stack {shared:>6} shared {local:>5} local  {dm[name][:150]}")
    sys.exit()
for o in objs:
    txt = subprocess.run([dump, "-sass", str(o)], capture_output=True, text=True).stdout
    parts = re.split(r"\n(?=\s*Function : )", txt)
    names = [re.match(r"\s*Function : (\S+)", p).group(1) for p in parts if re.match(r"\s*Function : ", p)]
    dm = demangle(names)
    for p in parts:
        m = re.match(r"\s*Function : (\S+)", p)
        if not m or a.pattern not in dm.get(m.group(1), m.group(1)):
            continue
        print(f"===== {o.name}: {dm[m.group(1)]}")
        if a.count:
            ops = collections.Counter(re.findall(r"/\*[0-9a-f]{4,}\*/\s+(?:@!?U?P\w+\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)", p))
            for op, n in ops.most_common(40):
                print(f"  {n:>6}  {op}")
            print(f"  {sum(ops.values()):>6}  instructions")
        else:
            print(p)
