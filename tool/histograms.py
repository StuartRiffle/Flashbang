# Each tensor's sorted values (the engine's --mode histograms) drawn as "<tensor entry>.png" beside it in the model ZIP,
# with the stats in its "stats" text chunk: the Tensors page's tensor pop-up shows these instead of reading the tensor.
# python tool/histograms.py <model>.flashbang.zip  (an existing archive; tool/model_zip.py runs it on new ones)
import io, json, math, re, subprocess, sys, zipfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, PngImagePlugin

HERE = Path(__file__).resolve().parent
S = 2                      # pixels per CSS pixel of the pop-up
W, H = 682 * S, 341 * S
PALETTE = ["#b56ad7", "#ad6dc4", "#ca739c", "#629edc", "#49bda6", "#b6af60", "#d69a63", "#bbb8c9"]   # as ui/tensors.js
INK, FAINT = "#a9b6d3", "#1b2331"


def color(ext):
    m = re.search(r"\d+", ext)
    b = int(m.group()) if m else 8
    return "#7b7f95" if b >= 32 else "#9aa0b8" if b >= 16 else PALETTE[min(8, b) - 1]


def ticks(lo, hi, count=5):
    raw = (hi - lo) / count
    mag = 10 ** math.floor(math.log10(raw))
    step = next(s for s in (m * mag for m in (1, 2, 5, 10)) if s >= raw)
    out, v = [], math.ceil(lo / step) * step
    while v <= hi + step * 1e-9:
        out.append(0 if abs(v) < step * 1e-9 else v)
        v += step
    return step, out


def font():
    try:
        return ImageFont.truetype("verdana.ttf", 12 * S)
    except OSError:
        return ImageFont.load_default(12 * S)


def draw(d, ext, f):
    img = Image.new("RGB", (W, H), "#08101f")
    g = ImageDraw.Draw(img)
    left, right, top, bottom = 72 * S, W - 24 * S, 14 * S, H - 28 * S
    v = d["values"]
    mid = v[len(v) // 2]
    half = max(d["max"] - mid, mid - d["min"])
    lo0, hi0 = min(0, mid - half), max(0, mid + half)   # centered on the median, 0 in view
    step, out = ticks(lo0, hi0 if hi0 > lo0 else lo0 + 1)
    lo, hi = min(lo0, out[0]), max(hi0, out[-1])
    y = lambda x: round(bottom - (x - lo) / ((hi - lo) or 1) * (bottom - top))
    digits = max(0, -math.floor(math.log10(step)))
    for t in out:
        g.line([(left, y(t)), (right, y(t))], fill=INK if t == 0 else FAINT, width=S if t == 0 else 1)
        g.text((left - 8 * S, y(t)), f"{t:.1e}" if digits > 6 else f"{t:.{digits}f}", font=f, fill=INK, anchor="rm")
    for p in range(0, 101, 10):
        x = round(left + p / 100 * (right - left))
        g.line([(x, top), (x, bottom)], fill=INK if p == 50 else FAINT, width=S if p == 50 else 1)
        g.text((x, H - 8 * S), f"{p}%", font=f, fill=INK, anchor="ms")
    n, pts = len(v), []
    for i, val in enumerate(v):   # a step plot of the quantiles
        pts += [(left + i / n * (right - left), y(val)), (left + (i + 1) / n * (right - left), y(val))]
    g.line(pts, fill=color(ext), width=S)
    info = PngImagePlugin.PngInfo()
    info.add_text("stats", json.dumps({k: x for k, x in d.items() if k != "values"}))
    b = io.BytesIO()
    img.save(b, "PNG", pnginfo=info, optimize=True)
    return b.getvalue()


def add(path):
    path = Path(path)
    with zipfile.ZipFile(path) as z:
        have = set(z.namelist())
        entries = {}   # tensor name -> (entry, type extension)
        for line in z.read("manifest.txt").decode().splitlines():
            p = line.split()
            if p and p[0] == "t":
                entries[p[1]] = (p[-1], p[2])
        start = z.start_dir
    exe = next(p for p in (HERE.parent / "rt" / "flashbang.exe", HERE.parent / "rt" / "flashbang") if p.exists())
    run = subprocess.Popen([str(exe), "--mode", "histograms", "--model", str(path)], stdout=subprocess.PIPE, text=True)
    pngs, f = {}, font()
    for line in run.stdout:
        if not line.startswith("{"):
            continue
        try:   # a line another message cut into is that tensor's histogram lost, not the package
            d = json.loads(line)
        except ValueError:
            print("skipped an unreadable histogram line:", line[:80], flush=True)
            continue
        entry, ext = entries[d["name"]]
        if "error" in d or entry + ".png" in have:
            print(d["name"], d.get("error", "has a histogram"), flush=True)
            continue
        pngs[entry + ".png"] = draw(d, ext, f)
        print(f"{len(pngs)}/{len(entries)} {d['name']}", flush=True)
    if run.wait():
        raise RuntimeError(f"flashbang --mode histograms failed ({run.returncode})")
    # appending rewrites the central directory: keep the old one to put back if this fails
    with path.open("rb") as raw:
        raw.seek(start)
        tail = raw.read()
    try:
        with zipfile.ZipFile(path, "a") as z:
            for name, b in pngs.items():
                z.writestr(name, b)
    except BaseException:
        with path.open("r+b") as raw:
            raw.seek(start)
            raw.write(tail)
            raw.truncate()
        raise
    print(f"added {len(pngs)} histograms to {path}", flush=True)


if __name__ == "__main__":
    for p in sys.argv[1:]:
        add(p)
