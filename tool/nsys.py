# Whole-system profile (TUNING.md): Nsight Systems over a bench run. Captures every thread (the lanes are named, each
# job is an NVTX range), CUDA API calls, kernels and copies, OS runtime calls and CPU samples, then prints the summary
# reports. Open the .nsys-rep in the Nsight Systems GUI for the timeline. Override the tool with NSYS=<path to nsys>.
#   python tool/nsys.py [--streams 16] [--gen 64] [--prompts file] [--out prof/nsys-bench] [--reports kern,api,nvtx,osrt,mem]
import argparse, glob, os, re, subprocess, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
WIN = os.name == "nt"
EXE = R / "rt" / ("flashbang.exe" if WIN else "flashbang")
REPORTS = {"kern": "cuda_gpu_kern_sum", "api": "cuda_api_sum", "nvtx": "nvtx_sum", "osrt": "osrt_sum", "mem": "cuda_gpu_mem_time_sum"}

ap = argparse.ArgumentParser()
ap.add_argument("--streams", type=int, default=16)
ap.add_argument("--gen", type=int, default=64)
ap.add_argument("--prompts")
ap.add_argument("--out", default=str(R / "prof" / "nsys-bench"))
ap.add_argument("--reports", default="kern,nvtx,api,mem,osrt")
ap.add_argument("--rows", type=int, default=25)
ap.add_argument("--args", default="", help="more flashbang arguments")
a = ap.parse_args()


def candidates():
    if os.environ.get("NSYS"):
        return [os.environ["NSYS"]]
    pats = [r"C:\Program Files\NVIDIA Corporation\Nsight Systems *\target-windows-x64\nsys.exe"] if WIN else ["/opt/nvidia/nsight-systems/*/bin/nsys", "/usr/local/cuda*/bin/nsys"]
    found = [p for pat in pats for p in glob.glob(pat)]
    return sorted(found, key=lambda p: [int(x) for x in re.findall(r"\d+", p)], reverse=True)


Path(a.out).parent.mkdir(parents=True, exist_ok=True)
app = [str(EXE), "--mode", "bench", "--streams", str(a.streams), "--gen", str(a.gen)] + (["--prompts", a.prompts] if a.prompts else []) + a.args.split()
# CPU samples and context switches need an administrator prompt on Windows; OS runtime tracing is Linux only
admin = subprocess.run(["net", "session"], capture_output=True).returncode == 0 if WIN else True
# the kernels inside the CUDA graphs too; flush often: the GPU lanes poll events at a high rate, and CUPTI drops records
# when its buffers fill
opts = ["--trace=cuda,nvtx" + ("" if WIN else ",osrt"), "--cuda-graph-trace=node", "--cuda-flush-interval=50", "--cuda-event-trace=false"]
opts += ["--sample=process-tree", "--cpuctxsw=process-tree"] if admin else ["--sample=none", "--cpuctxsw=none"]
if not admin:
    print("(not elevated: no CPU samples or context switches; run from an administrator prompt to get them)")
    a.reports = ",".join(r for r in a.reports.split(",") if r != "osrt")
for nsys in candidates():
    cmd = [nsys, "profile"] + opts + ["--force-overwrite=true", "-o", a.out] + app
    print(" ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=R)
    out = r.stdout + r.stderr
    print("\n".join(l for l in out.splitlines() if l.startswith("bench:")))
    rep = a.out + ".nsys-rep"
    if not Path(rep).exists():
        print(out[-3000:], file=sys.stderr)
        continue
    for k in a.reports.split(","):
        s = subprocess.run([nsys, "stats", "--report", REPORTS.get(k, k), "--format", "column", "--force-export=true", rep], capture_output=True, text=True)
        lines = [l for l in s.stdout.splitlines() if l.strip() and not l.startswith(("Generating", "Processing", "NOTICE"))]
        print(f"\n== {REPORTS.get(k, k)}")
        print("\n".join(lines[: a.rows + 3]))
        if not lines:
            print((s.stderr or "no data")[-600:])
    print(f"\nreport: {rep} (open in the Nsight Systems GUI: threads, NVTX job ranges, CUDA rows)")
    sys.exit()
sys.exit("no working Nsight Systems found (TUNING.md)")
