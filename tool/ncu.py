# GPU kernel x-ray, dynamic side (TUNING.md): Nsight Compute counters for the kernels of one kbench op.
#   python tool/ncu.py <op> [--T 256] [--set basic|full] [--launches 40] [--kernel <regex>] [--pos 2048]
# basic: duration, SM and memory throughput as % of peak, occupancy and its limiters, registers, L1 / L2 hit rates,
# shared-memory bank conflicts, warp stall reasons. full: every section (slow). Only the op's own kernels are profiled
# (kbench wraps each op in an NVTX range). Override the tool with NCU=<path to ncu>.
import argparse, glob, os, re, subprocess, sys
from pathlib import Path

R = Path(__file__).resolve().parent.parent
WIN = os.name == "nt"
EXE = R / "rt" / ("flashbang.exe" if WIN else "flashbang")
BASIC = ["SpeedOfLight", "LaunchStats", "Occupancy", "MemoryWorkloadAnalysis", "MemoryWorkloadAnalysis_Tables", "WarpStateStats", "SchedulerStats"]

ap = argparse.ArgumentParser()
ap.add_argument("op")
ap.add_argument("--T", default="256")
ap.add_argument("--set", default="basic", choices=["basic", "full"])
ap.add_argument("--launches", type=int, default=40, help="kernels to profile at most")
ap.add_argument("--kernel", help="only kernels whose name matches this regex")
ap.add_argument("--pos", type=int, default=2048)
a = ap.parse_args()


def candidates():   # NCU, then installed Nsight Compute versions, newest first
    if os.environ.get("NCU"):
        return [os.environ["NCU"]]
    pats = [r"C:\Program Files\NVIDIA Corporation\Nsight Compute *\target\windows-desktop-win7-x64\ncu.exe"] if WIN else ["/opt/nvidia/nsight-compute/*/ncu", "/usr/local/cuda*/bin/ncu"]
    found = [p for pat in pats for p in glob.glob(pat)]
    ver = lambda p: [int(x) for x in re.findall(r"\d+", p)]
    return sorted(found, key=ver, reverse=True)


app = [str(EXE), "--mode", "kbench", "--op", a.op, "--T", a.T, "--reps", "1", "--pos", str(a.pos)]
prof = ["--nvtx", "--nvtx-include", f"kb {a.op}/", "--launch-count", str(a.launches)]
prof += ["--set", "full"] if a.set == "full" else [x for s in BASIC for x in ("--section", s)]
if a.kernel:
    prof += ["--kernel-name", f"regex:{a.kernel}"]
for ncu in candidates():
    r = subprocess.run([ncu] + prof + app, capture_output=True, text=True, cwd=R)
    out = r.stdout + r.stderr
    if "failed to connect to the CUDA driver" in out or "is not supported" in out:
        print(f"({ncu} cannot attach to this driver, trying an older one)", file=sys.stderr)
        continue
    if "ERR_NVGPUCTRPERM" in out:
        sys.exit("GPU performance counters are restricted: NVIDIA Control Panel > Desktop > Enable Developer Settings, then "
                 "Developer > Manage GPU Performance Counters > Allow access to all users, and reboot (the driver reads "
                 "the setting when it loads); or run from an administrator prompt")
    keep = [l for l in out.splitlines() if not l.startswith("{") and not l.startswith("==PROF==")]
    print("\n".join(keep))
    sys.exit(r.returncode)
sys.exit("no working Nsight Compute found (TUNING.md: install the one that matches the driver)")
