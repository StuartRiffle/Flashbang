# CPU hotspots from an Nsight Systems report with CPU samples (tool/nsys.py from an administrator prompt on Windows):
# self samples per function, overall and per thread group (the lanes are named: CPU w*, GPU* lane, conductor, IO w*).
#   python tool/nsys_cpu.py prof/nsys-bench.sqlite [--rows 25] [--thread "CPU w"]
# (nsys export --type sqlite -o prof/nsys-bench.sqlite prof/nsys-bench.nsys-rep; tool/nsys.py does it)
import argparse, collections, re, sqlite3

ap = argparse.ArgumentParser()
ap.add_argument("db")
ap.add_argument("--rows", type=int, default=25)
ap.add_argument("--thread", help="only threads whose name starts with this")
a = ap.parse_args()
c = sqlite3.connect(a.db)
names = {tid: s for tid, s in c.execute("select t.globalTid, s.value from ThreadNames t join StringIds s on s.id = t.nameId")}
group = lambda n: re.sub(r"\d+$", "*", n or "?")
q = """select e.globalTid, s.value, m.value from SAMPLING_CALLCHAINS c join COMPOSITE_EVENTS e on e.id = c.id
       join StringIds s on s.id = c.symbol join StringIds m on m.id = c.module where c.stackDepth = 0"""
tot, per = collections.Counter(), collections.defaultdict(collections.Counter)
for tid, sym, mod in c.execute(q):
    g = group(names.get(tid))
    if a.thread and not (names.get(tid) or "").startswith(a.thread):
        continue
    key = f"{sym[:90]}  [{mod.split(chr(92))[-1].split('/')[-1]}]"
    tot[key] += 1
    per[g][key] += 1
n = sum(tot.values()) or 1
print(f"{n} samples\n\n== all threads (self samples)")
for k, v in tot.most_common(a.rows):
    print(f"  {100 * v / n:5.1f}%  {k}")
for g, cnt in sorted(per.items(), key=lambda x: -sum(x[1].values())):
    m = sum(cnt.values())
    print(f"\n== {g}: {100 * m / n:.1f}% of samples")
    for k, v in cnt.most_common(8):
        print(f"  {100 * v / m:5.1f}%  {k}")
