"""Oracle depth: what would choosing D per (shape, dtype, batch) gain over always using stock D=3?
Uses job 3's sweep.csv (TRT-LLM split, 16K, PDL off). Z section = D 2/3/4 at threshold 0; M section = D 2/3 at
thresholds 0 and 1.0 (paper shape only). Each point's time is the mean of its repeat rows; 'spread' is the
max/min ratio between repeats. Job 3 ran each point once per section, but the paper-shape D2/D3 points at threshold
0 appear in both Z and M (separate processes), so those pairs measure run-to-run noise.
Usage: python3 analysis/oracle_depth.py [sweep.csv]"""
import csv
import re
import statistics as st
import sys
from collections import defaultdict

path = sys.argv[1] if len(sys.argv) > 1 else "results/raw/20261111-0601-gpue08-job3/sweep.csv"
rows = list(csv.DictReader(open(path)))
t = defaultdict(list)  # (tag, shape, dtype, bs, thresh, D) -> [ms]
for r in rows:
    m = re.fullmatch(r"(paper|llama)_(bf16|fp8)_skipD(\d)_nopdl", r["variant"])
    if m and r["tag"] in ("Z", "M"):
        t[(r["tag"], m[1], m[2], int(r["bs"]), float(r["thresh"]), int(m[3]))].append(float(r["ms"]))
spreads = [abs(st.mean(v) / st.mean(t[("M",) + k[1:]]) - 1) for k, v in t.items()
           if k[0] == "Z" and ("M",) + k[1:] in t]
print(f"noise: {len(spreads)} points timed in both Z and M differ by median {100 * st.median(spreads):.2f}%, "
      f"max {100 * max(spreads):.2f}%\n")

for tag, label in (("Z", "threshold 0, D in {2,3,4}"), ("M", "paper shape, D in {2,3}")):
    pts = defaultdict(dict)
    for (tg, shape, dt, bs, th, d), v in t.items():
        if tg == tag:
            pts[(shape, dt, th, bs)][d] = st.mean(v)
    print(f"== {tag}: {label}")
    print(f"{'shape':6} {'dtype':5} {'thr':>4} {'bs':>4}  " + "  ".join(f"D{d} ms " for d in (2, 3, 4))
          + "  best  gain vs D3")
    gains = defaultdict(list)
    for k in sorted(pts):
        ds = pts[k]
        if 3 not in ds:
            continue
        best = min(ds, key=ds.get)
        g = ds[3] / ds[best] - 1
        gains[(k[0], k[1], k[2])].append(g)
        gains["all"].append(g)
        cells = "  ".join(f"{ds[d]:.4f}" if d in ds else "   -  " for d in (2, 3, 4))
        print(f"{k[0]:6} {k[1]:5} {k[2]:4g} {k[3]:4d}  {cells}  D{best}   {100 * g:5.1f}%")
    print("summary (geomean gain / max gain / points where D3 is not best):")
    for key, gs in gains.items():
        gm = st.geometric_mean([1 + g for g in gs]) - 1
        print(f"  {key if isinstance(key, str) else ' '.join(map(str, key)):20} {100 * gm:5.1f}% / "
              f"{100 * max(gs):5.1f}% / {sum(g > 0 for g in gs)} of {len(gs)}")
    print()

# Fixed D=4 everywhere instead of per-shape choice: is it ever worse than stock D=3?
z = defaultdict(dict)
for (tg, shape, dt, bs, th, d), v in t.items():
    if tg == "Z":
        z[(shape, dt, bs)][d] = st.mean(v)
r4 = {k: ds[3] / ds[4] - 1 for k, ds in z.items() if 3 in ds and 4 in ds}
print(f"== fixed D=4 vs D=3 (Z, {len(r4)} points): geomean {100 * (st.geometric_mean([1 + g for g in r4.values()]) - 1):.1f}%, "
      f"best {100 * max(r4.values()):.1f}%, worst {100 * min(r4.values()):.2f}%")
for k in sorted(r4, key=r4.get):
    print(f"  {k[0]:6} {k[1]:5} bs{k[2]:<4} {100 * r4[k]:+5.2f}%")
