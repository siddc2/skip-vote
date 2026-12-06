"""Analyze the final job (scripts/delta/final.sbatch): D=3 vs D=4 per point, across repeats, plus the hash gate and
the placement summary.

Usage: python3 analysis/final_depth.py <final job log>
For every (section, variant base, bs, seq, threshold) it prints mean D3 and D4 ms, the D3/D4 ratio (>1 = D=4 faster),
the repeat spread of each, and whether D=3 and D=4 printed the same CS598_HASH. Works on job 3's log too (no repeats).
"""
import re
import statistics as st
import sys
from collections import defaultdict

HDR = re.compile(r"^--- variant=(\S+) tag=(\S+) nbsub=(\S+)")
POINT = re.compile(r"CS598_POINT .*?bs=(\d+) seq=(\d+) thresh=(\S+)")
TIME = re.compile(r"dramSolRatio(?:WithSkip)?: [\d.]+% \(([\d.]+) ms")
HASH = re.compile(r"CS598_HASH fnv1a64=(\w+)")
KERN = re.compile(r"CS598_KERNEL .*ctasPerSM=(\d+) .*gridCtas=(\d+)")
PLACE = re.compile(r"CS598_PLACEMENT (.*)")


def main(path):
    runs, cur = [], None
    for line in open(path, errors="replace"):
        if m := HDR.match(line):
            cur = {"variant": m[1], "tag": m[2]}
            runs.append(cur)
        elif cur is None:
            continue
        elif m := POINT.search(line):
            cur.update(bs=int(m[1]), seq=int(m[2]), th=float(m[3]))
        elif m := TIME.search(line):
            cur["ms"] = float(m[1])
        elif m := HASH.search(line):
            cur["hash"] = m[1]
        elif m := KERN.search(line):
            cur.update(perSM=int(m[1]), ctas=int(m[2]))
        elif m := PLACE.search(line):
            cur["place"] = m[1]
        elif "RUN_TIMEOUT" in line or "FAILED" in line:
            cur["bad"] = line.strip()

    bad = [r for r in runs if "bad" in r or ("ms" not in r and not r["variant"].endswith("_smid"))]
    for r in bad:
        print("PROBLEM:", r["variant"], r["tag"], r.get("bad", "no timing line"))

    pts = defaultdict(lambda: {3: [], 4: [], "h3": set(), "h4": set(), "sm3": None, "sm4": None})
    for r in runs:
        m = re.fullmatch(r"(\w+?_\w+?)_skipD([34])_nopdl", r["variant"])
        if not m or "ms" not in r:
            continue
        sec = r["tag"].split("-r")[0]
        p = pts[(sec, m[1], r["bs"], r["seq"], r["th"])]
        d = int(m[2])
        p[d].append(r["ms"])
        if "hash" in r:
            p[f"h{d}"].add(r["hash"])
        p[f"sm{d}"] = r.get("perSM")

    print(f"\n{'sec':3} {'config':10} {'bs':>4} {'seq':>6} {'thr':>4}  {'D3 ms':>8} {'D4 ms':>8}  {'D3/D4':>6}  "
          f"{'spread3':>7} {'spread4':>7}  {'CTA/SM':>6}  hash")
    ratios = defaultdict(list)
    hash_fail = hashed = 0
    for k in sorted(pts):
        p = pts[k]
        if not p[3] or not p[4]:
            continue
        m3, m4 = st.mean(p[3]), st.mean(p[4])
        sp = lambda v: f"{100 * (max(v) / min(v) - 1):.2f}%" if len(v) > 1 else "-"
        if p["h3"] and p["h4"]:
            same = len(p["h3"] | p["h4"]) == 1
            hashed += 1
            hash_fail += not same
            hs = "same" if same else f"DIFFERENT {sorted(p['h3'] | p['h4'])}"
        else:
            hs = "n/a"
        ratios[(k[0], k[1])].append(m3 / m4)
        print(f"{k[0]:3} {k[1]:10} {k[2]:4d} {k[3]:6d} {k[4]:4g}  {m3:8.4f} {m4:8.4f}  {m3 / m4:6.3f}  {sp(p[3]):>7} "
              f"{sp(p[4]):>7}  {p['sm3']}->{p['sm4']}  {hs}")
    print("\nsummary per section/config (D3/D4: geomean, min, max; >1 = D=4 faster):")
    for k, v in sorted(ratios.items()):
        print(f"  {k[0]} {k[1]:10} n={len(v):2d}  geomean {st.geometric_mean(v):.3f}  min {min(v):.3f}  max {max(v):.3f}")
    print("hash gate: " + ("no hashes in this log" if not hashed else
                           f"PASS ({hashed} points)" if not hash_fail else f"FAIL at {hash_fail} of {hashed} points"))

    pl = [r for r in runs if "place" in r]
    if pl:
        print("\nplacement:")
        for r in pl:
            print(f"  {r['variant']:32} bs{r.get('bs')}  {r['place']}")


if __name__ == "__main__":
    main(sys.argv[1])
