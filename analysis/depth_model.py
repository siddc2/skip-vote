"""Occupancy-aware depth model: predict decode-attention time for each pipeline depth D from CTA count alone.

Model (BF16, where Phase I showed D acts only through CTAs/SM):
  * All CTAs of a launch do equal work (same tiles per CTA).
  * CTAs are handed out round-robin over the SMs, at most `cps` (CTAs/SM for that build) per SM; when a CTA
    finishes, the next pending one starts on that SM. (PDL off: each launch starts on an empty GPU.)
  * An SM running k CTAs moves data at F[k] / nbSMs of DRAM peak, shared equally by its k CTAs.
    F comes from measured DRAM %-of-peak with every SM holding k CTAs (job 1, paper + llama BF16 noskip):
    1 CTA/SM: bs33 paper / bs16 llama ~78%; 2: bs64 paper ~94%; 3: bs99 paper ~95%; 4: bs128 llama ~95%.
  * Time = when the last CTA finishes. Only ratios between variants of the same shape/batch are used, so the
    absolute scale cancels.

Usage:
  python3 analysis/depth_model.py            # validate against jobs 1-2, then predict best D for both split rules
"""
import csv
import heapq
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from multiblock import artifact as split_artifact, ours as split_ours  # noqa: E402

NB_SMS = 132
F = {1: 0.78, 2: 0.94, 3: 0.95, 4: 0.95}

# CTAs/SM per build, measured (CS598_KERNEL line). BF16 only; FP8 is 3 for every build.
CPS = {
    ("paper", "noskip"): 3, ("paper", 2): 3, ("paper", 3): 2, ("paper", 4): 2,
    ("llama", "noskip"): 4, ("llama", 2): 4, ("llama", 3): 3, ("llama", 4): 2,
}
KV_HEADS = {"paper": 4, "llama": 8}


def simulate(nb_ctas, cps, nb_sms=NB_SMS):
    """Normalized makespan: each CTA has work 1; full GPU at peak moves 1 unit per unit time per... (scale-free)."""
    remaining = {}  # cta -> work left
    per_sm = [[] for _ in range(nb_sms)]
    next_cta = 0
    # initial fill: breadth-first, one CTA per SM per round
    for _ in range(cps):
        for sm in range(nb_sms):
            if next_cta < nb_ctas:
                per_sm[sm].append(next_cta)
                remaining[next_cta] = 1.0
                next_cta += 1
    t = 0.0
    while remaining:
        # rate per CTA on each SM
        rates = {}
        for sm in range(nb_sms):
            k = len(per_sm[sm])
            if k:
                r = F[min(k, 4)] / nb_sms / k
                for c in per_sm[sm]:
                    rates[c] = r
        # advance to the next completion
        dt = min(remaining[c] / rates[c] for c in remaining)
        t += dt
        done = []
        for c in list(remaining):
            remaining[c] -= rates[c] * dt
            if remaining[c] <= 1e-9:
                done.append(c)
        for c in done:
            del remaining[c]
            for sm in range(nb_sms):
                if c in per_sm[sm]:
                    per_sm[sm].remove(c)
                    if next_cta < nb_ctas:
                        per_sm[sm].append(next_cta)
                        remaining[next_cta] = 1.0
                        next_cta += 1
                    break
    return t * nb_ctas  # time per unit of total work, times total work


def load_measured():
    rows = []
    for f in ("results/raw/20261014-1734-sweep1/sweep.csv", "results/raw/20261014-sweep2/sweep.csv"):
        rows += list(csv.DictReader(open(f)))
    g = defaultdict(list)
    for r in rows:
        if r["thresh"] != "0" or r["stats"] == "1" or r["cacheElem"] != "0" or r["seq"] != "16384":
            continue
        v = r["variant"]
        if "cu129" in v:
            continue
        shape = v.split("_")[0]
        mode = "noskip" if "noskip" in v else int(r["nbBuf"])
        g[(shape, int(r["bs"]), mode)].append((float(r["ms"]), int(r["gridCtas"])))
    return {k: (statistics.median(x[0] for x in v), v[0][1]) for k, v in g.items()}


def main():
    meas = load_measured()
    print("Validation (BF16, 16K, threshold 0, our split rule). Ratio = skip-off ms / variant ms; >1 = variant faster.")
    print(f"{'shape':6} {'bs':>4} {'CTAs':>5} {'D':>2}  {'measured':>8} {'model':>7}  {'err':>6}")
    errs, best_hits, best_total = [], 0, 0
    for shape in ("paper", "llama"):
        for bs in sorted({k[1] for k in meas if k[0] == shape}):
            if (shape, bs, "noskip") not in meas:
                continue
            base_ms, ctas = meas[(shape, bs, "noskip")]
            if split_ours(NB_SMS, bs, KV_HEADS[shape], 16384) > 1:
                continue  # multi-block launches add a reduction kernel the model doesn't include
            t_base = simulate(ctas, CPS[(shape, "noskip")])
            m_row, p_row = {}, {}
            for d in (2, 3, 4):
                if (shape, bs, d) not in meas:
                    continue
                ms, _ = meas[(shape, bs, d)]
                m = base_ms / ms
                p = t_base / simulate(ctas, CPS[(shape, d)])
                m_row[d], p_row[d] = m, p
                errs.append(abs(m - p))
                print(f"{shape:6} {bs:4d} {ctas:5d} {d:2d}  {m:8.3f} {p:7.3f}  {m - p:+6.3f}")
            if len(m_row) == 3:
                best_total += 1
                mb = max(m_row.values())
                pb = max(p_row, key=p_row.get)
                # count a hit if the model's pick is within 1% of the measured best
                best_hits += m_row[pb] >= mb - 0.01
    print(f"mean |error| {statistics.mean(errs):.3f}, max {max(errs):.3f} over {len(errs)} points; "
          f"model's best-D pick within 1% of measured best at {best_hits}/{best_total} sweep2 points")

    print("\nPredicted best D (BF16, 16K) under each split rule. Values: skip-off time / D time for D=2,3,4.")
    for rule_name, rule in (("ours (harness default)", split_ours), ("artifact = TRT-LLM runtime", split_artifact)):
        print(f"  split rule: {rule_name}")
        for shape in ("paper", "llama"):
            for bs in (16, 32, 33, 64, 66, 99, 128):
                sub = rule(NB_SMS, bs, KV_HEADS[shape], 16384)
                ctas = sub * bs * KV_HEADS[shape]
                t_base = simulate(ctas, CPS[(shape, "noskip")])
                p = {d: t_base / simulate(ctas, CPS[(shape, d)]) for d in (2, 3, 4)}
                best = max(p, key=p.get)
                tied = [d for d in p if p[d] >= p[best] - 0.005]
                flag = "" if 3 in tied else "   <- stock D=3 loses"
                print(f"    {shape:6} bs{bs:4d} {ctas:5d} CTAs  " + "  ".join(f"D{d} {p[d]:.3f}" for d in (2, 3, 4))
                      + f"  best D={'/'.join(map(str, tied))}{flag}")


if __name__ == "__main__":
    main()
