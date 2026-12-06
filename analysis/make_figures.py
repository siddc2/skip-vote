"""Figures for the final report and poster, straight from committed raw data.

Usage: python3 analysis/make_figures.py [outdir]   (default docs/report/figs)
Writes <name>.pdf (report) and <name>.png (FIG_DPI, default 300; the poster uses 900 in docs/poster/figs) for:
  mechanism   pipeline schematic: K load -> Q.K -> vote -> V load, D slots, what M2 removes (not data)
  repro       speedup vs tiles skipped, ours vs the paper's artifact (job 3, section S)
  m2bound     M2 recorded-vote replay gain over stock (job 3 section M, random inputs; Runpod real inputs)
  depth       D=4 vs D=3 (final job, random inputs; Runpod real + matched-random)
Sources:
  results/raw/20261111-0601-gpue08-job3/sweep.csv        (Delta H200, Slurm 23739848)
  results/raw/20261113-2352-gpue02-final/final.out       (Delta H200, Slurm 23901231)
  results/raw/20261119-runpod-h200-real/sweep.csv        (Runpod H200, Qwen3-4B LongBench capture)
Artifact numbers are from the BLASST artifact README (hopper_decode), as quoted in docs/phase2/job3-results.md.
"""
import csv
import os
import re
import statistics as st
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "docs/report/figs")
JOB3 = os.path.join(ROOT, "results/raw/20261111-0601-gpue08-job3/sweep.csv")
FINAL = os.path.join(ROOT, "results/raw/20261113-2352-gpue02-final/final.out")
REAL = os.path.join(ROOT, "results/raw/20261119-runpod-h200-real/sweep.csv")

# Palette: categorical slots 1-3 of the dataviz reference palette; text in neutral inks.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#222222", "#666666", "#e3e3e3"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "lines.linewidth": 1.5,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
W1 = 3.45  # IEEE single column, inches


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=int(os.environ.get("FIG_DPI", 300)))
    plt.close(fig)
    print("wrote", name)


def rows(path):
    return list(csv.DictReader(open(path)))


# ------------------------------------------------------------------ reproduction
def repro():
    r = [x for x in rows(JOB3) if x["tag"] == "S"]
    ms = defaultdict(list)
    sp = {}
    for x in r:
        dt = "bf16" if "bf16" in x["variant"] else "fp8"
        th = float(x["thresh"])
        if x["variant"].endswith("skipD3_nopdl"):
            ms[(dt, th)].append(float(x["ms"]))
        elif "stats" in x["variant"]:
            sp[(dt, th)] = 100 * int(x["skipped"]) / int(x["total_blocks"])
        elif "noskip" in x["variant"]:
            ms[(dt, "off")].append(float(x["ms"]))
    # Same baselines as the artifact: BF16 vs skip-on at threshold 0, FP8 vs skip-off.
    base = {"bf16": st.mean(ms[("bf16", 0.0)]), "fp8": st.mean(ms[("fp8", "off")])}
    art = {"bf16": [(51.6, 1.26), (79.3, 1.43), (98.0, 1.55)], "fp8": [(51.6, 1.17), (79.1, 1.33)]}
    fig, ax = plt.subplots(figsize=(W1, 2.2))
    for dt, c, lab in (("bf16", BLUE, "BF16 KV"), ("fp8", ORANGE, "FP8 KV")):
        pts = sorted((sp[(d, t)], base[dt] / st.mean(v)) for (d, t), v in ms.items() if d == dt and t != "off" and t > 0)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], "-o", color=c, ms=4, label=f"{lab}, ours")
        ax.plot([a[0] for a in art[dt]], [a[1] for a in art[dt]], "s", mfc="white", mec=c, mew=1.4, ms=6,
                label=f"{lab}, paper artifact")
    ax.set_xlabel("Tiles skipped (%)")
    ax.set_ylabel("Speedup")
    ax.set_xlim(0, 100)
    ax.set_ylim(0.95, 1.65)
    ax.legend(loc="upper left", fontsize=7)
    save(fig, "repro")


# ------------------------------------------------------------------ M2 bound
def m2bound():
    r = [x for x in rows(JOB3) if x["tag"] == "M"]
    t = {(x["variant"], x["bs"], x["thresh"]): float(x["ms"]) for x in r}
    syn = defaultdict(list)  # (dtype) -> [(bs, gain%)]
    for (v, bs, th), m in t.items():
        if v.endswith("_m2"):
            stock = t[(v[:-3], bs, th)]
            syn["bf16" if "bf16" in v else "fp8"].append((int(bs), 100 * (stock / m - 1)))
    rr = [x for x in rows(REAL) if x["tag"].startswith("T-")]
    acc = defaultdict(list)
    for x in rr:
        acc[(x["variant"], int(x["bs"]), x["thresh"])].append(float(x["ms"]))
    real = []
    for (v, bs, th), m in acc.items():
        if v.endswith("_m2"):
            real.append((bs, th, 100 * (st.mean(acc[(v[:-3], bs, th)]) / st.mean(m) - 1)))
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1, 2.0), sharey=True, gridspec_kw={"width_ratios": [4, 3]})
    xs = {4: 0, 33: 1, 64: 2, 128: 3}
    for i, (dt, c, lab) in enumerate((("bf16", BLUE, "BF16"), ("fp8", ORANGE, "FP8"))):
        a.plot([xs[p[0]] + (i - 0.5) * 0.22 for p in syn[dt]], [p[1] for p in syn[dt]], "o", color=c, ms=3.5,
               alpha=0.85, label=lab)
    a.set_xticks(range(4), ["4", "33", "64", "128"])
    a.set_xlabel("Batch size")
    a.set_ylabel("M2 gain over stock (%)")
    a.set_title("Random inputs, paper shape", fontsize=7.5, color=INK)
    a.legend(loc="lower left", fontsize=7, handletextpad=0.2)
    xr = {33: 0, 64: 1, 128: 2}
    off = {"0": -0.2, "0.001": 0, "0.01": 0.2}
    b.plot([xr[p[0]] + off[p[1]] for p in real], [p[2] for p in real], "o", color=AQUA, ms=3.5)
    b.set_xticks(range(3), ["33", "64", "128"])
    b.set_xlabel("Batch size")
    b.set_title("Real inputs (Qwen3-4B)", fontsize=7.5, color=INK)
    for ax in (a, b):
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_ylim(-1, 3)
    a.axhline(2.2, color=INK2, lw=0.8, ls="--")
    a.text(3.4, 2.3, "max 2.2%", ha="right", va="bottom", fontsize=7, color=INK2)
    save(fig, "m2bound")
    return syn, real


# ------------------------------------------------------------------ depth
def final_points():
    hdr = re.compile(r"^--- variant=(\S+) tag=(\S+) nbsub=")
    pt = re.compile(r"CS598_POINT .*?bs=(\d+) seq=(\d+) thresh=(\S+)")
    tm = re.compile(r"dramSolRatio(?:WithSkip)?: [\d.]+% \(([\d.]+) ms")
    runs, cur = [], None
    for line in open(FINAL, errors="replace"):
        if m := hdr.match(line):
            cur = {"v": m[1], "tag": m[2]}
            runs.append(cur)
        elif cur is None:
            continue
        elif m := pt.search(line):
            cur.update(bs=int(m[1]), seq=int(m[2]), th=float(m[3]))
        elif m := tm.search(line):
            cur["ms"] = float(m[1])
    acc = defaultdict(list)
    for r in runs:
        m = re.fullmatch(r"llama_bf16_skipD([34])_nopdl", r["v"])
        if m and "ms" in r and r["tag"].startswith("D-"):
            acc[(int(m[1]), r["bs"], r["seq"], r["th"])].append(r["ms"])
    out = []
    for (d, bs, seq, th), v in acc.items():
        if d == 3:
            out.append((bs, seq, th, 100 * (st.mean(v) / st.mean(acc[(4, bs, seq, th)]) - 1)))
    return out


def depth():
    fin = final_points()
    rr = rows(REAL)
    acc = defaultdict(list)
    for x in rr:
        if x["tag"].startswith(("T-", "C-")):
            acc[(x["variant"], x["input"], int(x["bs"]), x["thresh"])].append(float(x["ms"]))
    sp = {(x["input"], int(x["bs"]), x["thresh"]): 100 * int(x["skipped"]) / int(x["total_blocks"])
          for x in rr if x["tag"] == "S"}
    fig, (a, b) = plt.subplots(1, 2, figsize=(W1, 2.15), sharey=True, gridspec_kw={"width_ratios": [1, 1.25]})
    seqs = {4096: 0, 16384: 1, 65536: 2}
    for th, c, lab, dx in ((0.0, BLUE, "thr 0 (none skipped)", -0.12), (1.0, ORANGE, "thr 1.0", 0.12)):
        pts = [p for p in fin if p[2] == th]
        a.plot([seqs[p[1]] + dx for p in pts], [p[3] for p in pts], "o", color=c, ms=3.5, label=lab)
    a.set_xticks(range(3), ["4K", "16K", "64K"])
    a.set_xlabel("Context length")
    a.set_ylabel("D=4 speedup over D=3 (%)")
    a.set_title("Random inputs (Delta)", fontsize=7.5, color=INK)
    a.legend(loc="upper left", fontsize=6.5, handletextpad=0.2)
    for inp, c, lab, mk in (("real", AQUA, "real (Qwen3-4B)", "o"), ("syn", INK2, "random, matched", "^")):
        xs, ys = [], []
        for (v, i, bs, th), m in acc.items():
            if i == inp and v == "llama_bf16_skipD3_nopdl":
                d4 = acc[("llama_bf16_skipD4_nopdl", i, bs, th)]
                xs.append(sp.get((i, bs, th), 0.0) if float(th) > 0 else 0.0)
                ys.append(100 * (st.mean(m) / st.mean(d4) - 1))
        b.plot(xs, ys, mk, color=c, ms=3.8, mfc=c if mk == "o" else "white", label=lab)
    b.set_xlabel("Tiles skipped (%)")
    b.set_xlim(-5, 90)
    b.set_title("16K, bs 33/64/128 (Runpod)", fontsize=7.5, color=INK)
    b.legend(loc="lower left", fontsize=6.5, handletextpad=0.2)
    for ax in (a, b):
        ax.axhline(0, color=INK2, lw=0.8)
    a.set_ylim(-10.5, 5.5)
    a.set_yticks(range(-10, 5, 2))
    save(fig, "depth")
    return fin


# ------------------------------------------------------------------ mechanism schematic
def mechanism():
    # MECH_H: figure height in inches. The poster uses a taller version (2.85) to fill its section 3 panel.
    fig, ax = plt.subplots(figsize=(7.0, float(os.environ.get("MECH_H", "2.3"))))
    ax.set_xlim(0, 20)
    ax.set_ylim(-0.6, 4.6)
    ax.axis("off")
    lanes = ["K load (TMA)", "Q·K + skip vote", "V load (TMA)", "softmax · V"]
    for i, l in enumerate(lanes):
        y = 3.5 - i
        ax.text(2.7, y, l, ha="right", va="center", fontsize=8, color=INK)
        ax.plot([2.9, 19.8], [y - 0.45, y - 0.45], color=GRID, lw=0.6)

    def box(x, lane, w, c, txt="", ls="-", fc=None):
        y = 3.5 - lane
        ax.add_patch(FancyBboxPatch((x, y - 0.3), w, 0.6, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=fc or c, ec=c, lw=1.2, ls=ls))
        if txt:
            ax.text(x + w / 2, y, txt, ha="center", va="center", fontsize=7,
                    color="white" if fc is None else INK)

    cols = [BLUE, ORANGE, AQUA]
    t0 = 3.0
    for i in range(5):
        c = cols[i % 3]
        x = t0 + i * 2.6
        box(x, 0, 1.6, c, f"K{i}")
        box(x + 1.7, 1, 1.2, c, f"vote {i}")
        if i == 2:  # skipped tile: no V load, no PV
            ax.text(x + 3.6, 1.5, f"tile {i} skipped:\nno V load, no P·V", ha="center", va="center", fontsize=6.5,
                    color=INK2)
            continue
        box(x + 3.0, 2, 1.6, c, f"V{i}")
        box(x + 4.7, 3, 1.2, c, f"P·V{i}")
    # vote -> V dependency arrow, tile 0
    ax.annotate("", xy=(t0 + 3.0, 1.5), xytext=(t0 + 2.9, 2.5),
                arrowprops=dict(arrowstyle="->", color=INK, lw=1))
    ax.text(t0 + 2.75, 2.0, "V waits for vote", fontsize=6.5, color=INK, va="center", ha="right")
    ax.text(11.4, -0.35, "Colors = buffer slots.  D = number of X/V slots = tiles in flight (stock: 3).  "
            "Each slot costs one V tile of shared memory per thread block.\n"
            "M1: look up the V page before the vote.   M2: replay recorded votes so V loads never wait (an upper "
            "bound for any vote predictor).", ha="center", va="center", fontsize=6.8, color=INK2)
    save(fig, "mechanism")


if __name__ == "__main__":
    mechanism()
    repro()
    syn, real = m2bound()
    fin = depth()
    allg = [g for v in syn.values() for _, g in v]
    print(f"M2 random: n={len(allg)} max {max(allg):.2f}% median {st.median(allg):.2f}%; "
          f"real: n={len(real)} max {max(p[2] for p in real):.2f}% min {min(p[2] for p in real):.2f}%")
    for th in (0.0, 1.0):
        v = [p[3] for p in fin if p[2] == th]
        print(f"final thr {th}: D4 vs D3 min {min(v):.1f}% max {max(v):.1f}%")
