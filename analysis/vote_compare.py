"""Compare the kernel's live skip votes (M2 record, XQA_DUMP_VOTES) with the host reference's decisions
(XQA_DUMP_REF_SKIPS), tile by tile, and line the disagreements up with the reference check's per-head errors.

Usage: python3 analysis/vote_compare.py <votes.bin> <refskips.bin> <nbSubSeq> [log with CS598_REFHEAD lines] [section]
If the log holds several runs, pass the section: the text of its "--- variant=... thresh=... nbsub=..." header
(e.g. "variant=paper_fp8_skipD3_nopdl_m2 thresh=1.0 nbsub=4"); only that run's CS598_REFHEAD lines are read.
Paper shape: batch 64, 4 KV heads, 16K tokens = 256 tiles of 64. Kernel CTA = sub + nbSub * (req * 4 + kvHead),
iteration i covers tile sub + i * nbSub; the reference walks tiles in order and assigns tile t to sub-sequence t % nbSub.
"""
import re
import struct
import sys
from collections import Counter

BS, KH, TILES = 64, 4, 256


def main(votes_path, ref_path, nb_sub, log=None, section=None):
    nb_sub = int(nb_sub)
    v = open(votes_path, "rb").read()
    words = struct.unpack(f"<{len(v) // 4}I", v)
    r = open(ref_path, "rb").read()
    n = struct.unpack("<Q", r[:8])[0]
    ref = r[8:8 + n]
    margins = struct.unpack(f"<{n}f", r[8 + n:8 + 5 * n])
    assert n == BS * KH * TILES, (n, BS * KH * TILES)
    flips = Counter()
    flip_margins, kinds = [], Counter()
    agree = ref_skips = ker_skips = 0
    for c in range(BS * KH):
        for t in range(TILES):
            sub, it = t % nb_sub, t // nb_sub
            cta = sub + nb_sub * c
            k = (words[cta * 64 + it // 32] >> (it % 32)) & 1
            rd = ref[c * TILES + t]
            rs = 1 if rd == 1 else 0
            ref_skips += rs
            ker_skips += k
            if k == rs:
                agree += 1
            else:
                flips[c] += 1
                flip_margins.append(margins[c * TILES + t])
                kinds["kernel skipped, reference kept" if k else "reference skipped, kernel kept"] += 1
    total = BS * KH * TILES
    print(f"tiles {total}: agree {agree}, disagree {total - agree}; skipped by kernel {ker_skips}, by reference {ref_skips}")
    for kd, cnt in kinds.items():
        print(f"  {kd}: {cnt}")
    if flip_margins:
        am = sorted(abs(m) for m in flip_margins)
        print(f"  |margin| of disagreeing tiles: max {am[-1]:.4f}, median {am[len(am) // 2]:.4f}")
    err_heads = {}
    if log:
        inside = section is None
        for line in open(log):
            if line.startswith("--- "):
                inside = section is None or line[4:].strip() == section.strip()
                continue
            if not inside:
                continue
            m = re.search(r"CS598_REFHEAD req=(\d+) khead=(\d+) nbErr=(\d+)", line)
            if m:
                err_heads[int(m[1]) * KH + int(m[2])] = int(m[3])
        flip_heads = set(flips)
        print(f"heads with a disagreeing tile: {len(flip_heads)}; heads with ref-check errors: {len(err_heads)}; "
              f"errors on heads WITHOUT a disagreeing tile: {sum(e for h, e in err_heads.items() if h not in flip_heads)}")
        for h in sorted(set(err_heads) | flip_heads):
            print(f"  req {h // KH:2d} kv {h % KH}: disagreeing tiles {flips.get(h, 0)}, ref-check errors {err_heads.get(h, 0)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
