"""Skip-vote statistics on captured real-model inputs vs synthetic normal(0,1) inputs. CPU only (numpy).

Reimplements the harness's host reference rule (test/refAttention.cpp, refFlashAttention), which the kernel matches:
  tiles of 64 tokens per (request, KV head); tile t belongs to sub-sequence (= thread block) t % nbSub;
  a tile is skipped iff, for EVERY Q head of the group, tileMax - runningMax(of earlier tiles in its sub-sequence)
  < ln(threshold), and it is not the first tile of its sub-sequence. Threshold is XQA_SKIP_THRESH (paper units).
Run length = consecutive skipped tiles as one thread block walks its tiles (the order the kernel's pipeline sees).
"iid" = the mean run length if the same fraction of skips were spread independently: 1 / (1 - fraction).
Each real row is followed by a synthetic row at the threshold that makes random inputs skip the same fraction
(found by bisection), so run lengths are compared at matched sparsity. Synthetic = numpy normal(0,1) Q/K, the same
distribution as the harness's generator but not the same random bits. "out err" = relative L2 change of the
attention output caused by the skipping (per Q head, median / max).

Usage: python analysis/capture_skips.py <file.cap> [--nbsub 1,2,4] [--thresh 0.1,0.5,1,2,5] [--checksums]
"""
import argparse
import math
import struct

import numpy as np

TILE = 64


def load(path):
    with open(path, "rb") as f:
        assert f.read(8) == b"CS598CAP", "not a capture file"
        ver, nb, seq, nq, nk, d = struct.unpack("<6I", f.read(24))
        assert ver == 1
        entries = []
        for _ in range(nb):
            q = np.fromfile(f, "<f4", nq * d).reshape(nq, d)
            k = np.fromfile(f, "<f4", nk * seq * d).reshape(nk, seq, d)
            v = np.fromfile(f, "<f4", nk * seq * d).reshape(nk, seq, d)
            entries.append((q, k, v))
        assert f.read(1) == b"", "trailing bytes"
    return entries, (seq, nq, nk, d)


def synthetic(nb, shape, seed=0):
    seq, nq, nk, d = shape
    rng = np.random.default_rng(seed)
    return [(rng.standard_normal((nq, d), dtype=np.float32), rng.standard_normal((nk, seq, d), dtype=np.float32),
             rng.standard_normal((nk, seq, d), dtype=np.float32)) for _ in range(nb)]


def scores(q, k, h, grp):
    """[grp, seq] attention logits of KV head h's Q-head group."""
    return (q[h * grp:(h + 1) * grp].astype(np.float64) @ k[h].astype(np.float64).T) / math.sqrt(q.shape[1])


def skip_mask(s, nb_sub, thresh):
    """bool[nbTiles]: the reference's decision for each tile of one (request, KV head)."""
    grp, seq = s.shape
    nb_tiles = -(-seq // TILE)
    pad = np.full((grp, nb_tiles * TILE), -np.inf)
    pad[:, :seq] = s
    local = pad.reshape(grp, nb_tiles, TILE).max(axis=2)  # [grp, tile]
    nb_sub = min(nb_tiles, nb_sub) if nb_tiles >= 2 else 1
    skip = np.zeros(nb_tiles, bool)
    for sub in range(nb_sub):
        loc = local[:, sub::nb_sub]
        prev = np.full_like(loc, -np.inf)
        prev[:, 1:] = np.maximum.accumulate(loc, axis=1)[:, :-1]
        sk = ((loc - prev) < math.log(thresh)).all(axis=0)
        sk[0] = False
        skip[sub::nb_sub] = sk
    return skip


def runs(seq_bool):
    """lengths of the runs of True in a 1-D bool array"""
    x = np.concatenate(([0], seq_bool.astype(np.int8), [0]))
    d = np.diff(x)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def attn_out(s, v, token_keep):
    s = np.where(token_keep[None, :], s, -np.inf)
    p = np.exp(s - s.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True)) @ v.astype(np.float64)


def analyze(entries, shape, nb_sub, thresh, with_err):
    seq, nq, nk, d = shape
    grp = nq // nk
    total = skipped = 0
    lens, errs = [], []
    for q, k, v in entries:
        for h in range(nk):
            s = scores(q, k, h, grp)
            m = skip_mask(s, nb_sub, thresh)
            total += m.size
            skipped += int(m.sum())
            n = min(m.size, nb_sub)
            for sub in range(n):
                lens.append(runs(m[sub::n]))
            if with_err:
                full = attn_out(s, v[h], np.ones(seq, bool))
                got = attn_out(s, v[h], ~np.repeat(m, TILE)[:seq])
                errs.append(np.linalg.norm(got - full, axis=1) / np.linalg.norm(full, axis=1))
    lens = np.concatenate(lens) if lens else np.zeros(0, int)
    frac = skipped / total
    r = {"frac": frac, "iid": 1 / (1 - frac) if frac < 1 else float("inf")}
    if lens.size:
        srt = np.sort(lens)
        cum = np.cumsum(srt)  # tiles covered by runs up to this length
        r.update(mean=lens.mean(), p50=np.median(lens), p90=np.percentile(lens, 90), max=lens.max(),
                 tiles_in_long=float(lens[lens >= 8].sum() / lens.sum()),
                 tile_median=int(srt[np.searchsorted(cum, cum[-1] / 2)]))
    if with_err:
        e = np.concatenate(errs)
        r.update(err_med=float(np.median(e)), err_max=float(e.max()))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("capture")
    ap.add_argument("--nbsub", default="1,2,4", help="thread blocks per sequence (XQA_NB_SUB_SEQ) to evaluate")
    ap.add_argument("--thresh", default="0.001,0.01,0.1,1")
    ap.add_argument("--synthetic-entries", type=int, default=8)
    ap.add_argument("--checksums", action="store_true", help="print per-entry checksums (compare with the C++ reader)")
    args = ap.parse_args()
    entries, shape = load(args.capture)
    seq, nq, nk, d = shape
    print(f"{args.capture}: {len(entries)} entries, seq {seq}, {nq} Q / {nk} KV heads, head dim {d}, "
          f"{-(-seq // TILE)} tiles of {TILE} per (entry, KV head)")
    if args.checksums:
        for e, (q, k, v) in enumerate(entries):
            w = lambda a: float((a.astype(np.float64).ravel() * (np.arange(a.size) % 7 + 1)).sum())
            print(f"CHECKSUM entry={e} q={w(q):.6f} k={w(k):.6f} v={w(v):.6f} "
                  f"k[h1][pos5][3]={k[1, 5, 3]:.6f} v[h{nk - 1}][pos{seq - 1}][{d - 1}]={v[nk - 1, seq - 1, d - 1]:.6f}")
        return
    for e, (q, k, v) in enumerate(entries):
        big = sum(int((np.abs(a) > 448 * 0.25).sum()) for a in (k, v))
        print(f"  entry {e}: |Q| max {np.abs(q).max():.3g}, |K| max {np.abs(k).max():.3g}, |V| max {np.abs(v).max():.3g}; "
              f"K/V elements outside FP8 range at the harness scale 0.25 (|x| > 112): {big}")
    syn = synthetic(args.synthetic_entries, shape)
    hdr = (f"{'input':9} {'nbsub':>5} {'thresh':>6} {'skipped':>8} {'mean run':>8} {'iid mean':>8} {'x iid':>6} "
           f"{'p50':>4} {'p90':>5} {'max':>5} {'half of skips in runs >=':>24} {'in runs >=8':>11} {'out err med/max':>16}")
    print(hdr)
    for nb_sub in [int(x) for x in args.nbsub.split(",")]:
        for th in [float(x) for x in args.thresh.split(",")]:
            real = analyze(entries, shape, nb_sub, th, with_err=True)
            # random inputs at the threshold that skips the same fraction (bisection in log space), so run lengths
            # are compared at matched sparsity; this threshold is what the job's random-input control should use
            lo, hi = math.log(1e-3), math.log(50.0)
            for _ in range(14):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if analyze(syn, shape, nb_sub, math.exp(mid), False)["frac"] < real["frac"] else (lo, mid)
            syn_th = float(f"{math.exp((lo + hi) / 2):.3g}")
            for name, t, r in (("real", th, real), ("synthetic", syn_th, analyze(syn, shape, nb_sub, syn_th, False))):
                if "mean" not in r:
                    print(f"{name:9} {nb_sub:5d} {t:6g} {r['frac']:8.1%}  (no skipped tiles)")
                    continue
                err = f"{r['err_med']:.2e}/{r['err_max']:.2e}" if "err_med" in r else ""
                print(f"{name:9} {nb_sub:5d} {t:6g} {r['frac']:8.1%} {r['mean']:8.2f} {r['iid']:8.2f} "
                      f"{r['mean'] / r['iid']:6.2f} {r['p50']:4.0f} {r['p90']:5.0f} {r['max']:5d} "
                      f"{r['tile_median']:24d} {r['tiles_in_long']:11.1%} {err:>16}")

if __name__ == "__main__":
    main()
