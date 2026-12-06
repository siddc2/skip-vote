# Correctness results (Slurm 23823562)

Ran 2026-11-12 17:37–17:46 on gpue05, commit 8cdd763, 8m55s (about 0.45 allocation hours). Log:
`results/raw/20261112-1737-gpue05-correctness/correct.out`. Output dumps stay on Delta in
`/work/<project>/<user>/cs598/correct-23823562/` (not committed). Plan: `docs/phase2/correctness-plan.md`.

## Answer

**Our kernel produces exactly the same output bytes as the paper's kernel.** That holds for every configuration
tested, and so does every variant of ours (D=2, D=4, M1, M2, block stats). 82 runs, 12 configurations, and every
configuration has a single output hash.

| Config (bs64, paper shape) | Split | Builds compared | Hash |
|---|---|---|---|
| BF16 16K skip-off | 4 | ours, artifact | `1e8cbbed1f6a1e8c` |
| BF16 16K threshold 0 | 4 | 8 of ours (D2/D3/D4, stats, M1 at D2/D3, M2 at D2/D3) + artifact skip + artifact stats + ref-check run | `1e8cbbed1f6a1e8c` (= skip-off) |
| BF16 16K threshold 1.0 (52% skipped) | 4 | the same 10 + repeat + ref-check run | `67bbc92242fa4874` |
| BF16 16K threshold 2.0 (89%) | 4 | the same 10 | `2f0004e519fa8179` |
| FP8 16K skip-off | 4 | ours, artifact | `0ef542450af86fe8` |
| FP8 16K threshold 0 | 4 | as BF16 | `0ef542450af86fe8` (= skip-off) |
| FP8 16K threshold 1.0 (52%) | 4 | as BF16 | `81b5969aef356d70` |
| FP8 16K threshold 5.0 (79%) | 4 | as BF16 | `8fbe01b53cd5ddba` |
| BF16 / FP8 16K threshold 1.0 | 1 (harness) | ours D3, D2, D2+M2, artifact | `5be38f1afc27c497` / `8eec4929221dd1d4` |
| BF16 / FP8 64K threshold 1.0 | 4 | ours D3, artifact | `dc527b061ff3b83c` / `b12b6ed6f56b213c` |

What this establishes:
1. **Same output as the paper.** The artifact's kernel (fork `ae01297`, kernel files untouched, `artifact-kernel/`)
   and our stock kernel give byte-identical output on identical inputs, both skip-on and skip-off, at both splits
   and at 16K and 64K.
2. **Our changes don't change the output.** D=2, D=4, M1 and M2 are byte-identical to stock at every threshold,
   including 89% and 79% skipped. This is the claim the project rests on: we change when memory moves, never what
   is computed.
3. **Deterministic.** A repeated run of the same build gives the same bytes.
4. **Skipping with nothing skipped is exact.** Threshold 0 is byte-identical to the skip-off build in both kernels.
5. **The skip counts match too:** 40,802 / 78,643 tiles at BF16 1.0 and 40,801 at FP8 1.0, the same for ours and the
   artifact's stats builds.

## Reference check at the full shape (approximate, host attention)

| | Threshold 0 | Threshold 1.0 |
|---|---|---|
| BF16 | pass | pass |
| FP8 | pass | **fail** |

The FP8 failure at 1.0 is shared with the paper's kernel, because both produce the same bytes
(`81b5969aef356d70`). So it isn't caused by anything we changed. The most likely cause is that the host reference
and the kernel disagree on whether a few borderline tiles get skipped. In FP8, the tile max is computed on
dequantized values, so rounding can push a tile across the threshold one way in the kernel and the other way in the
reference. A tile skipped by one and not the other moves the output past the 0.15 tolerance. The host reports
34,000 / 65,536 tiles skipped. It counts differently from the kernel's 40,801 / 78,643, so the two numbers can't be
compared directly.

~~Not verified: the number of mismatched elements.~~ Settled by the two diagnosis jobs below.

## Why the FP8 reference check fails (Slurm 23843337 refdiag, 23844979 refdiag2)

**Answer: every FP8 reference-check error comes from a tile the kernel and the host reference voted differently on,
and every one of those tiles sits within 0.0064 of the threshold (in log units).** The kernel isn't computing
attention wrong. On a few dozen of 65,536 tiles, FP8 rounding in the tile max puts the kernel and the reference on
opposite sides of the skip line. A tile one of them skips and the other keeps moves that head's output past the
0.15 tolerance. BF16 has zero disagreeing tiles and passes.

refdiag (2026-11-12, 58 s) counted the errors per (request, KV head). refdiag2 (2026-11-13 05:27, 72 s, logs
`results/raw/20261113-refdiag2/refdiag2.out`) dumped the kernel's live votes from the M2 build (same bytes as stock:
`CS598_M2 mismatches=0`, hashes unchanged) and the reference's per-tile decisions, then compared them tile by tile
(`analysis/vote_compare.py`). bs64, 16K, paper shape:

| Run | Tiles that disagree (of 65,536) | max / median \|margin\| | Heads with a disagreeing tile | Heads with errors | Errors on heads with no disagreeing tile |
|---|---|---|---|---|---|
| FP8 thr 1.0, split 4 | 23 (11 ref-only skip, 12 kernel-only) | 0.0056 / 0.0013 | 23 | 5 (82 elements, max err 0.39) | **0** |
| FP8 thr 0.5, split 4 | 16 (7 / 9) | 0.0064 / 0.0010 | 16 | 1 (10 elements, 0.20) | **0** |
| FP8 thr 1.0, split 1 | 14 (9 / 5) | 0.0033 / 0.0007 | 14 | 11 (534 elements, 1.68) | **0** |
| BF16 thr 1.0, split 4 | **0** | — | 0 | 0 (max err 0.0005) | — |

- Every head with errors has a disagreeing tile. The reverse doesn't hold: most single flips stay within tolerance.
  Whether a flip breaks the tolerance depends on how much that tile weighs in the output.
- Both directions occur in roughly equal numbers, so the reference isn't consistently stricter or looser than the
  kernel. It's rounding noise at the boundary.
- The flipped tiles are ones the paper's kernel flips too: same output bytes as the artifact (`81b5969aef356d70` at
  FP8 thr 1.0).
- The "near threshold" counters from refdiag (|margin| < 0.05) could not separate good heads from bad, because
  every head has about 5 tiles that close. The tile-by-tile comparison was needed.

**Threshold > 1 in the reference (bug in our harness, fixed 2026-11-12).** refdiag showed FP8 thr 5.0 wrong on all
256 heads. The artifact keeps skipping when threshold > 1 (`SKIP_SOFTMAX_ATTN_FIX_THRESHOLD_GREATER_THAN_ONE`). We
ported that rule into the kernel on Oct 13, but not into the host reference, so the reference skipped nothing. With
the reference fixed (refdiag2):

| Run (stock, split 4) | Before fix | After fix |
|---|---|---|
| BF16 thr 2.0 (89%) | not run | **pass** (max err 0.002) |
| BF16 thr 5.0 (98%) | not run | 2 elements on 1 of 256 heads (0.21) |
| FP8 thr 5.0 (79%) | 256 / 256 heads wrong | 693 elements on 9 heads (3.1) |

These three runs used the stock build, which has no vote dump, so their remaining errors aren't attributed tile by
tile. They follow the same pattern (a handful of heads, everything else exact) and the reference again reports
about the same sparsity as the kernel. Calling them borderline flips is **likely but not shown**.

**What to say:** our output is byte-identical to the paper's kernel. Where the approximate host reference disagrees
(FP8 only), the cause is a few borderline skip votes (≤0.04% of tiles, all within 0.0064 of the threshold) that come
out differently under FP8 rounding. The reference check can't be made exact for FP8 skip-on, and the byte-identity
gate against the artifact is the correctness criterion we rely on.
