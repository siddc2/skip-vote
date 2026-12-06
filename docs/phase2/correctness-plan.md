# Correctness job: does our kernel produce the same output as the paper's?

Written 2026-11-11, after the professor asked that correctness come first. Script: `scripts/delta/correctness.sbatch`.

## What was missing
- **The reference check is approximate.** It compares against a host attention reference with an absolute tolerance of
  0.05 (BF16) or 0.15 (FP8), and every check so far was at small shapes (bs4/4K, bs2/16K).
- **We never compared against the paper's kernel.** The upstream harness computes an output hash only when the
  reference check is on, and our job logs filtered that line out.

## What the job checks
1. **Bit-identical to stock.** Every run prints `CS598_HASH`, an FNV-1a hash of the last launch's output bytes. At the
   paper's shape (bs64, 16K, TRT-LLM's split of 4 blocks/seq), BF16 and FP8, thresholds 0 / about 52% / high
   sparsity, all of these must hash the same as stock D=3: D=2, D=4, D=3 with stats, M1 (D=2/3), M2 (D=2/3), and a
   repeat of stock (determinism).
2. **Same output as the paper's kernel.** `artifact-kernel/` is the artifact's XQA tree (fork `ae01297`) with the
   kernel files untouched; see `artifact-kernel/UPSTREAM`. Its harness gets the same hash plus `Perf.cs598_point`
   (the artifact's own `runTest` call, one point per process). It runs on the same inputs (same generator, seed 0)
   and with the same split. Pass criteria:
   - artifact skip-on == our stock skip-on at every threshold
   - artifact skip-off == our skip-off
   - spot checks at our harness's split (1 block/seq) and at 64K
3. **Full-shape reference check:** the host reference at bs64/16K for stock D=3 at thresholds 0 and 1.0, both dtypes.

If any hash differs, the raw outputs are dumped to `$SCRATCH_ROOT/correct-<job>/`, so we can diff them value by
value (rounding-level vs. real error).

## Cost
- About 82 runs. Most of the time is input generation, at about 5–8 s per run, plus 4 host-reference runs, so about
  15–20 min.
- That's about **0.75–1.0 allocation hours**. The 35-min cap sets the maximum at 1.75. About 5.7 h are left.
- Builds on the login node are free: 6 `art_*` variants plus relinks of the 18 `paper_*` variants (only `test.cpp`
  changed).
