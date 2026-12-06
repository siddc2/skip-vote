# Job 3 results (Slurm 23739848)

Ran 2026-11-11 06:01–06:27 on gpue08 (1 H200), commit 334be94, 25m49s (about 1.3 allocation hours). All builds have
launch overlap off (`_nopdl`). Raw data: `results/raw/20261111-0601-gpue08-job3/`, containing `job3.out`, `sweep.csv`,
`ncu/` (details pages) and `ncu-raw/` (raw metrics for the 4 FP8 reports). The full `.ncu-rep` files stay on Delta in
`/work/<project>/<user>/cs598/job3-23739848/` and are not committed.
"TRT split" means `XQA_NB_SUB_SEQ` is set to TensorRT-LLM's runtime rule (`analysis/multiblock.py artifact()`).
Every number below is **measured**.

## Headline

1. **Our setup now reproduces the paper's artifact.** At TRT split, sparsity matches the artifact at every threshold
   (within 0.6 points), and so do the speedups, FP8 included. The FP8 gap from October was caused by the split.
2. **Prefetching can't help much.** M2 replays the recorded votes, so the V loads never wait on the vote. It gains
   at most **2.2%**, and usually under 1%. M1 gains at most 1%. RQ2's upper bound is about 1–2%.
3. **FP8's zero-sparsity cost (3–5% at TRT split, 16% at the harness bs33 point) is not the vote wait.** M2 doesn't
   remove it, and neither does a larger D. Nsight Compute shows that skip-on runs 11% more instructions.
4. **D still matters at TRT split, but at different points.** BF16 swings by up to 17% depending on D. The depth
   model predicted at most 1%; that prediction failed.

## C: correctness

All 34 runs passed the reference check: M1 and M2 at D=2 and D=3, BF16 and FP8, bs4/4K and bs2/16K, thresholds 0
and 0.5. Both CUDA 12.9 skip-off builds also passed, which closes the item left open in October.
M2 reported **0 mismatches in all 48 M2 runs**, including the 1,024-CTA runs at threshold 1.0, where about 52% of
tiles are skipped. In other words, the replayed votes always matched the live ones.
Caveat: the reference-checked M2 runs used small shapes, where few tiles are skipped. At the large shapes, the
evidence for correctness is only that the mismatch count was 0, so every V load matched stock's.

## S: split check (paper shape, bs64, 16K, 1,024 CTAs)

Sparsity (skipped tiles):

| BF16 threshold | 0.5 | 0.7 | 1.0 | 1.5 | 2.0 | 5.0 |
|---|---|---|---|---|---|---|
| Ours, TRT split | 2.7% | 20.3% | 51.9% | 79.4% | 89.5% | 98.0% |
| Artifact 16K | 2.7% | 19.7% | 51.6% | 79.3% | 89.4% | 98.0% |

| FP8 threshold | 0.05 | 0.1 | 0.2 | 1.0 | 5.0 |
|---|---|---|---|---|---|
| Ours, TRT split | 1.6% | 6.6% | 16.9% | 51.9% | 79.2% |
| Artifact 16K | 1.7% | 6.5% | 16.4% | 51.6% | 79.1% |

Speedups. Each skip-on time is divided into two baselines: our skip-off time, and our skip-on time at threshold 0.

| | ~52% skipped | ~79% | 98% | zero sparsity |
|---|---|---|---|---|
| BF16 ours, vs skip-off | 1.36× | 1.54× | 1.68× | 1.07× |
| BF16 ours, vs skip-on at thr 0 | 1.27× | 1.44× | 1.57× | — |
| BF16 artifact | 1.26× | 1.43× | 1.55× | 0.998× |
| FP8 ours, vs skip-off | 1.19× | 1.37× | — | 0.97× |
| FP8 artifact | 1.17× | 1.33× | — | 0.943× |

- **FP8:** the October gap is gone. At 52% we used to get 1.00×; now we get 1.19×, against the artifact's 1.17×.
- **BF16:** relative to skip-on at threshold 0, our speedups match the artifact's within 1 point. Relative to
  skip-off, ours are higher, because our skip-off time is 7% slower than skip-on even with nothing skipped. That is
  a wave-count effect: 1,024 CTAs run as 2.6 waves at 3 CTAs/SM versus 3.9 waves at 2/SM (see Z). The artifact's
  skip-off ran with launch overlap on, which changes CTA placement.
- **Absolute times:** our skip-off is 0.536 ms BF16 and 0.275 ms FP8, against the artifact's 0.486 and 0.262 (with
  overlap on). Our skip-on at threshold 0 is 0.501 and 0.283, against 0.487 and 0.277.

## Z: zero-sparsity cost and depth at TRT split (16K, threshold 0)

> **Caveat added 2026-11-14:** configs at 3 blocks/SM (llama BF16 D3, all FP8) ran 2.5–6.7% slower in this job than
> in the final job (same build config and GPU model); 2-blocks/SM configs reproduce within ~0.4%. The llama BF16
> "D3 worst by up to 7.4%" below does not hold within one job: see docs/phase2/oracle-depth.md (final job).

Each value is skip-off ms ÷ variant ms, so >1 means the variant is faster. CTAs/SM is shown in parentheses.

| | CTAs | D=2 | D=3 (stock) | D=4 |
|---|---|---|---|---|
| paper BF16 bs33 | 1056 | 0.990 (3) | 0.996 (2) | 0.996 (2) |
| paper BF16 bs64 | 1024 | 0.995 (3) | **1.070** (2) | 1.068 (2) |
| paper BF16 bs99 | 792 | 0.997 (3) | 0.999 (2) | 0.998 (2) |
| paper BF16 bs128 | 1024 | 0.998 (3) | **1.076** (2) | 1.076 (2) |
| llama BF16 bs33 | 1056 | 0.998 (4) | **0.964** (3) | 0.992 (2) |
| llama BF16 bs64 | 1024 | 0.999 (4) | **0.926** (3) | 1.002 (2) |
| llama BF16 bs99 | 792 | 1.000 (4) | **1.155** (3) | **1.166** (2) |
| llama BF16 bs128 | 1024 | 1.000 (4) | **0.927** (3) | 1.008 (2) |
| paper FP8 bs33 / 64 / 99 / 128 | | .965 / .973 / .987 / .988 | .958 / .972 / .981 / .979 | .961 / .974 / .980 / .983 |
| llama FP8 bs33 / 64 / 99 / 128 | | .998 / .994 / .997 / .988 | 1.008 / .992 / .994 / .990 | 1.006 / .991 / .993 / .991 |

Paper FP8 at bs4 and bs16 with stock D=3: 0.955 and 0.947. BF16 at the same points: 1.025 and 0.978.

- **RQ1 still holds at TRT split.** The best D depends on shape × batch, and stock D=3 is the worst choice for llama
  BF16 at bs33, 64 and 128, by up to 7.4%. The bs99 penalty seen with the harness split is gone, as predicted.
- **The pattern** is in CTAs per wave. 792 CTAs fill exactly 2 waves at 3/SM (llama D3 is 15% faster). 1,024 CTAs
  leave 2.6 waves at 3/SM, which is slow for both shapes, whichever D produces it.
- **The depth model failed here:** mean error 0.038, max 0.17, and the best D picked within 1% at only 5 of 8 points.
  It smooths out partial last waves more than the hardware does. Capping how fast a lone CTA can run made the
  fit worse (laptop test), so the cause is open.
- **FP8 costs 1–5% and D doesn't recover it,** consistent with Phase I Finding 5.

## M: M1 hoist and M2 recorded-vote replay (TRT split, 16K)

Each value is stock ms ÷ variant ms (>1 = faster), for bs 4/33/64/128 × threshold 0 and 1.0 × D 2/3 × BF16/FP8.

- **M1:** 0.999–1.010×, median about 1.002×. Within run-to-run spread except at bs4 (+0.5 to 1%).
- **M2:** 0.996–1.022×, median about 1.006×. Largest at bs4 BF16 D=2 (+1.9 to 2.2%), where there are the fewest CTAs
  to hide latency.
- **M2 does not make D=2 match D=3** where they differ (BF16 bs64: D2 0.539 vs D3 0.502 ms). That gap is occupancy
  and wave count, not exposed vote latency.
- **M2 does not remove FP8's cost.** FP8 bs4: skip-off 0.0383 ms, M2 0.0401 ms, stock skip-on 0.0403 ms.

**RQ2 conclusion:** with this kernel, the vote wait is already almost completely hidden, at D=2 as well as D=3. A
perfect vote predictor would save about 1–2%. A real estimator can't beat that, so it isn't worth building.

## L: length sweep (zero-filled inputs, threshold 0, TRT split, stock D=3)

| | bs8 4K | bs8 64K | bs8 128K | bs32 4K | bs32 64K | bs32 128K |
|---|---|---|---|---|---|---|
| BF16 (skip-off ÷ skip-on) | 1.030 | 0.934 | 0.972 | 0.944 | 1.084 | 1.091 |
| FP8 | 0.905 | 0.977 | 0.969 | 0.946 | 0.978 | 0.988 |

- BF16 swings both ways (±9%), again following CTA count and occupancy.
- FP8's cost is largest at short sequences and small batches (10% at bs8/4K), and shrinks with length (1–3% at 64K
  and up).

## P: Nsight Compute (FP8 skip-off vs skip-on, D=3, threshold 0)

| | harness bs33 (132 CTAs, 1/SM) | TRT bs64 (1,024 CTAs) |
|---|---|---|
| Kernel time | 190.8 → 226.7 µs (0.84×) | 277.5 → 284.7 µs (0.975×) |
| Instructions executed | +11.5% | +11.0% |
| DRAM throughput | 61% → 51% | 81% → 79% |
| Warps per scheduler (active / eligible) | 3.0 / 0.39 → 0.37 | 8.6 / 0.93 → 8.2 / 1.06 |
| Stall cycles per instruction | 8.8 → 9.5 (long-scoreboard +0.6, the rest flat) | 15.8 → 14.4 |

- **Reading:** skip-on adds about 11% more instructions in every configuration (the per-tile max, the vote, and
  the extra pipeline bookkeeping).
  - With many CTAs (TRT split), other warps hide most of it, so the cost is 2.5%.
  - With 1 CTA per SM (3 warps per scheduler), nothing hides it: the extra instructions and longer global-memory
    waits (long-scoreboard) push DRAM throughput from 61% down to 51%.
  - BF16 (also +11% instructions) does more memory traffic per instruction, so it isn't instruction-limited and
    shows no cost.

### Per-instruction view (added 2026-11-11, from the saved reports; no GPU)

`ncu --import <rep> --page source --print-source sass` exports per-SASS-instruction warp-stall samples and execution
counts (`results/raw/20261111-0601-gpue08-job3/ncu-sass/`). Each sample goes into one of four buckets:
- **waiting on an mbarrier:** `SYNCS…TRYWAIT`, `NANOSLEEP`, or the spin branch around them
- **warps idle at the kernel-level barrier:** warps that are finished and waiting on the rest
- **WGMMA waits:** `DEPBAR`
- **other work:** everything else

| FP8, skip-off → skip-on D=3 | harness bs33 (1 CTA/SM) | TRT bs64 (1,024 CTAs) |
|---|---|---|
| All stall samples | 21,382 → 25,740 (**+20%**) | 27,318 → 29,031 (**+6%**) |
| Waiting on an mbarrier | 6,622 → 9,214 (**+2,592**, 60% of the increase) | 10,872 → 10,395 (−477) |
| Warps idle at the end | 3,541 → 4,402 (+861) | 30 → 43 |
| WGMMA waits | 857 → 822 | 597 → 656 |
| Other work | 10,362 → 11,302 (+940) | 15,819 → 17,937 (**+2,118**, all of the increase) |
| Instructions in "other work" | +12.0% | +13.1% |

**Reading:** the FP8 skip cost behaves differently in two regimes.
- **Low occupancy** (1 CTA/SM, the 16% case): most of the extra time is warps waiting at pipeline handshakes. With
  skip on, every tile adds a step to the chain: the GEMM0 warps compute the tile max, cast the vote, and pass it
  through `skipSoftmaxXBar` before the V warp and the softmax/GEMM1 warps can move on. M2 takes only the V load off
  that chain, which is why it barely helps. The rest of the chain stays serial, and there are no other CTAs to fill
  the gaps.
- **High occupancy** (TRT split, the 2.5% case): waiting doesn't increase, because other CTAs fill the gaps. What
  remains is roughly 13% more executed instructions (tile max, vote, extra barrier traffic, index math). FP8 tiles
  move half the bytes of BF16 tiles, so that per-tile work is a larger share of the time.

**Not verified:** which specific mbarrier the extra waits are on. The SASS shows shared-memory offsets (for example
`[R10+0xb8a8]`); mapping them to `SharedMem` fields would need a `-lineinfo` build or an `offsetof` printout. That's
cheap on the login node, but not done.

## What changes in the project story

- **Finding 1 (BF16 matches the artifact) holds,** now at the artifact's own split. The FP8 mismatch is resolved: same
  split, same speedups.
- **Findings 3–4 (zero-sparsity cost and best D depend on wave rounding) hold at TRT split,** but at different
  batch sizes. The report should give both splits' tables.
- **Finding 5 (FP8's cost isn't hidden vote latency) is now confirmed directly by M2.** ncu: at low occupancy it's
  the serial per-tile handshake chain; at high occupancy it's about 13% extra instructions.
- **RQ2:** the recorded-vote bound is about 1–2%, so the proposal's prefetch premise doesn't hold for this kernel.
  That is a clean negative result. The estimator stretch goal should be dropped. Remaining Phase II time is better
  spent explaining the occupancy and wave effect (the D choice is worth up to 17%) and the FP8 instruction overhead.
