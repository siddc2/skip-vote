# Occupancy-aware depth model (Phase II track 3)

2026-11-10. Laptop only. Code: `analysis/depth_model.py` (run it to regenerate every number here).

## What it is

A small simulator that predicts how long a launch takes from four inputs: its CTA count, CTAs per SM for each D,
the SM count (132), and one measured curve. That curve is the share of DRAM peak the GPU reaches when every SM
holds k CTAs. Measured in job 1 (BF16 skip-off):

| CTAs per SM | Share of DRAM peak |
|---|---|
| 1 | 78% |
| 2 | 94% |
| 3 | 95% |
| 4 | 95% |

CTAs are handed out round-robin, and a new one starts when an old one finishes (PDL off). An SM holding k CTAs
moves data at F[k]/132 of peak, shared equally among them. Kernel internals don't appear anywhere. The model
claims that in BF16, depth affects speed only through CTAs per SM.

## How well it fits (BF16, 16K, zero sparsity, our harness's split)

- **29 measured points** from jobs 1 and 2. The mean error in the skip-off ÷ variant ratio is 0.017; the max is 0.083.
- It **picks the best D (within 1%) at all 8 depth-sweep points.**
- It gets the direction right everywhere: every penalty and every win.
- It **underestimates the size** of the swings:

| Point | Measured | Model |
|---|---|---|
| Paper bs128, D = 3/4 | 1.13 | 1.04 |
| Llama bs64, D = 3 | 0.90 | 0.95 |

  The likely cause is that the model treats each wave's tail as perfectly synchronized, while real CTAs finish
  staggered. The model also ignores the multi-block reduction kernel, which is the same for every D.

## Predictions (projected, not measured)

| Split rule | Where D matters (BF16, 16K, bs 16–128) |
|---|---|
| **Our harness's default** (what jobs 1–2 used) | Paper bs99: D=2 best, about 7%. Paper bs128: D=3/4 best. Llama bs64/66: D=2 best, about 5%. Elsewhere: flat. |
| **TensorRT-LLM's runtime rule** (what the artifact and real serving use) | **Everywhere ≤ 1%.** D = 2 is best or tied at every point, and D = 3 never wins by more than 0.4%. |

## Why this matters

- At real TensorRT-LLM settings, BF16's extra pipeline slot buys nothing. It is pure shared-memory cost, small
  but never positive. The ±10% swings in our midterm deck exist only at the harness's split.
- **RQ1's answer becomes:** "in BF16, D's effect is set by wave rounding. At TRT-LLM's split there are enough
  CTAs (792–1,056) that rounding barely matters, so D = 2 is as good as D = 3."
- **The check:** job 3 reruns the D sweep with `XQA_NB_SUB_SEQ` set to TRT-LLM's rule. If the BF16 ratios stay
  within about 1% of 1.0, the model is confirmed. If not, the model is missing something, and that is worth
  knowing too.
- **The model does not cover FP8.** There, skip costs real per-tile work (Finding 5), and CTAs per SM don't
  change with D.

## Outcome (job 3, 2026-11-11): prediction failed

At TRT split the model predicted that BF16 D matters by ≤1%. Measured: up to 7.6% for paper (bs64/128, 1,024 CTAs) and
up to 17% for llama (bs99, 792 CTAs). Across those 8 points: mean error 0.038, max 0.17, best D within 1% at 5/8.
The model smooths partial last waves more than the hardware does. Capping how fast a lone CTA can run made the fit
worse, so the cause is still open. See docs/phase2/job3-results.md §Z.
