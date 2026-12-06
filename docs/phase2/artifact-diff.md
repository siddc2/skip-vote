# Why the same threshold skips more blocks for us than in the artifact

2026-11-10. Laptop-only analysis; no GPU time. Artifact sources were fetched from
`pengbowang-nv/TensorRT-LLM@ae01297` (`cpp/kernels/xqa/{test/test.cpp, run_skip_softmax_perf.py,
mha_sm90.cu, defines.h, parse_skip_softmax_log.py}`) and `cameronshinn/blasst-ae-mlsys26/hopper_decode/README.md`.

## Answer

The two harnesses split each sequence across a different number of CTAs. The artifact splits every paper-config
sequence 4 ways (1,024 CTAs at batch 64), while ours doesn't split it at all (256 CTAs). The skip vote compares
each tile against the running maximum **inside its own CTA**. A CTA that walks 256 tiles builds up a higher
running maximum than one that walks 64, so it skips more.

**Evidence:** ours at 16K matches the artifact at **64K**, where its CTAs also walk 256 tiles each. That holds for
every threshold and for both data types.

| Threshold | Ours BF16 16K (256 tiles/CTA) | Artifact BF16 64K (256 tiles/CTA) | Artifact BF16 16K (64 tiles/CTA) |
|---|---|---|---|
| 0.5 | 23.1% | 22.9% | 2.7% |
| 0.7 | 55.1% | 54.6% | 19.7% |
| 1.0 | 79.9% | 79.8% | 51.6% |
| 1.5 | 93.1% | 93.2% | 79.3% |
| 2.0 | 96.8% | 96.9% | 89.4% |
| 5.0 | 99.5% | 99.5% | 98.0% |

| Threshold | Ours FP8 16K | Artifact FP8 64K | Artifact FP8 16K |
|---|---|---|---|
| 0.05 | 18.5% | 18.3% | 1.7% |
| 0.1 | 34.2% | 33.7% | 6.5% |
| 0.2 | 51.1% | 50.3% | 16.4% |
| 1.0 | 79.8% | 79.7% | 51.6% |
| 5.0 | 93.1% | 93.1% | 79.1% |

Ours comes from `results/raw/20261014-1734-sweep1/sweep.csv` (`skipD3stats` rows, skipped / total). The artifact's
numbers come from its README.

## Where the difference is in the code

`computeNbSubSeqPerSeqHopperF8MHA` (the host function that picks how many CTAs share one sequence) differs:

- **Ours** (upstream main @823851e) uses `round((SMs*3 / (bs*kvHeads)) * 0.25)`. That's 1 for every paper-shape batch ≥ 32.
- **Artifact** uses constants "inlined from decoderXQAConstants.h", i.e. the rule TensorRT-LLM itself uses at
  runtime: start at seq/128 blocks, cap at sqrt(8×that), then shrink toward 8 waves. At bs64 / 16K that gives 4.

`python3 analysis/multiblock.py` prints both rules for every shape, batch and length we've used.

Everything else checked is the same: the harness's data generation (Q, K, V ~ N(0,1), `SEED` default 0), the
`Perf` test's `runTest` arguments, threshold → scale (thresh × seqLen), sparsity counting, and the kernel's vote
logic. The kernel diff is not "all RoPE/sliding-window": this launch-side function differs too, and the
2026-10-13 provenance check missed it.

Both builds honor `XQA_NB_SUB_SEQ=<n>` to override the rule, so the fix needs no code change.

## What it changes

1. **The threshold mismatch is explained.** It doesn't come from the data, the seed, or the kernel's math.
2. **The FP8 gap to the artifact may be the same cause.** The artifact timed 1,024 CTAs plus a cross-CTA reduction
   at bs64; we timed 256 CTAs. Our earlier reading, that "forcing 2 CTA/SM reproduces the artifact's absolute
   times, so their build ran at 2/SM", should be retracted. A different split is the simpler explanation. To be tested.
3. **Our wave-rounding results may not carry over to real TensorRT-LLM.** Findings 3 and 4 (zero-sparsity cost and
   best D vs batch) were measured with our harness's split: 132–528 CTAs at bs 33–128. With TensorRT-LLM's rule,
   the paper shape launches 792–1,056 CTAs there. Example: bs99 becomes 792 CTAs, which is exactly 3 waves at
   2/SM and 2 waves at 3/SM, so the 9% penalty we reported at bs99 should disappear. The findings still hold for
   the harness default, but the report has to say which split was used. The checkpoint needs a rerun with
   `XQA_NB_SUB_SEQ` set from the artifact rule.
4. **Sparsity depends on tiles per CTA, not just the threshold.** That makes the split a third lever beside D and
   occupancy. It matters for RQ2 too: shorter per-CTA walks make the first tiles' votes less predictable.

## Proposed GPU check (part of job 3, needs approval)

- Paper shape, bs64, 16K and 64K, BF16 and FP8, the artifact's threshold list, `XQA_NB_SUB_SEQ=4`.
  - **Expect:** the artifact's sparsity column within about 1 point.
  - **Then:** compare speedups to the artifact's at the same split.
- Zero-sparsity cost and the D = 2/3/4 sweep at bs 33/64/99/128 with `XQA_NB_SUB_SEQ` from `artifact()` in
  `analysis/multiblock.py`.
