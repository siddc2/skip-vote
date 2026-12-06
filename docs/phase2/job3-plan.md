# Job 3 plan: what it runs, why, and what it costs

Script: `scripts/delta/job3.sbatch`. Status: **written, not submitted. It waits for Sidd's approval.**

## Steps on Delta, in order

1. **Get the code to Delta:** `scripts/dssh 'cd ~/cs598-skip-vote && git pull'`, or `scripts/sync_to_delta.sh`. No GPU.
2. **Build 8 new variants on the login node** (no GPU charge, roughly 20–40 min), with M1 and M2 each at D=2 and D=3, BF16 and FP8:
   `scripts/delta/build.sh paper_{bf16,fp8}_skipD{2,3}_nopdl_{m1,m2}` (brace-expanded to 8 names).
   Then verify with `grep -c CS598_KERNEL <build>/unitTests`. Every other binary job 3 uses is already built from
   October. The kernel source hasn't changed since then, except M1 and M2, which are both off by default.
3. **Check Nsight Compute exists:** `which ncu` on the login node. If the GPU blocks profiling for non-root users,
   section P prints errors and the rest of the job still runs.
4. **Submit:** `sbatch scripts/delta/job3.sbatch` (1 H200, batch partition, 60-min cap).

## What each section answers

| Section | Runs | Question | Pass / what we learn |
|---|---|---|---|
| **C** correctness | 34, with reference check | Do M1 and M2 give correct output? (M2 also prints mismatches=0) Does the CUDA 12.9 skip-off build (left unchecked in Oct) pass? | All `OK`. M1/M2 timings count only if C passes and M2 reports 0 mismatches. |
| **S** split check | 32 | With TRT-LLM's split (4 sub-sequences), do we reproduce the artifact's sparsity, and does the FP8 speedup gap close? | Sparsity within about 1 point of the artifact's 16K column. FP8 speedup compared with the artifact's (1.33× at 79%). |
| **P** profile | 12 Nsight Compute reports | Where do FP8 skip-on cycles go? Is it the vote wait or per-tile work? | Warp stall reasons, skip vs no-skip. Decides whether M2 is worth building. |
| **Z** depth at TRT split | 72 | Does depth still matter at real TRT-LLM settings? | The depth model predicts BF16 within ~1% for every D. |
| **M** M1/M2 timing | 96 | Does hoisting the page lookup help? And M2, the best case for prefetching: if the votes were known ahead of time, does D=2 match D=3, and does FP8's zero-sparsity cost go away? | stock vs m1 vs m2, paired, same job. M2 answers RQ2's upper bound directly. |
| **L** length sweep | 24 | Does skip's cost change at 4K / 64K / 128K? | Zero-filled inputs (timing only). |

## Cost

- **Estimate:** about 45 min of GPU time. Job 1 averaged about 5 s per run; this job has ~260 runs plus 12
  profiles at ~1–2 min each. Batch partition is charged at 3×, so that's **about 2.3 allocation hours**, with the
  60-min cap setting the **maximum at 3 h**.
- **Budget:** Sidd's account showed 7 h left in October (about 2.15 h used of 10). After this job, about 4–5 h
  would remain.
- **Queue:** waits can be several hours, so submit early in the day.

## After the job

1. Copy logs back: `scripts/dssh 'cat <out>'` or `git push` from Delta.
2. Run `python3 analysis/parse_sweep.py results/raw/<dir>`.
3. Compare against the predictions in `docs/phase2/depth-model.md` and `docs/phase2/artifact-diff.md`.
