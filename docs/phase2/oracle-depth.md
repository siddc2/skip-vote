# Oracle depth: what does choosing D gain over stock D=3? (2026-11-13, laptop only, no GPU)

> **SUPERSEDED 2026-11-14 by the final job (bottom of this file).** The 8% D=4 win below came from job 3's D=3 runs
> being 4–7% slow in that job. With D=3 and D=4 interleaved in one job, D=4 gains ≤2% with nothing skipped and is
> 7–9% *slower* at threshold 1.0. Stock D=3 is the right default. Kept for the record.

Script: `analysis/oracle_depth.py` on job 3's `sweep.csv` (Slurm 23739848: H200, 16K, TRT-LLM split, PDL off,
random inputs). Section Z has D=2/3/4 at threshold 0 for the paper shape (64 Q / 4 KV) and the Llama shape
(32 Q / 8 KV), BF16 and FP8, batch 33/64/99/128. Section M has D=2/3 for the paper shape at thresholds 0 and 1.0.

**Noise.** Job 3 timed each point once per section. The 14 paper-shape D2/D3 points at threshold 0 were timed in
both Z and M (separate processes) and differ by median 0.13%, max 0.47%. Below ~0.5% a gain is not distinguishable
from noise.

## Answer

| | Best D per point vs D=3 (geomean / max) | Points where D=3 isn't best |
|---|---|---|
| Llama BF16 | **5.3% / 8.7%** (bs33 D2 +3.5%, bs64 D4 +8.2%, bs99 D4 +0.9%, bs128 D4 +8.7%) | 4 of 4 |
| Llama FP8 | 0.1% / 0.3% | noise |
| Paper BF16 | 0.0% / 0.0% (D=3 is already best) | 0 of 6 |
| Paper FP8 | 0.4% / 0.9% | about noise |
| Paper shape at threshold 1.0 (D2 vs D3 only) | BF16 0.4% / 1.7%, FP8 0.8% / 1.4% | small |

**Fixed D=4 everywhere** (no per-shape choice) vs D=3, 16 Z points: geomean +1.3%, best +8.7% (Llama BF16 bs128),
worst **−0.15%** (paper BF16 bs64), within noise. In this grid D=4 never loses and wins 3–9% on Llama BF16 at bs 33,
64 and 128.

## What it means

- The gain is concentrated in one place: **Llama-shape BF16**, where D=3 gives 3 blocks/SM and D=4 gives 2. In FP8
  every D gives 3 blocks/SM, so D can't change anything. In paper-shape BF16, D=3 and D=4 both give 2/SM.
  So the lever is **occupancy** (blocks per SM), and D is just one way to set it.
- This **corrects the "D matters by up to 17%" phrasing** used since job 3. 17% is the spread between the best and
  the *worst* D (e.g. Llama BF16 bs99 D2 vs D4); the gain available over stock D=3 is at most 8.7%. Deck updated.
- **For an upstream proposal:** "use D=4" is a one-constant change with no runtime dispatch, and more buffers is the
  safe direction for the race the upstream comment warns about. Not enough evidence yet to propose it:
  * one GPU, 16K only, threshold 0 only for D=4 (section M has no D=4), random inputs;
  * D=4 costs one more V tile of shared memory, so other head dims / shapes may lose occupancy instead;
  * a reviewer will ask why not set occupancy directly (launch bounds or the split count) rather than D.
  Cheap next measurement for the final job: D=3 vs D=4 at Llama BF16 bs 33/64/128 × 4K/16K/64K × threshold 0/1.0.

## Final job (Slurm 23901231, 2026-11-13 23:52 – 11-14 00:24, gpue02, 32 min ≈ 1.6 alloc h)

Script `scripts/delta/final.sbatch`, analysis `python3 analysis/final_depth.py results/raw/20261113-2352-gpue02-final/final.out`.
D=3 vs D=4 interleaved in one job, alternating order, 3 repeats (2 at 64K). TRT-LLM split, PDL off, random inputs.
Repeat spread ≤0.26% at every point.

**Correctness:** D=3 and D=4 print the same CS598_HASH at all 26 points (llama BF16, llama FP8, paper BF16; 4K–64K;
thresholds 0 and 1.0). First byte-identity check of D=4 at the Llama shape and at 64K.

**Llama BF16 (D=3: 3 blocks/SM, D=4: 2/SM), D3 ms / D4 ms (>1 = D=4 faster):**

| bs | 4K thr 0 | 4K thr 1.0 | 16K thr 0 | 16K thr 1.0 | 64K thr 0 | 64K thr 1.0 |
|---|---|---|---|---|---|---|
| 33 | 0.946 | 0.924 | 0.999 | 0.923 | 1.015 | 0.911 |
| 64 | 0.987 | 0.933 | 1.016 | 0.920 | 1.019 | 0.910 |
| 128 | 1.003 | 0.929 | 1.017 | 0.915 | 1.019 | 0.908 |

- **Threshold 1.0 (skipping on): D=4 is 7–9% slower at every point** (geomean 0.919). With tiles skipped, each CTA
  finishes faster, and 3 CTAs/SM keeps the SMs fuller than 2 do.
- **Threshold 0:** D=4 gains 1.5–1.9% at 16K/64K, but loses 5.4% and 1.3% at 4K bs33/bs64 (geomean 1.002).
- **Controls (blocks/SM unchanged):** paper BF16 bs64 D3/D4 = 1.000 at all 4 points; llama FP8 bs64 1.000–1.013.
  So D only matters when it changes blocks/SM, as expected.

**Why job 3 said +8%: cross-job variance at 3 blocks/SM.** Same build config, same GPU model/driver/max clocks,
16K threshold 0, job 3 → final job:

| | blocks/SM | D=3 change | D=4 change |
|---|---|---|---|
| llama BF16 bs33 / 64 / 128 | 3 → 2 | −4.4% / −6.5% / −6.7% | −1.5% / −0.4% / −0.3% |
| llama FP8 bs64 | 3 → 3 | −2.5% | −2.7% |
| paper BF16 bs64 | 2 → 2 | −0.2% | −0.3% |

Configs at 3 blocks/SM ran 2.5–6.7% slower in job 3; at 2/SM they reproduce within ~0.4%. Within a job, repeats agree
to ≤0.26%. Cause unknown (different node: gpue08 vs gpue02; CTA placement at 3/SM was already seen to be
nondeterministic in October). **Rule from now on: only compare variants measured in the same job, interleaved.**
The job 3 Z-section numbers for 3-blocks/SM configs (llama BF16 D3, all FP8) carry this ±7% caveat across jobs.

**Placement (bs64/128, 16K, thr 0, debug builds):** all 132 SMs used in both. CTAs per SM over the launch: D=3
6–9 (bs64: 27/24/35/46 SMs ran 6/7/8/9), D=4 mostly 8 (bs64: 2/28/102 ran 6/7/8). D=4 spreads 1,024 CTAs more
evenly; at threshold 0 that's worth ~2%. Raw per-CTA start times are in the log (CS598_CTA lines) for the report.

**Upstream:** no D=4 proposal. The data supports NVIDIA's D=3 default; the useful upstream note, if any, is that
the skip path's best occupancy depends on sparsity.
