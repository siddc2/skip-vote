#!/usr/bin/env bash
# Final job (written 2026-11-13; NOT submitted until Sidd approves). Why: docs/phase2/oracle-depth.md found that a fixed
# D=4 is never measurably slower than stock D=3 in job 3's grid and is 3-9% faster on Llama-shape BF16, but job 3 only
# had 16K, threshold 0, one process per point. This job tests whether that holds across lengths and with real skipping,
# with repeats, and records placement to explain it. All builds _nopdl, TRT-LLM split (XQA_NB_SUB_SEQ) everywhere.
# Sections run in priority order, so a timeout loses only the tail.
#  D) Main: llama BF16, D=3 vs D=4, bs 33/64/128 x 4K/16K/64K x threshold 0/1.0. Repeats: 3 at 4K/16K, 2 at 64K;
#     D order alternates between repeats so drift can't favor one D. Every run prints CS598_HASH: D=3 and D=4 must
#     be byte-identical at the same point (the correctness gate for D=4 at this shape).
#  C) Controls where D=4 should NOT help (same blocks/SM as D=3): paper BF16 (2/SM either way) and llama FP8
#     (3/SM either way), bs 64, 16K + 64K, threshold 0/1.0, D=3 vs D=4, 2 repeats. Checks D=4 doesn't cost anything there.
#  P) Placement (debug _smid builds, timings NOT used): llama BF16 bs 64/128 16K threshold 0, D=3 vs D=4, one CS598_CTA
#     line per CTA (SM, start ns). Shows how 1,024 CTAs land at 3/SM (D=3) vs 2/SM (D=4): waves and tail.
# Builds needed (login node, free): llama_bf16_skipD3_nopdl llama_bf16_skipD4_nopdl llama_fp8_skipD3_nopdl
#   llama_fp8_skipD4_nopdl paper_bf16_skipD3_nopdl paper_bf16_skipD4_nopdl llama_bf16_skipD3_nopdl_smid
#   llama_bf16_skipD4_nopdl_smid. Rebuild all of them at the submit commit so every run prints CS598_HASH.
# Runs: D 96 + C 32 + P 4 = 132. Estimate ~25-35 min (64K llama bs128 = 34 GB of KV cache to fill per run) ->
# ~1.3-1.8 allocation hours. Limit 50 min (2.5 h worst case).
#SBATCH --job-name=cs598-final
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96g
#SBATCH --time=00:50:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv
git rev-parse HEAD 2>/dev/null || cat .git/HEAD

# TRT-LLM runtime split (analysis/multiblock.py artifact()), keyed shape:bs. Same at 4K, 16K and 64K for these batches.
declare -A TRT=([llama:33]=4 [llama:64]=2 [llama:128]=1 [paper:64]=4 [paper:128]=2)

run() {  # run <variant> <bs> <seq> <thresh> <tag> [dump]
  local nb=${TRT[${1%%_*}:$2]} tmo=150; [[ $3 == 65536 ]] && tmo=400
  echo "--- variant=$1 tag=$5 nbsub=$nb"
  timeout $tmo env XQA_BS=$2 XQA_SEQ=$3 XQA_SKIP_THRESH=$4 XQA_NB_SUB_SEQ=$nb XQA_PLACEMENT_DUMP=${6:-0} \
    "$BUILD_ROOT/$1/unitTests" --gtest_filter=Perf.sweep 2>&1 \
    | grep -E "CS598_POINT|CS598_KERNEL|CS598_HASH|CS598_PLACEMENT|CS598_CTA|dramSol|OK \]|FAILED|rror"
  [[ ${PIPESTATUS[0]} == 124 ]] && echo "RUN_TIMEOUT variant=$1 bs=$2 seq=$3 thresh=$4"
  return 0
}
pair() {  # pair <shape_dtype> <bs> <seq> <thresh> <tag> <rep>: D=3 and D=4, order flipped on even repeats
  local order="3 4"; (( $6 % 2 == 0 )) && order="4 3"
  for D in $order; do run "$1_skipD${D}_nopdl" "$2" "$3" "$4" "$5-r$6"; done
}

echo "##### D: llama BF16, D=3 vs D=4 across length x batch x threshold"
for rep in 1 2 3; do
  for seq in 16384 4096 65536; do
    [[ $seq == 65536 && $rep == 3 ]] && continue
    for bs in 33 64 128; do for th in 0 1.0; do pair llama_bf16 $bs $seq $th D $rep; done; done
  done
done

echo "##### C: controls (D=4 should change nothing): paper BF16, llama FP8"
for rep in 1 2; do
  for sd in paper_bf16 llama_fp8; do for seq in 16384 65536; do for th in 0 1.0; do
    pair $sd 64 $seq $th C $rep
  done; done; done
done

echo "##### P: placement (debug builds; timings not used)"
for bs in 64 128; do for D in 3 4; do run llama_bf16_skipD${D}_nopdl_smid $bs 16384 0 P 1; done; done
echo "##### done"
