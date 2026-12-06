#!/usr/bin/env bash
# Midterm sweep, job 1 (2026-10-14). All builds launch-overlap off (_nopdl). Plan + cost: CLAUDE.md.
#  A) Sparsity curve, artifact config (paper shape, bs 64, 16K), artifact's thresholds, BF16 + FP8:
#     skipD3 for time, skipD3stats for % skipped, noskip baseline (2 reps).
#  B) Batch sweep at 16K, threshold 0: paper + llama shapes x BF16/FP8 x noskip/skipD3 x 10 batch sizes x 2 reps.
# Each run is capped at 120 s (prints RUN_TIMEOUT) so a hang can't burn the allocation.
# Build first on the login node (see CLAUDE.md), then: sbatch scripts/delta/sweep1.sbatch
#SBATCH --job-name=cs598-sweep1
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv
git rev-parse HEAD

run() {  # run <variant> <bs> <seq> <thresh> <tag>
  echo "--- variant=$1 tag=$5"
  timeout 120 env XQA_BS=$2 XQA_SEQ=$3 XQA_SKIP_THRESH=$4 "$BUILD_ROOT/$1/unitTests" --gtest_filter=Perf.sweep 2>&1 \
    | grep -E "CS598_POINT|CS598_KERNEL|dramSol|kernel skippedBlockCount|FAILED|rror"
  [[ ${PIPESTATUS[0]} == 124 ]] && echo "RUN_TIMEOUT variant=$1 bs=$2 seq=$3 thresh=$4"
  return 0  # a false [[ ]] above must not become the job's exit status (job 22905805 showed FAILED with all runs done)
}

echo "===== A: sparsity curve (paper shape, bs 64, 16K)"
THRESHS=(0 0.001 0.01 0.05 0.1 0.2 0.3 0.5 0.7 1.0 1.5 2.0 5.0)
for d in bf16 fp8; do
  for r in 1 2; do run paper_${d}_noskip_nopdl 64 16384 0 A-noskip; done
  for th in "${THRESHS[@]}"; do
    run paper_${d}_skipD3_nopdl 64 16384 "$th" A-skip
    run paper_${d}_skipD3stats_nopdl 64 16384 "$th" A-stats
  done
done

echo "===== B: batch sweep at 16K, threshold 0"
for r in 1 2; do
  for shape in paper llama; do for d in bf16 fp8; do
    for bs in 1 4 8 16 32 33 64 66 99 128; do
      for m in noskip skipD3; do run ${shape}_${d}_${m}_nopdl "$bs" 16384 0 B; done
    done
  done; done
done
