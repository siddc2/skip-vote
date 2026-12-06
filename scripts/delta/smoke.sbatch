#!/usr/bin/env bash
# First GPU job: correctness check + the BLASST artifact's zero-sparsity points, and how long each takes
# (to size later jobs). Build first on the login node:   scripts/delta/build.sh paper
# Then:                                                   sbatch scripts/delta/smoke.sbatch
# (no arguments = the six paper variants; or name variants explicitly)
# Cost: at most 20 min x 3 = 1 allocation hour (charged on actual elapsed time, usually less).
#SBATCH --job-name=cs598-smoke
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv
git rev-parse HEAD
variants=("$@")
(( ${#variants[@]} )) || variants=(paper_bf16_noskip paper_bf16_skipD3 paper_bf16_skipD3stats
                                    paper_fp8_noskip paper_fp8_skipD3 paper_fp8_skipD3stats)

run() {  # run <bin> <bs> <seq> <thresh> <refcheck>
  SECONDS=0
  XQA_BS=$2 XQA_SEQ=$3 XQA_SKIP_THRESH=$4 XQA_REFCHECK=$5 "$1" --gtest_filter=Perf.sweep 2>&1 \
    | grep -E "CS598_POINT|CS598_KERNEL|dramSol|skippedBlockCount|OK \]|FAILED|rror"
  echo "  (took ${SECONDS}s)"
}

echo "===== correctness (reference check, small shapes)"
for v in "${variants[@]}"; do
  bin="$BUILD_ROOT/$v/unitTests"
  [[ -x "$bin" ]] || { echo "missing $bin -- run scripts/delta/build.sh $v on the login node"; continue; }
  run "$bin" 4 1024 0 1
  [[ "$v" == *noskip ]] || run "$bin" 4 4096 0.5 1
done

echo "===== timing: artifact's zero-sparsity point (bs 64, 16K, threshold 0), 3 repeats"
for r in 1 2 3; do
  for v in "${variants[@]}"; do
    bin="$BUILD_ROOT/$v/unitTests"; [[ -x "$bin" ]] && run "$bin" 64 16384 0 0
  done
done
