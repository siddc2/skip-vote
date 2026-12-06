#!/usr/bin/env bash
# Midterm sweep, job 2 (2026-10-14). All builds launch-overlap off (_nopdl). Plan + cost: CLAUDE.md.
#  C) Correctness first: every D=2 / D=4 / CUDA-12.9 build checked against the reference (bs 4, 4K, thresh 0 and 0.5).
#  D) Depth sweep at 16K, threshold 0: D=2, D=3, D=4 and noskip, both shapes x BF16/FP8, bs 33, 64, 99, 128.
#     1 rep each (job 1 rep spread: median 0.06%); D=3/noskip are paired baselines in the same job.
#  K) Compiler check (paper shape, bs 64, 16K): CUDA 12.9 vs 13.2 builds, noskip x2 + skipD3 at thresh 0/0.5/1.0/5.0.
# Each run is capped at 120 s (prints RUN_TIMEOUT): D=2 may deadlock (upstream comment on the extra V buffer).
#SBATCH --job-name=cs598-sweep2
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=00:35:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv
git rev-parse HEAD

run() {  # run <variant> <bs> <seq> <thresh> <tag> [refcheck]
  echo "--- variant=$1 tag=$5"
  timeout 120 env XQA_BS=$2 XQA_SEQ=$3 XQA_SKIP_THRESH=$4 XQA_REFCHECK=${6:-0} "$BUILD_ROOT/$1/unitTests" \
    --gtest_filter=Perf.sweep 2>&1 | grep -E "CS598_POINT|CS598_KERNEL|dramSol|kernel skippedBlockCount|OK \]|FAILED|rror"
  [[ ${PIPESTATUS[0]} == 124 ]] && echo "RUN_TIMEOUT variant=$1 bs=$2 seq=$3 thresh=$4"
  return 0
}

echo "===== C: correctness of new builds"
for shape in paper llama; do for d in bf16 fp8; do for D in 2 4; do
  for th in 0 0.5; do run ${shape}_${d}_skipD${D}_nopdl 4 4096 $th C 1; done
done; done; done
# NB (job 22907255): this line used to pass thresh 0.5 to the noskip builds too, which test.cpp rejects.
for d in bf16 fp8; do run paper_${d}_noskip_nopdl_cu129 4 4096 0 C 1; run paper_${d}_skipD3_nopdl_cu129 4 4096 0.5 C 1; done

echo "===== D: depth sweep at 16K, threshold 0"
for shape in paper llama; do for d in bf16 fp8; do for bs in 33 64 99 128; do
  run ${shape}_${d}_noskip_nopdl $bs 16384 0 D
  run ${shape}_${d}_skipD3_nopdl $bs 16384 0 D
  for D in 2 4; do run ${shape}_${d}_skipD${D}_nopdl $bs 16384 0 D; done
done; done; done

echo "===== K: compiler check, paper shape, bs 64, 16K"
for d in bf16 fp8; do for cu in "" _cu129; do
  for r in 1 2; do run paper_${d}_noskip_nopdl${cu} 64 16384 0 K; done
  for th in 0 0.5 1.0 5.0; do run paper_${d}_skipD3_nopdl${cu} 64 16384 $th K; done
done; done
