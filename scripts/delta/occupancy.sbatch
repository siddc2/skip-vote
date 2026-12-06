#!/usr/bin/env bash
# Occupancy experiment (2026-10-14): is the 3-CTA/SM slowdown seen in the smoke job a placement/wave effect?
#  A) bs 64, 16K: force 2 CTA/SM (XQA_SMEM_BYTES=77184, = skip-BF16's smem) or 1 CTA/SM (120000) on builds that
#     default to 3. If the hypothesis holds, forcing 2/SM makes noskip as fast as skip.
#  B) default smem, batch sizes whose CTA count (4 KV heads x bs) is below/at/above full waves on 132 SMs:
#     bs 32,33 (128,132 CTAs), 64,66 (256,264), 99 (396 = 3 x 132), 128 (512).
# Smem thresholds (228 KB/SM, 1 KB reserved per CTA): >76,800 B -> at most 2 CTA/SM; >115,712 B -> 1 CTA/SM.
# Build first on the login node: scripts/delta/build.sh paper     Then: sbatch scripts/delta/occupancy.sbatch
#SBATCH --job-name=cs598-occ
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv
git rev-parse HEAD

run() {  # run <variant> <bs> <smemBytes or 0> <tag>
  echo "--- variant=$1 tag=$4 smemReq=$3"
  local extra=(); [[ "$3" != 0 ]] && extra=(XQA_SMEM_BYTES=$3)
  env "${extra[@]}" XQA_BS=$2 XQA_SEQ=16384 XQA_SKIP_THRESH=0 "$BUILD_ROOT/$1/unitTests" --gtest_filter=Perf.sweep 2>&1 \
    | grep -E "CS598_POINT|CS598_KERNEL|dramSol|FAILED|rror"
}

V4=(paper_bf16_noskip paper_bf16_skipD3 paper_fp8_noskip paper_fp8_skipD3)
echo "===== A: forced occupancy at bs 64"
for r in 1 2 3; do
  for v in "${V4[@]}"; do
    [[ "$v" == paper_bf16_skipD3 ]] || run "$v" 64 0 A-default
    run "$v" 64 77184 A-force2
  done
  if (( r <= 2 )); then run paper_bf16_noskip 64 120000 A-force1; run paper_fp8_noskip 64 120000 A-force1; fi
done
echo "===== B: batch size vs waves (default smem)"
for r in 1 2; do
  for bs in 32 33 64 66 99 128; do
    for v in "${V4[@]}"; do run "$v" "$bs" 0 B; done
  done
done
