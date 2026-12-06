#!/usr/bin/env bash
# Follow-up to occupancy.sbatch (2026-10-14): rule out launch overlap and look at CTA placement directly.
#  A) PDL off (_nopdl builds): does the occupancy effect survive when back-to-back launches can't overlap?
#     Same batch sizes as occupancy.sbatch part B, plus bs 64 forced to 2 CTA/SM.
#  B) Placement (_smid builds, PDL as stock): which SM each CTA of the last timed launch ran on, and when it started.
#     Raw per-CTA dumps for bs 64 and 99. Timings from _smid builds are NOT used for claims.
# Build first on the login node, then: sbatch scripts/delta/placement.sbatch
#SBATCH --job-name=cs598-place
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

run() {  # run <variant> <bs> <smemBytes or 0> <tag> [dump]
  echo "--- variant=$1 tag=$4 smemReq=$3"
  local extra=(); [[ "$3" != 0 ]] && extra+=(XQA_SMEM_BYTES=$3); [[ "${5:-}" == dump ]] && extra+=(XQA_PLACEMENT_DUMP=1)
  env "${extra[@]}" XQA_BS=$2 XQA_SEQ=16384 XQA_SKIP_THRESH=0 "$BUILD_ROOT/$1/unitTests" --gtest_filter=Perf.sweep 2>&1 \
    | grep -E "CS598_POINT|CS598_KERNEL|CS598_PLACEMENT|CS598_CTA|dramSol|FAILED|rror"
}

V4=(paper_bf16_noskip paper_bf16_skipD3 paper_fp8_noskip paper_fp8_skipD3)
echo "===== A: PDL off"
for r in 1 2; do
  for bs in 33 64 66 99 128; do
    for v in "${V4[@]}"; do run "${v}_nopdl" "$bs" 0 A-nopdl; done
  done
  for v in "${V4[@]}"; do run "${v}_nopdl" 64 77184 A-nopdl-force2; done
done
echo "===== B: placement (PDL on, debug builds)"
for bs in 32 33 64 66 99; do
  for v in "${V4[@]}"; do
    if [[ $bs == 64 || $bs == 99 ]]; then run "${v}_smid" "$bs" 0 B-place dump; else run "${v}_smid" "$bs" 0 B-place; fi
  done
done
for v in paper_bf16_noskip paper_fp8_noskip; do run "${v}_smid" 64 77184 B-place-force2 dump; done
