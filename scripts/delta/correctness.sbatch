#!/usr/bin/env bash
# Correctness job (written 2026-11-11 after the professor asked us to show our output matches the paper's).
# Plan, pass criteria and cost: docs/phase2/correctness-plan.md. Every point prints a CS598_HASH (FNV-1a over the
# output bytes of the last launch), so "same output" means identical bytes, not just "within tolerance".
#  H) Hash gate at the paper's shape (bs64, 16K, 4 KV heads), TRT-LLM's split (4 blocks/seq), BF16 + FP8, three
#     thresholds (0 / ~52% / high sparsity): ours stock D3 vs D2, D4, M1 (D2, D3), M2 (D2, D3), D3+stats, a repeat
#     of stock, and the ARTIFACT's own kernel (art_*). All must be byte-identical to stock at the same threshold.
#     Skip-off: ours vs artifact. Plus a spot check at our harness's split (1 block/seq) and at 64K.
#  R) Reference check (host attention, tolerance-based) at the full paper shape for stock D3, both dtypes.
#SBATCH --job-name=cs598-correct
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96g
#SBATCH --time=00:35:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv
git rev-parse HEAD 2>/dev/null || cat .git/HEAD
OUT="$SCRATCH_ROOT/correct-$SLURM_JOB_ID"; mkdir -p "$OUT"   # raw output dumps (1 MB each), for value diffs

run() {  # run <variant> <seq> <thresh> <nbsub> <tag> [refcheck]   (bs fixed at 64 = the paper's)
  local filt=Perf.sweep; [[ $1 == art_* ]] && filt=Perf.cs598_point
  echo "--- variant=$1 tag=$5 nbsub=$4"
  timeout ${TMO:-150} env XQA_BS=64 XQA_SEQ=$2 XQA_SKIP_THRESH=$3 XQA_NB_SUB_SEQ=$4 XQA_REFCHECK=${6:-0} \
    XQA_DUMP_OUT="$OUT/$1_s$2_t$3_n$4_$5.bin" "$BUILD_ROOT/$1/unitTests" --gtest_filter=$filt 2>&1 \
    | grep -E "CS598_POINT|CS598_KERNEL|CS598_HASH|CS598_M2|dramSol|skippedBlockCount|OK \]|FAILED|rror|Max|nbErrors"
  [[ ${PIPESTATUS[0]} == 124 ]] && echo "RUN_TIMEOUT variant=$1 seq=$2 thresh=$3"
  return 0
}

echo "##### H: hash gate (bs64, 16K, TRT split = 4 blocks/seq)"
for d in bf16 fp8; do
  if [[ $d == bf16 ]]; then TH="0 1.0 2.0"; else TH="0 1.0 5.0"; fi
  run paper_${d}_noskip_nopdl 16384 0 4 H
  run art_${d}_noskip         16384 0 4 H
  for th in $TH; do
    for v in skipD3_nopdl skipD2_nopdl skipD4_nopdl skipD3stats_nopdl skipD3_nopdl_m1 skipD2_nopdl_m1 \
             skipD3_nopdl_m2 skipD2_nopdl_m2; do
      run paper_${d}_$v 16384 $th 4 H
    done
    run art_${d}_skipD3      16384 $th 4 H
    run art_${d}_skipD3stats 16384 $th 4 H
  done
  run paper_${d}_skipD3_nopdl 16384 1.0 4 Hrep   # same build twice: is the output deterministic?
done

echo "##### H1: spot check at our harness split (1 block/seq) and at 64K"
for d in bf16 fp8; do
  for v in paper_${d}_skipD3_nopdl paper_${d}_skipD2_nopdl paper_${d}_skipD2_nopdl_m2 art_${d}_skipD3; do
    run $v 16384 1.0 1 H1
  done
  for v in paper_${d}_skipD3_nopdl art_${d}_skipD3; do run $v 65536 1.0 4 H64; done
done

echo "##### R: reference check at the full paper shape (slow host reference)"
for d in bf16 fp8; do
  TMO=600 run paper_${d}_skipD3_nopdl 16384 1.0 4 R 1
  TMO=600 run paper_${d}_skipD3_nopdl 16384 0 4 R 1
done
echo "##### done"
