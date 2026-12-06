#!/usr/bin/env bash
# Phase II job 3 (written 2026-11-10; NOT submitted until Sidd approves). Plan + cost: docs/phase2/job3-plan.md.
# Every build is launch-overlap off (_nopdl). Sections run in priority order, so a timeout loses only the tail.
#  C) Correctness: M1 and M2 builds vs the reference (bs4/4K and bs2/16K, thresh 0 and 0.5); CUDA 12.9 noskip at thresh 0.
#  S) Split check: paper bs64/16K with XQA_NB_SUB_SEQ=4 (TRT-LLM's rule) -> should reproduce the artifact's
#     sparsity column and test whether the FP8 speedup gap closes. Thresholds = the artifact's.
#  P) Nsight Compute: FP8 + BF16, skip-off vs skip-on (D=3, D=2), bs33 harness split (17% FP8 cost) and bs64 TRT split.
#  Z) Zero-sparsity cost + depth D=2/3/4 at TRT-LLM's split, both shapes x dtypes, bs 33/64/99/128 (+ paper bs4/16).
#     Tests the depth model's prediction (BF16 within ~1% for every D).
#  M) M1/M2 timing: stock vs m1 vs m2 (recorded-vote prefetch = upper bound) at D=2 and D=3, paper BF16/FP8, bs 4/33/64/128, thresh 0 and 1.0, TRT-LLM split.
#  L) Length sweep: 4K/64K/128K at bs 8 and 32, noskip vs skipD3 at thresh 0 (zero-filled inputs: timing only).
#SBATCH --job-name=cs598-job3
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96g
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv
git rev-parse HEAD
OUT="$SCRATCH_ROOT/job3-$SLURM_JOB_ID"; mkdir -p "$OUT"   # ncu reports land here (never committed)

# TRT-LLM runtime split (analysis/multiblock.py artifact()), keyed shape:seq:bs
declare -A TRT=(
  [paper:4096:8]=16 [paper:4096:32]=8 [paper:65536:8]=33 [paper:65536:32]=8 [paper:131072:8]=33 [paper:131072:32]=8
  [paper:16384:2]=32 [paper:16384:4]=32 [paper:16384:16]=16 [paper:16384:33]=8 [paper:16384:64]=4
  [paper:16384:99]=2 [paper:16384:128]=2
  [llama:16384:33]=4 [llama:16384:64]=2 [llama:16384:99]=1 [llama:16384:128]=1
)

run() {  # run <variant> <bs> <seq> <thresh> <tag> [refcheck]; env NB = XQA_NB_SUB_SEQ (0 = harness default)
  echo "--- variant=$1 tag=$5 nbsub=${NB:-0}"
  timeout 150 env XQA_BS=$2 XQA_SEQ=$3 XQA_SKIP_THRESH=$4 XQA_REFCHECK=${6:-0} XQA_NB_SUB_SEQ=${NB:-0} \
    XQA_ZERO_FILL=${ZF:-0} "$BUILD_ROOT/$1/unitTests" --gtest_filter=Perf.sweep 2>&1 \
    | grep -E "CS598_POINT|CS598_KERNEL|CS598_M2|dramSol|kernel skippedBlockCount|OK \]|FAILED|rror"
  [[ ${PIPESTATUS[0]} == 124 ]] && echo "RUN_TIMEOUT variant=$1 bs=$2 seq=$3 thresh=$4"
  return 0
}
trt() { echo "${TRT[$1:$2:$3]}"; }

echo "##### C: correctness"
for d in bf16 fp8; do for D in 2 3; do
  for m in m1 m2; do v=paper_${d}_skipD${D}_nopdl_$m
    for th in 0 0.5; do run $v 4 4096 $th C 1; run $v 2 16384 $th C 1; done
  done
done; done
for d in bf16 fp8; do run paper_${d}_noskip_nopdl_cu129 4 4096 0 C 1; done

echo "##### S: split check (paper bs64 16K, XQA_NB_SUB_SEQ=4)"
for d in bf16 fp8; do
  if [[ $d == bf16 ]]; then TH="0 0.5 0.7 1.0 1.5 2.0 5.0"; else TH="0 0.05 0.1 0.2 0.5 1.0 5.0"; fi
  NB=4 run paper_${d}_noskip_nopdl 64 16384 0 S
  for th in $TH; do NB=4 run paper_${d}_skipD3stats_nopdl 64 16384 $th S; NB=4 run paper_${d}_skipD3_nopdl 64 16384 $th S; done
  NB=4 run paper_${d}_noskip_nopdl 64 16384 0 S   # second baseline rep, bracketing the skip runs
done

echo "##### P: Nsight Compute"
NCU=$(command -v ncu || echo /usr/local/cuda-13.2/bin/ncu)   # not on PATH on Delta (checked 2026-11-10)
if [[ -x $NCU ]] && "$NCU" --version; then
  prof() {  # prof <variant> <bs> <nbsub> <name>
    echo "--- ncu variant=$1 bs=$2 nbsub=$3"
    timeout 300 env XQA_BS=$2 XQA_SEQ=16384 XQA_SKIP_THRESH=0 XQA_NB_SUB_SEQ=$3 XQA_IS_TRACING=1 \
      "$NCU" --set full -k regex:kernel_mha --launch-count 1 -f -o "$OUT/$4" \
      "$BUILD_ROOT/$1/unitTests" --gtest_filter=Perf.sweep 2>&1 | grep -E "==PROF==|==ERROR==|==WARNING==|CS598_KERNEL" | head -20
    "$NCU" --import "$OUT/$4.ncu-rep" --page details --csv > "results/raw/job3-ncu/$4.details.csv" 2>&1 || true
  }
  mkdir -p results/raw/job3-ncu
  for d in fp8 bf16; do
    for v in noskip skipD3 skipD2; do
      prof paper_${d}_${v}_nopdl 33 1 ${d}_${v}_bs33_harness
      prof paper_${d}_${v}_nopdl 64 4 ${d}_${v}_bs64_trt
    done
  done
else
  echo "NCU_UNAVAILABLE"
fi

echo "##### Z: zero-sparsity cost + depth at TRT-LLM split"
for shape in paper llama; do for d in bf16 fp8; do for bs in 33 64 99 128; do
  NB=$(trt $shape 16384 $bs)
  for v in noskip skipD3 skipD2 skipD4; do NB=$NB run ${shape}_${d}_${v}_nopdl $bs 16384 0 Z; done
done; done; done
for d in bf16 fp8; do for bs in 4 16; do NB=$(trt paper 16384 $bs)
  for v in noskip skipD3; do NB=$NB run paper_${d}_${v}_nopdl $bs 16384 0 Z; done
done; done

echo "##### M: M1 hoist + M2 recorded-vote timing (TRT-LLM split)"
for d in bf16 fp8; do for bs in 4 33 64 128; do NB=$(trt paper 16384 $bs)
  for th in 0 1.0; do for D in 2 3; do
    NB=$NB run paper_${d}_skipD${D}_nopdl $bs 16384 $th M
    NB=$NB run paper_${d}_skipD${D}_nopdl_m1 $bs 16384 $th M
    NB=$NB run paper_${d}_skipD${D}_nopdl_m2 $bs 16384 $th M
  done; done
done; done

echo "##### L: length sweep (zero-filled, thresh 0, TRT-LLM split)"
for d in bf16 fp8; do for bs in 8 32; do for seq in 4096 65536 131072; do NB=$(trt paper $seq $bs)
  for v in noskip skipD3; do ZF=1 NB=$NB run paper_${d}_${v}_nopdl $bs $seq 0 L; done
done; done; done

echo "##### done"
