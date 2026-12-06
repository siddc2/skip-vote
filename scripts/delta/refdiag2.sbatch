#!/usr/bin/env bash
# Reference-check diagnosis, part 2 (2026-11-12): M2 builds dump the kernel's live votes (XQA_DUMP_VOTES) and the
# reference dumps its own per-tile decisions (XQA_DUMP_REF_SKIPS) -> analysis/vote_compare.py. Also rechecks
# threshold > 1 after porting the artifact's reference rule (refAttention.cpp). Part 1 notes follow.
# The full-shape host reference check fails for FP8 at threshold 1.0, for our
# kernel AND the artifact's (same output bytes). Hypothesis: the host reference and the FP8 kernel disagree on a few
# borderline skip decisions. This job runs the check unfiltered with a per-(request, KV head) error summary and
# counts of near-threshold decisions (CS598_REFHEAD / CS598_REFSUM), and dumps kernel + reference outputs.
# Results: docs/phase2/correctness-results.md. Harness-only changes; the kernel is untouched (hash must stay
# 81b5969aef356d70 for FP8 thr 1.0, split 4).
#SBATCH --job-name=cs598-refdiag2
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96g
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
git rev-parse HEAD 2>/dev/null || cat .git/HEAD
OUT="$SCRATCH_ROOT/refdiag2-$SLURM_JOB_ID"; mkdir -p "$OUT"

run() {  # run <variant> <thresh> <nbsub>
  local tag="$1_t$2_n$3"
  echo "--- variant=$1 thresh=$2 nbsub=$3"
  timeout 600 env XQA_BS=64 XQA_SEQ=16384 XQA_SKIP_THRESH=$2 XQA_NB_SUB_SEQ=$3 XQA_REFCHECK=1 \
    XQA_DUMP_OUT="$OUT/$tag.out.bin" XQA_DUMP_REF="$OUT/$tag.ref.bin" \
    XQA_DUMP_VOTES="$OUT/$tag.votes.bin" XQA_DUMP_REF_SKIPS="$OUT/$tag.refskips.bin" \
    "$BUILD_ROOT/$1/unitTests" --gtest_filter=Perf.sweep 2>&1 | grep -v ": Failure$\|^Value of:\|^  Actual:\|^Expected:\|^ok$\|^std::isfinite"
  return 0
}
run paper_fp8_skipD3_nopdl_m2  1.0 4
run paper_fp8_skipD3_nopdl_m2  0.5 4
run paper_fp8_skipD3_nopdl_m2  1.0 1
run paper_bf16_skipD3_nopdl_m2 1.0 4
run paper_fp8_skipD3_nopdl     5.0 4   # threshold > 1 after the reference fix
run paper_bf16_skipD3_nopdl    2.0 4
run paper_bf16_skipD3_nopdl    5.0 4
echo "##### done"
