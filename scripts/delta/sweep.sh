#!/usr/bin/env bash
# Run Perf.sweep over a (batch, seqlen, skip-scale) grid for the given built variants.
# Usage (inside a GPU job): scripts/delta/sweep.sh paper_fp8_noskip paper_fp8_skipD3 ...
# Grid / repeats overridable: BS="1 8 32" SEQ="4096 32768" THRESHS="0 0.5" REPS=5
set -euo pipefail
source "$(dirname "$0")/env.sh"
BS="${BS:-1 8 32 128}"
SEQ="${SEQ:-4096 16384 65536}"
MAX_TOKENS="${MAX_TOKENS:-4194304}"   # skip points with bs*seq above this (8 GB FP8 KV; host-side fill is slow)
THRESHS="${THRESHS:-0}"   # paper-style threshold; 0 = machinery on, nothing skipped. Ignored for noskip
REPS="${REPS:-5}"
OUT="${OUT:-$REPO/results/raw/$(date +%Y%m%d-%H%M)-$(hostname -s)}"
mkdir -p "$OUT"
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv > "$OUT/gpu.csv"
git -C "$REPO" rev-parse HEAD > "$OUT/commit"
for v in "$@"; do
  bin="$BUILD_ROOT/$v/unitTests"
  [[ -x "$bin" ]] || { echo "missing $bin (run build.sh $v)"; exit 1; }
  threshs="$THRESHS"; [[ "$v" == *noskip ]] && threshs=0
  for r in $(seq 1 "$REPS"); do for bs in $BS; do for seq in $SEQ; do for th in $threshs; do
    (( bs * seq > MAX_TOKENS )) && continue
    echo "--- variant=$v rep=$r"
    XQA_BS=$bs XQA_SEQ=$seq XQA_SKIP_THRESH=$th XQA_ZERO_FILL=${XQA_ZERO_FILL:-0} \
      "$bin" --gtest_filter=Perf.sweep 2>&1 | grep -E "CS598_POINT|CS598_KERNEL|dramSol|skippedBlockCount|FAILED|error" \
      || echo "RUN_FAILED bs=$bs seq=$seq thresh=$th"
  done; done; done; done 2>&1 | tee "$OUT/$v.log"
done
echo "logs in $OUT  ->  python3 analysis/parse_sweep.py $OUT"
