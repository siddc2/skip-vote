#!/usr/bin/env bash
# Real-input job (written 2026-11-19; NOT submitted: review first, under 4 allocation hours left).
# Why: every earlier timing used random Q/K/V, where skipped tiles are spread evenly. Real models skip in long runs.
# This job reruns the M2-vs-stock comparison and the D=3-vs-D=4 sweep on attention inputs captured from a real model
# (analysis/capture_attention.py -> XQA_CAPTURE, loader in test/cs598Capture.h), with random-input controls at
# matched sparsity in the SAME job, so real vs random and all variants are comparable.
# Shape: the capture is Qwen3-4B (32 Q / 8 KV heads, head dim 128) = our `llama` build shape, 16K tokens, BF16.
# All builds _nopdl, TRT-LLM split (XQA_NB_SUB_SEQ) everywhere. Request b uses capture entry b % nbEntries.
# Sections, in priority order (a timeout loses only the tail):
#  G) Gate, on the captured inputs, bs 64: at every threshold used below, stock D=3, D=4, M2 (D=3), D=3+stats and the
#     ARTIFACT's kernel (artllama_*) must print the same CS598_HASH; threshold 0 must equal skip-off; M2 must report
#     mismatches=0. Plus the host reference check (XQA_REFCHECK) at bs 3 = one request per capture entry.
#     If any hash differs the job STOPS here (no timings from a failing gate).
#  T) Timing, captured inputs: D=3, D=4, M2(D=3) at bs 33/64/128 x REAL_TH, REPS repeats, variant order rotated
#     every repeat. M2 vs stock = m2 vs D3 rows; depth = D4 vs D3 rows.
#  C) Control, random inputs, same variants and batches at SYN_TH (thresholds that give random inputs about the same
#     skipped fraction as REAL_TH gives the capture; see analysis/capture_skips.py), CREPS repeats.
#     Predicted on the laptop (analysis/capture_skips.py), skipped tiles at bs 33 / 64 / 128 (4 / 2 / 1 blocks per seq):
#       captured thr 0.001: 28% / 38% / 55%   random thr 0.45: ~26% / 39% / 55%
#       captured thr 0.01:  58% / 67% / 82%   random thr 0.68: ~57% / 70% / 81%
#     Thresholds are far lower on real inputs: real attention is peaked, so even 0.001 skips a third to half of the
#     tiles (and already changes the attention output by ~1% median). The 0.5-5 range used on random inputs would
#     skip 90%+ of a real sequence.
#  S) Achieved sparsity: D=3+stats on captured and random inputs at every (bs, threshold) above (timings not used).
# Builds needed (login node, free; rebuild ALL at the submit commit, the harness changed):
#   scripts/delta/build.sh llama_bf16_noskip_nopdl llama_bf16_skipD3_nopdl llama_bf16_skipD4_nopdl \
#     llama_bf16_skipD3_nopdl_m2 llama_bf16_skipD3stats_nopdl artllama_bf16_noskip artllama_bf16_skipD3
# Capture file: copy captures/*.cap to Delta (scripts/sync_to_delta.sh carries it; it is gitignored).
# Runs: G 17 + refcheck 3 + T 9x3xREPS(3)=81 + C 6x3xCREPS(2)=36 + S 12 = 149, ~10 s each at 16K -> estimate 25-30 min
# (~1.3-1.5 allocation hours). Limit 40 min (2.0 h worst case). To cut cost: REPS=2 CREPS=1 (-> ~100 runs).
#SBATCH --job-name=cs598-real
#SBATCH --account=<account>
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96g
#SBATCH --time=00:40:00
#SBATCH --output=%x-%j.out
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
source scripts/delta/env.sh
nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem --format=csv
git rev-parse HEAD 2>/dev/null || cat .git/HEAD

CAPTURE="${CAPTURE:-$SLURM_SUBMIT_DIR/captures/qwen3-4b-narrativeqa-16k.cap}"
REAL_TH="${REAL_TH:-0.001 0.01}"   # thresholds (paper units) on the captured inputs
SYN_TH="${SYN_TH:-0.45 0.68}"      # random-input thresholds with about the same skipped fraction
REPS="${REPS:-3}"; CREPS="${CREPS:-2}"
V="noskip_nopdl skipD3_nopdl skipD4_nopdl skipD3_nopdl_m2 skipD3stats_nopdl"

# Preflight (seconds, before any GPU work): capture readable, every build present and built with the loader.
[[ -r $CAPTURE ]] || { echo "PREFLIGHT_FAIL capture not found: $CAPTURE"; exit 1; }
for b in $(printf "llama_bf16_%s " $V) artllama_bf16_noskip artllama_bf16_skipD3; do
  [[ -x $BUILD_ROOT/$b/unitTests ]] || { echo "PREFLIGHT_FAIL missing build $b"; exit 1; }
  grep -q CS598_CAPTURE "$BUILD_ROOT/$b/unitTests" || { echo "PREFLIGHT_FAIL $b was built before the capture loader"; exit 1; }
done
CAP="${TMPDIR:-/tmp}/cs598-$SLURM_JOB_ID.cap"; cp "$CAPTURE" "$CAP" || exit 1   # node-local copy: read ~150 times
trap 'rm -f "$CAP"' EXIT
sha256sum "$CAPTURE"; cat "$CAPTURE.json" 2>/dev/null | tr -d '\n'; echo

# TRT-LLM runtime split for the llama shape at 16K (analysis/multiblock.py artifact()); bs 3 is only the refcheck.
nb() { case $1 in 3|33) echo 4 ;; 64) echo 2 ;; 128) echo 1 ;; *) echo "no split for bs $1" >&2; exit 1 ;; esac; }
HASHES="${TMPDIR:-/tmp}/cs598-$SLURM_JOB_ID.hashes"; : > "$HASHES"

run() {  # run <variant> <bs> <thresh> <real|syn> <tag> [refcheck]
  local filt=Perf.sweep cap=XQA_CS598_UNUSED=1 out rc nbsub; nbsub=$(nb "$2")
  [[ $1 == art* ]] && filt=Perf.cs598_point
  [[ $4 == real ]] && cap="XQA_CAPTURE=$CAP"
  echo "--- variant=$1 tag=$5 nbsub=$nbsub input=$4"
  out=$(timeout 200 env XQA_BS=$2 XQA_SEQ=16384 XQA_SKIP_THRESH=$3 XQA_NB_SUB_SEQ=$nbsub XQA_REFCHECK=${6:-0} "$cap" \
    "$BUILD_ROOT/$1/unitTests" --gtest_filter=$filt 2>&1); rc=$?
  grep -E "CS598_POINT|CS598_KERNEL|CS598_HASH|CS598_CAPTURE|CS598_M2|CS598_REFSUM|dramSol|skippedBlockCount|OK \]|FAILED|rror|XQA_CAPTURE" <<< "$out"
  [[ $rc == 124 ]] && echo "RUN_TIMEOUT variant=$1 bs=$2 thresh=$3 input=$4"
  if [[ $5 == G ]]; then
    echo "$3 $1 $(grep -o 'fnv1a64=[0-9a-f]*' <<< "$out" | tail -1) $(grep -o 'CS598_M2 mismatches=[0-9]*' <<< "$out")" >> "$HASHES"
  fi
  return 0
}

echo "##### G: gate on captured inputs (bs 64)"
run llama_bf16_noskip_nopdl 64 0 real G
run artllama_bf16_noskip    64 0 real G
for th in 0 $REAL_TH; do
  for v in skipD3_nopdl skipD4_nopdl skipD3_nopdl_m2 skipD3stats_nopdl; do run llama_bf16_$v 64 $th real G; done
  run artllama_bf16_skipD3 64 $th real G
done
gate=PASS
for th in 0 $REAL_TH; do
  n=$(awk -v t="$th" '$1 == t {print $3}' "$HASHES" | sort -u | wc -l)
  rows=$(awk -v t="$th" '$1 == t' "$HASHES" | wc -l)
  empty=$(awk -v t="$th" '$1 == t && $3 !~ /^fnv1a64=/' "$HASHES" | wc -l)
  if (( n == 1 && empty == 0 && rows >= 5 )); then echo "GATE thresh=$th PASS ($((rows)) runs, one hash)"
  else echo "GATE thresh=$th FAIL ($((n)) distinct hashes, $((empty)) of $((rows)) runs without a hash)"; gate=FAIL; fi
done
if grep -q "mismatches=[1-9]" "$HASHES"; then echo "GATE M2 FAIL (replayed votes differ from live votes)"; gate=FAIL; fi
cat "$HASHES"
echo "GATE_RESULT $gate"
[[ $gate == PASS ]] || { echo "stopping: gate failed, no timings taken"; exit 1; }
echo "##### G: host reference check, one request per capture entry"
for th in 0 $REAL_TH; do run llama_bf16_skipD3_nopdl 3 $th real R 1; done

trio() {  # trio <bs> <thresh> <real|syn> <tag> <rep>: D3, D4, M2 with the order rotated by repeat
  local order=(skipD3_nopdl skipD4_nopdl skipD3_nopdl_m2) i
  for i in 0 1 2; do run "llama_bf16_${order[$(( (i + $5) % 3 ))]}" "$1" "$2" "$3" "$4-r$5"; done
}

echo "##### T: captured inputs, D=3 vs D=4 vs M2(D=3)"
for rep in $(seq 1 "$REPS"); do
  for bs in 64 33 128; do for th in 0 $REAL_TH; do trio $bs $th real T $rep; done; done
done

echo "##### C: random-input control at matched sparsity"
for rep in $(seq 1 "$CREPS"); do
  for bs in 64 33 128; do for th in $SYN_TH; do trio $bs $th syn C $rep; done; done
done

echo "##### S: achieved sparsity (stats builds; timings not used)"
for bs in 64 33 128; do
  for th in $REAL_TH; do run llama_bf16_skipD3stats_nopdl $bs $th real S; done
  for th in $SYN_TH; do run llama_bf16_skipD3stats_nopdl $bs $th syn S; done
done
echo "##### done"
