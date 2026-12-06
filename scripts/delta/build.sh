#!/usr/bin/env bash
# Build XQA unitTests variants on the LOGIN node (free; no GPU needed).
# Usage: scripts/delta/build.sh <variant> [more variants...]
#
# Variant = <shape>_<dtype>_<mode>, e.g. paper_fp8_skipD3
#   shape: paper  64 Q / 4 KV heads (HEAD_GRP_SIZE=16), head dim 128 -- the BLASST artifact's config
#          llama  32 Q / 8 KV heads (HEAD_GRP_SIZE=4),  head dim 128 -- Llama-3.1-8B / Qwen3-8B
#          art    paper shape, but built from artifact-kernel/ = the BLASST artifact's own XQA tree (fork ae01297)
#                 with only a harness patch (output hash + Perf.cs598_point). Run with --gtest_filter=Perf.cs598_point.
#                 Its skip depth is fixed at 3, so use mode skipD3 / skipD3stats / noskip.
#          artllama  the artifact's tree at the llama shape (32 Q / 8 KV), for the hash gate on captured
#                 real-model inputs (scripts/delta/real.sbatch). Same rules as art.
#   dtype: bf16   BF16 inputs + BF16 KV cache (INPUT_FP16=0 CACHE_ELEM_ENUM=0)
#          fp8    BF16 inputs + FP8 KV cache  (INPUT_FP16=0 CACHE_ELEM_ENUM=2)
#   mode:  noskip        skip-softmax compiled out (the paper's "0(NoSkip)" baseline)
#          skipD<N>      skip-softmax on, N X/V pipeline slots (D3 = stock)
#          skipD<N>stats same + per-block skip counters (atomics). The artifact's skip numbers are from this
#                        mode; use it for sparsity %, and compare against skipD<N> to price the counters.
#   flags (optional, appended with _): nopdl  ENABLE_PDL=0 (no programmatic dependent launch: launches don't overlap)
#                                       smid   CS598_RECORD_SMID=1 (debug: per-CTA SM placement; NOT for timing claims)
#                                       cu129  compile with CUDA 12.9 instead of Delta's default 13.2 (compiler check)
#                                       m1     CS598_M1_HOIST=1 (V page lookup before the skip vote; Phase II M1)
#                                       m2     CS598_M2=1 (recorded-vote prefetch upper bound; Phase II M2; needs nopdl)
#   e.g. paper_bf16_noskip_nopdl, paper_fp8_skipD3_smid
# Shorthand: "paper" expands to all six paper variants (bf16/fp8 x noskip/skipD3/skipD3stats).
set -euo pipefail
source "$(dirname "$0")/env.sh"

variants=()
for v in "$@"; do
  if [[ "$v" == paper ]]; then
    for d in bf16 fp8; do for m in noskip skipD3 skipD3stats; do variants+=("paper_${d}_${m}"); done; done
  else
    variants+=("$v")
  fi
done

# googletest/eigen: fetched once into $SCRATCH_ROOT/deps and shared by all variants. Fetching + configuring
# Eigen's test suite per build dir costs ~9 min on /work; with this, configure is seconds.
DEPS="$SCRATCH_ROOT/deps"
DEPS_ARGS=(-DBUILD_TESTING=OFF -DEIGEN_BUILD_TESTING=OFF -DEIGEN_BUILD_DOC=OFF
  # Keep the NVRTC test off everywhere: it needs TensorRT-LLM headers we don't vendor. CUDA 13.2 builds never found
  # NVRTC anyway; CUDA 12.9 does, and then fails on tensorrt_llm/common/config.h.
  -DNVRTC_LIB=NVRTC_LIB-NOTFOUND)
if [[ -d "$DEPS/googletest-src" && -d "$DEPS/eigen-src" ]]; then
  DEPS_ARGS+=(-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$DEPS/googletest-src" -DFETCHCONTENT_SOURCE_DIR_EIGEN="$DEPS/eigen-src")
fi

for v in "${variants[@]}"; do
  IFS=_ read -r shape dtype mode flags <<< "$v"
  case "$shape" in
    paper) SHAPE="-DHEAD_GRP_SIZE=16 -DCS598_NB_K_HEADS=4 -DHEAD_ELEMS=128" ;;
    art)   SHAPE="-DHEAD_GRP_SIZE=16 -DHEAD_ELEMS=128" ;;
    artllama) SHAPE="-DHEAD_GRP_SIZE=4 -DCS598_NB_K_HEADS=8 -DHEAD_ELEMS=128" ;;
    llama) SHAPE="-DHEAD_GRP_SIZE=4 -DCS598_NB_K_HEADS=8 -DHEAD_ELEMS=128" ;;
    *) echo "bad shape in $v (paper|llama|art|artllama)"; exit 1 ;;
  esac
  case "$dtype" in
    bf16) DT="-DINPUT_FP16=0 -DCACHE_ELEM_ENUM=0" ;;
    fp8)  DT="-DINPUT_FP16=0 -DCACHE_ELEM_ENUM=2" ;;
    *) echo "bad dtype in $v (bf16|fp8)"; exit 1 ;;
  esac
  case "$mode" in
    noskip)            MODE="-DSKIP_SOFTMAX_ATTN=0" ;;
    skipD[0-9])        MODE="-DSKIP_SOFTMAX_ATTN=1 -DSKIP_SOFTMAX_NB_BUF=${mode#skipD}" ;;
    skipD[0-9]stats)   n=${mode#skipD}; MODE="-DSKIP_SOFTMAX_ATTN=1 -DSKIP_SOFTMAX_NB_BUF=${n%stats} -DSKIP_SOFTMAX_ATTN_BLOCK_STATS=1" ;;
    *) echo "bad mode in $v (noskip|skipD<N>|skipD<N>stats)"; exit 1 ;;
  esac
  FLAGS=""
  for f in ${flags//_/ }; do
    case "$f" in
      nopdl) FLAGS+=" -DENABLE_PDL=0" ;;
      smid)  FLAGS+=" -DCS598_RECORD_SMID=1" ;;
      m1)    FLAGS+=" -DCS598_M1_HOIST=1" ;;
      m2)    FLAGS+=" -DCS598_M2=1" ;;
      cu129) ;;  # handled below: swaps the CUDA module for this build only
      *) echo "bad flag '$f' in $v (nopdl|smid|cu129|m1|m2)"; exit 1 ;;
    esac
  done
  DEFS="$SHAPE $DT $MODE$FLAGS ${EXTRA_DEFS:-}"
  B="$BUILD_ROOT/$v"
  echo "=== $v -> $B  ($DEFS)"
  (
    if [[ "_${flags}_" == *_cu129_* ]]; then
      module unload cudatoolkit >/dev/null 2>&1; module load cuda/12.9 >/dev/null 2>&1
    fi
    echo "    nvcc: $(nvcc --version | tail -1)"
    SRC="$XQA_SRC"; [[ $shape == art* ]] && SRC="$REPO/artifact-kernel/cpp/kernels/xqa"
    cmake -S "$SRC" -B "$B" -DCMAKE_BUILD_TYPE=Release -DBUILD_XQA_TESTS=ON \
      -DCMAKE_CUDA_ARCHITECTURES=90a-real "${DEPS_ARGS[@]}" \
      -DCMAKE_CXX_FLAGS="$DEFS" -DCMAKE_CUDA_FLAGS="$DEFS" > "$B.cmake.log" 2>&1 \
      || { tail -30 "$B.cmake.log"; exit 1; }
    # -res-usage in upstream CUDA flags prints registers/smem per kernel: keep the log, it is our smem metric.
    if ! cmake --build "$B" -j "${JOBS:-16}" --target unitTests > "$B.build.log" 2>&1; then
      grep -E "error" "$B.build.log" | head -20; echo "BUILD FAILED: $v (full log $B.build.log)"; exit 1
    fi
  ) || exit 1
  echo "built $B/unitTests"
  if [[ ! -d "$DEPS/eigen-src" && -d "$B/_deps/eigen-src" ]]; then
    mkdir -p "$DEPS" && cp -r "$B/_deps/googletest-src" "$B/_deps/eigen-src" "$DEPS/"
    DEPS_ARGS+=(-DFETCHCONTENT_SOURCE_DIR_GOOGLETEST="$DEPS/googletest-src" -DFETCHCONTENT_SOURCE_DIR_EIGEN="$DEPS/eigen-src")
  fi
done
