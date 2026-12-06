# Source this on Delta (login or compute node): `source scripts/delta/env.sh`
# Delta RH9's default environment already provides CUDA 13.2 (module cudatoolkit/26.5_13.2, via the NVIDIA
# HPC SDK); `cuda/12.9` conflicts with it, so we keep the default and only add a newer CMake.
module reset >/dev/null 2>&1 || true
module load cmake/3.31.8

export REPO="${REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export XQA_SRC="$REPO/trtllm/cpp/kernels/xqa"
# Build trees are ~1GB each: keep them on the course project's /work/hdd (1 TB) when we can write there.
if [[ -z "${SCRATCH_ROOT:-}" ]]; then
  if [[ -w /work/hdd/<project> ]]; then SCRATCH_ROOT=/work/hdd/<project>/$USER/cs598; else SCRATCH_ROOT=$HOME/cs598-scratch; fi
fi
export SCRATCH_ROOT
export ACCOUNT="${ACCOUNT:-<account>}"
export BUILD_ROOT="${BUILD_ROOT:-$SCRATCH_ROOT/build}"
mkdir -p "$BUILD_ROOT"

echo "nvcc: $(command -v nvcc) ($(nvcc --version 2>/dev/null | tail -1))"
echo "cmake: $(cmake --version 2>/dev/null | head -1)"
echo "BUILD_ROOT=$BUILD_ROOT"
