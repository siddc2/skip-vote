#!/usr/bin/env bash
# Batch version (build first on the login node -- building here wastes GPU hours):
#   sbatch scripts/delta/sweep.sbatch paper_fp8_noskip paper_fp8_skipD3
# Cost: 3x elapsed time (20 min = 1 allocation hour). Set --time from what smoke.sbatch showed.
#SBATCH --account=<account>
#SBATCH --job-name=cs598-sweep
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --gpus-per-node=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=00:45:00
#SBATCH --output=%x-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
scripts/delta/sweep.sh "$@"
