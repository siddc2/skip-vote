#!/usr/bin/env bash
# Grab one H200 interactively. EXPENSIVE: 6x charge, so 10 minutes costs 1 allocation hour.
# Prefer smoke.sbatch / sweep.sbatch (3x). Exit the shell the moment you're done.
# Usage: scripts/delta/interactive.sh [minutes, default 15]
set -euo pipefail
ACCOUNT="${ACCOUNT:-<account>}"
srun --account="$ACCOUNT" --partition=gpuH200x8-interactive \
  --nodes=1 --gpus-per-node=1 --tasks-per-node=1 --cpus-per-task=16 --mem=64g \
  --time="00:${1:-15}:00" --pty bash
