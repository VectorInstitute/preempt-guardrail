#!/bin/bash
# Write missed and spurious spans for a finished training run.
# Submit from the repo root with the job id of the train.sbatch run:
#   mkdir -p logs
#   RUN_ID=123456 sbatch --export=ALL pii-train/train/misses.sbatch
# Optional: OUT_ROOT, MISSES_ARGS (extra train.misses flags, e.g. "--labels MONEY").
#SBATCH --job-name=pii-train-misses
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

echo "Running on $(hostname)"
date

export TOKENIZERS_PARALLELISM=false
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

: "${RUN_ID:?set RUN_ID to the train.sbatch job id}"
REPO=${SLURM_SUBMIT_DIR:-$PWD}
RUN_DIR=${OUT_ROOT:-$HOME/preempt-distilbert-synth}/$RUN_ID

cd "$REPO/pii-train"
# shellcheck disable=SC2086
uv run --group train python -m train.misses --run-dir "$RUN_DIR" ${MISSES_ARGS:-}
