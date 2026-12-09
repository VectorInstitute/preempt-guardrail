#!/bin/bash
# Fine-tune distilbert-base-cased on the synthetic NAME, AGE, and MONEY splits.
# Submit from the repo root. pii-train/data is gitignored, so copy it over first.
#   mkdir -p logs
#   sbatch --export=ALL pii-train/train/train.sbatch
# Optional: DATA_DIR (default pii-train/data), OUT_ROOT, TRAIN_ARGS (extra train.train flags).
#SBATCH --job-name=pii-train-distilbert
#SBATCH --gres=gpu:a40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail

echo "Running on $(hostname)"
date

export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

REPO=${SLURM_SUBMIT_DIR:-$PWD}
DATA_DIR=${DATA_DIR:-$REPO/pii-train/data}
OUT=${OUT_ROOT:-$HOME/preempt-distilbert-synth}/${SLURM_JOB_ID:-local}
mkdir -p "$OUT"
echo "Reading $DATA_DIR, writing run data to $OUT"

cd "$REPO/pii-train"
uv run --group train python -m train.prepare --data-dir "$DATA_DIR" --output-dir "$OUT/data"
# shellcheck disable=SC2086
uv run --group train python -m train.train --data-dir "$OUT/data" --output-dir "$OUT" ${TRAIN_ARGS:-}
uv run --group train python -m train.misses --run-dir "$OUT"
