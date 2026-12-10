#!/usr/bin/env bash
# Full utility sweep matching reports/sweep-v3.md, with the 461545 recognizer.
#
# Prerequisites (from the repo root):
#   1. uv sync --group pii-bench --extra torch   # torch only if you use pytorch backend
#   2. pii-bench/data/dataset.jsonl               # already built
#   3. pii-bench/.env with VP_API_KEY and LLM_API_BASE_URL
#   4. pii-train/runs/461545/onnx/{model.int8.onnx,tokenizer files}
#
# Protocol:
#   1. NER detection (misses / extras / leakage)  — skip with SKIP_DETECTION=1 if already done
#   2. Generator A, A', B for ε ∈ {0.2, 0.5, 1} × draws {0, 1, 2}
#   3. Judge both pairs (A vs A', A vs B), both presentation orders
#   4. Write reports/<run-id>.md via report.summarize
#
# Usage (from pii-bench/):
#   chmod +x run_sweep.sh
#   ./run_sweep.sh
#   RUN_ID=sweep-461545-pilot LIMIT=12 ./run_sweep.sh   # cheap smoke
set -euo pipefail

cd "$(dirname "$0")"

RUN_ID=${RUN_ID:-sweep-461545}
MODEL_PATH=${MODEL_PATH:-../pii-train/runs/461545/onnx}
ONNX_FILE=${ONNX_FILE:-model.int8.onnx}
WORKERS=${WORKERS:-8}
# Keep as a string so `set -u` does not fail when LIMIT is unset.
LIMIT_FLAG=()
if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_FLAG=(--limit "$LIMIT")
fi
run_py() {
  uv run --project .. python "$@" ${LIMIT_FLAG[@]+"${LIMIT_FLAG[@]}"}
}

if [[ ! -f .env ]]; then
  echo "Missing pii-bench/.env. Copy .env.example and set VP_API_KEY and LLM_API_BASE_URL." >&2
  exit 1
fi
# shellcheck disable=SC1091
set -a
source .env
set +a
if [[ -z "${VP_API_KEY:-}" || -z "${LLM_API_BASE_URL:-}" ]]; then
  echo "VP_API_KEY and LLM_API_BASE_URL must be set in pii-bench/.env" >&2
  exit 1
fi

EPSILONS=(0.2 0.5 1)
DRAWS=(0 1 2)

echo "== run-id=$RUN_ID model=$MODEL_PATH/$ONNX_FILE =="

if [[ "${SKIP_DETECTION:-0}" != "1" ]]; then
  echo "== 1/4 detection =="
  mkdir -p "runs/$RUN_ID"
  run_py -m metrics.detection \
    --model-path "$MODEL_PATH" \
    --onnx-file "$ONNX_FILE" \
    --out "runs/$RUN_ID/detection_validation.jsonl" \
    | tee "runs/$RUN_ID/detection_report.txt"
else
  echo "== 1/4 detection skipped =="
fi

echo "== 2/4 generator (A, A', B) =="
for eps in "${EPSILONS[@]}"; do
  for draw in "${DRAWS[@]}"; do
    echo "-- epsilon=$eps draw=$draw"
    run_py -m runner.pipeline \
      --run-id "$RUN_ID" \
      --model-path "$MODEL_PATH" \
      --onnx-file "$ONNX_FILE" \
      --epsilon "$eps" \
      --draw "$draw" \
      --workers "$WORKERS"
  done
done

echo "== 3/4 judge =="
run_py -m metrics.judge \
  --run-id "$RUN_ID" \
  --workers "$WORKERS"

echo "== 4/4 summarize =="
uv run --project .. python -m report.summarize --run-id "$RUN_ID" \
  | tee "reports/${RUN_ID}.md"

echo "Done. Results under runs/$RUN_ID/ and reports/${RUN_ID}.md"
