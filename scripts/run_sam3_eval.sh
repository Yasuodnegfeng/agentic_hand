#!/usr/bin/env bash
# Run Zero-GT SAM 3 Multi-View 3D Accuracy Evaluation on captured Bench2Dex scenes.
# Uses the already-installed local SAM 3 venv & 3.45GB local weights (zero downloads).
#
# Usage:
#   bash scripts/run_sam3_eval.sh [TASK=canned_food_tray_arrangement] [GPU=2]
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(dirname "$root")

TASK="${1:-canned_food_tray_arrangement}"
GPU="${2:-2}"
CAPTURE_ROOT="${AGENTIC_CAPTURE_OUT:-$root/outputs/sam3_accuracy_test/${TASK}}"
SAM3_PY="$workspace/GaP/open-robot-skills/tools/sam3/.venv/bin/python"
SAM3_CKPT="$workspace/GaP/sam3-weights/sam3.pt"

if [[ ! -x "$SAM3_PY" ]]; then
    echo "ERROR: SAM 3 python venv not found at $SAM3_PY" >&2
    exit 1
fi
if [[ ! -f "$SAM3_CKPT" ]]; then
    echo "ERROR: SAM 3 checkpoint not found at $SAM3_CKPT" >&2
    exit 1
fi

echo "[sam3-eval] GPU=$GPU | capture_root=$CAPTURE_ROOT"
CUDA_VISIBLE_DEVICES="$GPU" "$SAM3_PY" -u "$root/scripts/eval_sam3_multiview_error.py" \
    --capture-root "$CAPTURE_ROOT" \
    --checkpoint "$SAM3_CKPT" \
    --device cuda
