#!/usr/bin/env bash
# Launch the standalone local Zero-GT SAM 3 3D Perception Server on a dedicated GPU.
#
# Usage:
#   bash scripts/launch_sam3_server.sh [GPU=7] [PORT=19190]
#   AGENTIC_SAM3_DETACH=1 bash scripts/launch_sam3_server.sh 7 19190   # background daemon
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(dirname "$root")

GPU="${1:-7}"
PORT="${2:-19190}"
SAM3_PY="${AGENTIC_SAM3_PY:-$workspace/GaP/open-robot-skills/tools/sam3/.venv/bin/python}"
SAM3_CKPT="${AGENTIC_SAM3_CKPT:-$workspace/GaP/sam3-weights/sam3.pt}"
CPU_THREADS="${AGENTIC_SAM3_CPU_THREADS:-4}"
export OMP_NUM_THREADS="$CPU_THREADS"
export MKL_NUM_THREADS="$CPU_THREADS"
export OPENBLAS_NUM_THREADS="$CPU_THREADS"
export NUMEXPR_NUM_THREADS="$CPU_THREADS"
export VECLIB_MAXIMUM_THREADS="$CPU_THREADS"
LOG_DIR="$root/outputs/sam3-server"
mkdir -p "$LOG_DIR"

if [[ ! -x "$SAM3_PY" ]]; then
    echo "ERROR: SAM 3 venv python not found at $SAM3_PY" >&2
    exit 1
fi
if [[ ! -f "$SAM3_CKPT" ]]; then
    echo "ERROR: SAM 3 checkpoint not found at $SAM3_CKPT" >&2
    exit 1
fi

if [[ "${AGENTIC_SAM3_DETACH:-0}" == "1" ]]; then
    log="$LOG_DIR/sam3_gpu7_port${PORT}.log"
    if [[ "$GPU" != "7" ]]; then
        log="$LOG_DIR/sam3_gpu${GPU}_port${PORT}.log"
    fi
    CUDA_VISIBLE_DEVICES="$GPU" setsid nohup "$SAM3_PY" -u "$root/scripts/sam3_perception_server.py" \
        --host 127.0.0.1 --port "$PORT" --checkpoint "$SAM3_CKPT" --device cuda \
        >"$log" 2>&1 </dev/null &
    pid=$!
    echo "$pid" > "$LOG_DIR/sam3_port${PORT}.pid"
    echo "[sam3-server] Started detached on GPU $GPU port $PORT (pid=$pid, log=$log); waiting for /health..."
    for _ in $(seq 1 60); do
        if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
            echo "[sam3-server] READY at http://127.0.0.1:${PORT}"
            exit 0
        fi
        sleep 1
    done
    echo "[sam3-server] ERROR: failed to become healthy within 60s; tail of $log:" >&2
    tail -n 30 "$log" >&2 || true
    exit 1
else
    echo "[sam3-server] Starting foreground on GPU $GPU port $PORT..."
    exec env CUDA_VISIBLE_DEVICES="$GPU" "$SAM3_PY" -u "$root/scripts/sam3_perception_server.py" \
        --host 127.0.0.1 --port "$PORT" --checkpoint "$SAM3_CKPT" --device cuda
fi
