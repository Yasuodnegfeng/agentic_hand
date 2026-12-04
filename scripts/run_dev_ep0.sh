#!/usr/bin/env bash
# Parallel multi-repeat development runner strictly pinned to seed 0 (ep0 ONLY — NEVER touches held-out ep1+!).
# Usage:
#   bash scripts/run_dev_ep0.sh <task> [num_repeats=4] [tag=dev-ep0-x4] [profile=none]
# Examples:
#   bash scripts/run_dev_ep0.sh microwave_bowl_loading 4 dev-ep0-x4
#   bash scripts/run_dev_ep0.sh canned_food_tray_arrangement 4 dev-ep0-x4
set -euo pipefail

TASK="${1:-microwave_bowl_loading}"
REPEATS="${2:-4}"
TAG="${3:-dev-ep0-x4}"
PROFILE="${4:-full}"
GPU_OFFSET="${AGENTIC_GPU_OFFSET:-0}"
PERCEPTION_MODE="${AGENTIC_PERCEPTION_MODE:-sam3_multiview}"
TACTILE_MODE="${AGENTIC_TACTILE_MODE:-unfiltered_net}"
GEN_SPLIT="${AGENTIC_GENERALIZATION_SPLIT:-seen}"
if [[ "$GEN_SPLIT" != "seen" ]]; then
    echo "ERROR: dev evolution rollouts must use the server-side seen split (got AGENTIC_GENERALIZATION_SPLIT=$GEN_SPLIT). unseen is reserved for held-out test." >&2
    exit 1
fi
DEV_SEED_OFFSET="${AGENTIC_DEV_SEED_OFFSET:-0}"
SAM3_GPU="${AGENTIC_SAM3_GPU:-7}"
DEFAULT_MAX_GPUS=7
if [[ "$PERCEPTION_MODE" != "sam3_multiview" ]]; then
    DEFAULT_MAX_GPUS=8
fi
MAX_GPUS="${AGENTIC_MAX_GPUS:-$DEFAULT_MAX_GPUS}"
if [[ "$PERCEPTION_MODE" == "sam3_multiview" && "${AGENTIC_SAM3_SHARE_GPU:-0}" != "1" ]] && (( MAX_GPUS > SAM3_GPU )); then
    MAX_GPUS="$SAM3_GPU"
fi
NUM_GPUS=$(( REPEATS < MAX_GPUS ? REPEATS : MAX_GPUS ))
export AGENTIC_PERCEPTION_MODE="$PERCEPTION_MODE"
export AGENTIC_TACTILE_MODE="$TACTILE_MODE"
# Dev evolution rollouts intentionally run mutable (unfrozen) bundles; clear any inherited test-eval flag.
export AGENTIC_REQUIRE_FROZEN_BUNDLE=0

ROOT="/mnt/hwdata/zly/agentic_hand"
PY="/mnt/hwdata/zly/miniconda3/bin/python"
if [[ "$TASK" == "microwave_bowl_loading" ]]; then
    ANCHOR_FILE="/mnt/hwdata/zly/teleopdata/dataset/44_microwave_bowl_loading/replay-generalization/episode_000000.hdf5"
elif [[ "$TASK" == "canned_food_tray_arrangement" ]]; then
    ANCHOR_FILE="/mnt/hwdata/zly/teleopdata/dataset/26_canned_food_tray_line_arrangement/replay-generalization/episode_000000.hdf5"
else
    ANCHOR_FILE=""
fi
if [[ -n "$ANCHOR_FILE" && ! -f "$ANCHOR_FILE" ]]; then
    ANCHOR_FILE=""
fi

OUT_DIR="$ROOT/outputs/$TASK/dev-ep0-${PROFILE}-x${REPEATS}-${TAG}"
LOG_DIR="$ROOT/outputs/sim-servers-dev-ep0-g${GPU_OFFSET}"
mkdir -p "$OUT_DIR" "$LOG_DIR"
cd "$ROOT"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    read -rsp "Enter OPENAI_API_KEY (used for ${REPEATS}x ep0 dev repeats): " OPENAI_API_KEY
    echo
fi
export OPENAI_API_KEY

GPU_END=$((GPU_OFFSET + NUM_GPUS - 1))
echo "[dev-ep0] Launching $NUM_GPUS parallel sim servers on GPUs ${GPU_OFFSET}..${GPU_END} (ports $((19090 + GPU_OFFSET))..$((19090 + GPU_END))) for $REPEATS ep0 repeats (task=$TASK)..."

kill_my_ports() {
    for ((g=GPU_OFFSET; g<=GPU_END; g++)); do
        local port=$((19090 + g))
        pkill -9 -f "sim_hardware_server.py.*--port ${port}" 2>/dev/null || true
    done
}

trap kill_my_ports EXIT
kill_my_ports
sleep 2

if [[ "${AGENTIC_PERCEPTION_MODE:-}" == "sam3_multiview" ]]; then
    SAM3_PORT="${AGENTIC_SAM3_PORT:-19190}"
    SAM3_GPU="${AGENTIC_SAM3_GPU:-7}"
    SAM3_URL="${AGENTIC_SAM3_URL:-http://127.0.0.1:${SAM3_PORT}}"
    export AGENTIC_SAM3_URL="$SAM3_URL"
    if ! curl -sf "${SAM3_URL}/health" >/dev/null 2>&1; then
        echo "[dev-ep0] SAM 3 perception server not running at ${SAM3_URL}; auto-starting on GPU ${SAM3_GPU}..."
        AGENTIC_SAM3_DETACH=1 bash "$ROOT/scripts/launch_sam3_server.sh" "$SAM3_GPU" "$SAM3_PORT"
    else
        echo "[dev-ep0] SAM 3 perception server healthy at ${SAM3_URL}."
    fi
fi

for ((gpu=GPU_OFFSET; gpu<=GPU_END; gpu++)); do
    port=$((19090 + gpu))
    log="$LOG_DIR/gpu${gpu}_port${port}.log"
    if [[ "$PROFILE" == "none" ]]; then
        eval_seed=413
    else
        # Strictly dev-only seed range (100000000+), disjoint from held-out test seeds (200000000+)
        eval_seed=$((100000000 + DEV_SEED_OFFSET + gpu - GPU_OFFSET))
    fi
    extra_args=(--generalization-profile "$PROFILE" --generalization-split "$GEN_SPLIT" --eval-seed "$eval_seed")
    if [[ -n "$ANCHOR_FILE" && "$PROFILE" != "full" ]]; then
        extra_args+=(--anchor-hdf5 "$ANCHOR_FILE")
    fi
    if [[ -n "${AGENTIC_PERCEPTION_MODE:-}" ]]; then
        extra_args+=(--perception-mode "$AGENTIC_PERCEPTION_MODE")
    fi
    if [[ -n "${AGENTIC_TACTILE_MODE:-}" ]]; then
        extra_args+=(--tactile-mode "$AGENTIC_TACTILE_MODE")
    fi
    AGENTIC_HAND_DETACH=1 AGENTIC_HAND_CUDA_DEVICES="$gpu" \
        OMP_NUM_THREADS="${AGENTIC_SIM_CPU_THREADS:-4}" \
        MKL_NUM_THREADS="${AGENTIC_SIM_CPU_THREADS:-4}" \
        OPENBLAS_NUM_THREADS="${AGENTIC_SIM_CPU_THREADS:-4}" \
        setsid nohup bash "$ROOT/scripts/launch_sim_server.sh" "$TASK" --port "$port" "${extra_args[@]}" \
        >"$log" 2>&1 </dev/null &
    echo "[dev-ep0] GPU $gpu -> port $port (dev split=$GEN_SPLIT: ${extra_args[*]})"
    sleep 3
done

"$PY" - "$GPU_OFFSET" "$NUM_GPUS" <<'EOF'
import socket, sys, time
off, n = int(sys.argv[1]), int(sys.argv[2])
ports = [19090 + off + i for i in range(n)]
ready = set()
t0 = time.monotonic()
while len(ready) < n and time.monotonic() - t0 < 240.0:
    for p in ports:
        if p in ready:
            continue
        try:
            with socket.create_connection(("127.0.0.1", p), timeout=0.5):
                ready.add(p)
                print(f"[dev-ep0] GPU {p - 19090} (port {p}) READY ({len(ready)}/{n}, {time.monotonic()-t0:.0f}s)", flush=True)
        except OSError:
            pass
    if len(ready) < n:
        time.sleep(2.0)
if len(ready) < n:
    raise SystemExit(f"[dev-ep0] ERROR: ports not ready: {[p for p in ports if p not in ready]}")
EOF

gpu_list=$(seq -s, "$GPU_OFFSET" "$GPU_END")
EVAL_EXTRA=()
if [[ -n "${AGENTIC_SKILL_MODE:-}" ]]; then
    EVAL_EXTRA+=(--skill-mode "$AGENTIC_SKILL_MODE")
fi
if [[ -n "${AGENTIC_ROLE_SKILLS_DIR:-}" ]]; then
    EVAL_EXTRA+=(--role-skills-dir "$AGENTIC_ROLE_SKILLS_DIR")
fi
if [[ "${AGENTIC_NO_GENERAL_SKILLS:-0}" == "1" ]]; then
    EVAL_EXTRA+=(--no-general-skills)
fi
if [[ -n "${AGENTIC_MODEL:-}" ]]; then
    EVAL_EXTRA+=(--model "$AGENTIC_MODEL")
fi
if [[ -n "${AGENTIC_PERCEPTION_MODE:-}" ]]; then
    EVAL_EXTRA+=(--perception-mode "$AGENTIC_PERCEPTION_MODE")
fi
if [[ -n "${AGENTIC_SAM3_URL:-}" ]]; then
    EVAL_EXTRA+=(--sam3-url "$AGENTIC_SAM3_URL")
fi
"$PY" "$ROOT/scripts/run_8gpu_eval.py" \
    --task "$TASK" \
    --gpus "$gpu_list" \
    --trials "$REPEATS" \
    --seed 601 \
    --max-rounds 22 \
    --eval-split dev \
    --output "$OUT_DIR" \
    "${EVAL_EXTRA[@]}"

kill_my_ports
