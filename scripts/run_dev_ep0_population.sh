#!/usr/bin/env bash
# 8-GPU Parallel Role-Factorized Hypothesis Population Rollout strictly pinned to ep0!
# Runs K distinct candidate RoleSkillBundles simultaneously across GPUs (e.g., K=4 -> 2 GPUs/candidate on 8 GPUs).
#
# Usage:
#   bash scripts/run_dev_ep0_population.sh <task> <candidates_dir> <out_dir> [total_gpus=8] [profile=none]
set -euo pipefail

TASK="${1:-canned_food_tray_arrangement}"
CAND_DIR="${2:?Usage: run_dev_ep0_population.sh <task> <candidates_dir> <out_dir> [total_gpus=6] [profile=full]}"
OUT_DIR="${3:?Missing out_dir}"
TOTAL_GPUS="${4:-6}"
PROFILE="${5:-full}"
GPU_OFFSET="${AGENTIC_GPU_OFFSET:-0}"
GEN_SPLIT="${AGENTIC_GENERALIZATION_SPLIT:-seen}"
if [[ "$GEN_SPLIT" != "seen" ]]; then
    echo "ERROR: dev evolution rollouts must use the server-side seen split (got AGENTIC_GENERALIZATION_SPLIT=$GEN_SPLIT). unseen is reserved for held-out test." >&2
    exit 1
fi
PERCEPTION_MODE="${AGENTIC_PERCEPTION_MODE:-sam3_multiview}"
TACTILE_MODE="${AGENTIC_TACTILE_MODE:-unfiltered_net}"
DEV_SEED_OFFSET="${AGENTIC_DEV_SEED_OFFSET:-0}"
export AGENTIC_PERCEPTION_MODE="$PERCEPTION_MODE"
export AGENTIC_TACTILE_MODE="$TACTILE_MODE"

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

LOG_DIR="$ROOT/outputs/sim-servers-pop-g${GPU_OFFSET}"
mkdir -p "$OUT_DIR" "$LOG_DIR"
cd "$ROOT"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    read -rsp "Enter OPENAI_API_KEY (used for ${TOTAL_GPUS}-GPU ep0 population eval): " OPENAI_API_KEY
    echo
fi
export OPENAI_API_KEY

# Discover candidate directories from population_plan.json (ordered cand_0_elite, cand_1_*, ...)
mapfile -t CAND_SPECS < <("$PY" - "$CAND_DIR" <<'EOF'
import json, sys
from pathlib import Path
croot = Path(sys.argv[1])
plan = json.loads((croot / "population_plan.json").read_text(encoding="utf-8"))
for c in plan["candidates"]:
    print(f"{c['candidate_id']}|{c['bundle_dir']}")
EOF
)
NUM_CANDS="${#CAND_SPECS[@]}"
if (( NUM_CANDS == 0 )); then
    echo "ERROR: No candidates found in $CAND_DIR/population_plan.json" >&2
    exit 1
fi
if (( TOTAL_GPUS < NUM_CANDS )); then
    echo "ERROR: TOTAL_GPUS=$TOTAL_GPUS < NUM_CANDS=$NUM_CANDS" >&2
    exit 1
fi

GPU_END=$((GPU_OFFSET + TOTAL_GPUS - 1))
echo "[pop-ep0] Launching $TOTAL_GPUS parallel ep0 sim servers on GPUs ${GPU_OFFSET}..${GPU_END} for $NUM_CANDS distinct candidate bundles..."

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
        echo "[pop-ep0] SAM 3 perception server not running at ${SAM3_URL}; auto-starting on GPU ${SAM3_GPU}..."
        AGENTIC_SAM3_DETACH=1 bash "$ROOT/scripts/launch_sam3_server.sh" "$SAM3_GPU" "$SAM3_PORT"
    else
        echo "[pop-ep0] SAM 3 perception server healthy at ${SAM3_URL}."
    fi
fi

# Pre-compute GPU partition so ALL K candidates run on IDENTICAL paired full+seen dev seeds (CRN variance reduction!)
BASE_G=$((TOTAL_GPUS / NUM_CANDS))
REM_G=$((TOTAL_GPUS % NUM_CANDS))
declare -A GPU_SLOT_SEED
CUR_G=$GPU_OFFSET
for ((i=0; i<NUM_CANDS; i++)); do
    K_G=$BASE_G
    if (( i < REM_G )); then
        K_G=$((K_G + 1))
    fi
    for ((s=0; s<K_G; s++)); do
        g=$((CUR_G + s))
        if [[ "$PROFILE" == "none" ]]; then
            GPU_SLOT_SEED[$g]=413
        else
            # Strictly dev-only paired seed range (100000000+), disjoint from held-out test seeds (200000000+)
            GPU_SLOT_SEED[$g]=$((100000000 + DEV_SEED_OFFSET + s))
        fi
    done
    CUR_G=$((CUR_G + K_G))
done

for ((gpu=GPU_OFFSET; gpu<=GPU_END; gpu++)); do
    port=$((19090 + gpu))
    log="$LOG_DIR/gpu${gpu}_port${port}.log"
    eval_seed="${GPU_SLOT_SEED[$gpu]}"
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
        nohup bash "$ROOT/scripts/launch_sim_server.sh" "$TASK" --port "$port" "${extra_args[@]}" \
        >"$log" 2>&1 </dev/null &
    echo "[pop-ep0] GPU $gpu -> port $port (dev split=$GEN_SPLIT, paired seed=$eval_seed: ${extra_args[*]})"
    sleep 3
done

"$PY" - "$GPU_OFFSET" "$TOTAL_GPUS" <<'EOF'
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
                print(f"[pop-ep0] GPU {p - 19090} (port {p}) READY ({len(ready)}/{n}, {time.monotonic()-t0:.0f}s)", flush=True)
        except OSError:
            pass
    if len(ready) < n:
        time.sleep(2.0)
if len(ready) < n:
    raise SystemExit(f"[pop-ep0] ERROR: ports not ready: {[p for p in ports if p not in ready]}")
EOF

# Partition GPUs evenly across the K candidates and launch ALL K concurrently!
BASE_G=$((TOTAL_GPUS / NUM_CANDS))
REM_G=$((TOTAL_GPUS % NUM_CANDS))
CUR_G=$GPU_OFFSET
PIDS=()
for ((i=0; i<NUM_CANDS; i++)); do
    IFS='|' read -r CID CDIR <<< "${CAND_SPECS[$i]}"
    K_G=$BASE_G
    if (( i < REM_G )); then
        K_G=$((K_G + 1))
    fi
    G_START=$CUR_G
    G_STOP=$((CUR_G + K_G - 1))
    CUR_G=$((G_STOP + 1))
    GPU_LIST=$(seq -s, "$G_START" "$G_STOP")
    C_OUT="$OUT_DIR/$CID"
    mkdir -p "$C_OUT"

    EVAL_EXTRA=()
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

    echo "[pop-ep0] Candidate $CID -> GPUs [$GPU_LIST] ($K_G parallel ep0 trials) -> $C_OUT"
    "$PY" "$ROOT/scripts/run_8gpu_eval.py" \
        --task "$TASK" \
        --gpus "$GPU_LIST" \
        --trials "$K_G" \
        --seed $((601 + i * 10)) \
        --max-rounds "${AGENTIC_POP_MAX_ROUNDS:-22}" \
        --skill-mode compiled \
        --role-skills-dir "$CDIR" \
        --eval-split dev \
        --output "$C_OUT" \
        "${EVAL_EXTRA[@]}" \
        >"$C_OUT/eval_runner.log" 2>&1 &
    PIDS+=("$!")
done

FAIL=0
for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
        FAIL=1
    fi
done
if (( FAIL != 0 )); then
    echo "[pop-ep0] WARNING: one or more candidate shards returned non-zero (check eval_runner.log)." >&2
fi
echo "[pop-ep0] All $NUM_CANDS population candidates finished under: $OUT_DIR"
