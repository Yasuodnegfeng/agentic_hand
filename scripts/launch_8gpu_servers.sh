#!/usr/bin/env bash
# Launch 8 independent Bench2Dex Isaac Sim servers on GPUs 0..7 (ports 19090..19097)
# and wait until all 8 ports are listening.
# Usage: bash scripts/launch_8gpu_servers.sh [TASK] [ANCHOR_DIR] [PROFILE: none|spat|vis|full] [ANCHOR_OFFSET] [NUM_GPUS]
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
task=${1:-microwave_bowl_loading}
anchor_dir=${2:-${AGENTIC_HAND_ANCHOR_DIR:-}}
profile=${3:-${AGENTIC_HAND_GEN_PROFILE:-}}
anchor_offset=${4:-0}
num_gpus=${5:-8}
logdir="$root/outputs/sim-servers-8gpu"
mkdir -p "$logdir"

echo "[8gpu] Launching $num_gpus detached sim servers for task=$task on GPUs 0..$((num_gpus - 1)) (ports 19090..$((19090 + num_gpus - 1)))..."
if [[ -n "$anchor_dir" || -n "$profile" ]]; then
    echo "[8gpu] Official Bench2Dex protocol: profile=${profile:-none} anchor_dir=${anchor_dir:-none} offset=$anchor_offset num_gpus=$num_gpus"
fi
for ((gpu=0; gpu<num_gpus; gpu++)); do
    port=$((19090 + gpu))
    log="$logdir/gpu${gpu}_port${port}.log"
    ep_idx=$((anchor_offset + gpu))
    extra_args=()
    if [[ -n "$profile" ]]; then
        extra_args+=(--generalization-profile "$profile")
        if [[ "$profile" == "full" || "$profile" == "inv_cov" || "$profile" == "inv+cov" ]]; then
            extra_args+=(--eval-seed "$((200000000 + ep_idx))")
        else
            extra_args+=(--eval-seed "$((413 + ep_idx))")
        fi
    fi
    if [[ -n "$anchor_dir" && "$profile" != "full" && "$profile" != "inv_cov" && "$profile" != "inv+cov" ]]; then
        # Official Bench2Dex anchor ordering: main 0..24 + _1 25..49 (50 unique backgrounds)
        if (( ep_idx < 25 )); then
            anchor_file="$anchor_dir/episode_$(printf '%06d' "$ep_idx").hdf5"
        else
            anchor_file="$anchor_dir/episode_$(printf '%06d' "$ep_idx")_1.hdf5"
            if [[ ! -f "$anchor_file" ]]; then
                anchor_file="$anchor_dir/episode_$(printf '%06d' "$ep_idx").hdf5"
            fi
        fi
        if [[ ! -f "$anchor_file" ]]; then
            echo "[8gpu] ERROR: anchor file not found: $anchor_file" >&2
            exit 1
        fi
        extra_args+=(--anchor-hdf5 "$anchor_file")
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
        setsid nohup bash "$root/scripts/launch_sim_server.sh" "$task" --port "$port" "${extra_args[@]}" \
        >"$log" 2>&1 </dev/null &
    pid=$!
    echo "$pid" > "$logdir/gpu${gpu}.pid"
    echo "[8gpu] GPU $gpu -> port $port (pid=$pid) ${extra_args[*]}"
    sleep 3
done

echo "[8gpu] Waiting for all $num_gpus ports (19090..$((19090 + num_gpus - 1))) to come online (~45-90s)..."
/mnt/hwdata/zly/miniconda3/bin/python - "$num_gpus" <<'EOF'
import socket, sys, time
n_gpus = int(sys.argv[1])
ports = list(range(19090, 19090 + n_gpus))
ready = set()
t0 = time.monotonic()
while len(ready) < len(ports) and time.monotonic() - t0 < 240.0:
    for p in ports:
        if p in ready:
            continue
        try:
            with socket.create_connection(("127.0.0.1", p), timeout=0.5):
                ready.add(p)
                print(f"[8gpu] GPU {p - 19090} (port {p}) READY! ({len(ready)}/{n_gpus}, {time.monotonic()-t0:.0f}s)", flush=True)
        except OSError:
            pass
    if len(ready) < len(ports):
        time.sleep(2.0)
if len(ready) == len(ports):
    print(f"[8gpu] ALL {n_gpus} SIM SERVERS ONLINE!", flush=True)
else:
    missing = [p for p in ports if p not in ready]
    raise SystemExit(f"[8gpu] ERROR: Ports not ready after 240s: {missing}")
EOF
