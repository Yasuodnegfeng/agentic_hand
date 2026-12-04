#!/usr/bin/env bash
# Launch the Bench2Dex Isaac Sim hardware endpoint inside the same sandboxed
# runtime used by policy/vt_magic/run_runtime.sh.
#
# Usage: bash scripts/launch_sim_server.sh TASK [extra args...]
#   TASK = tennis_ball | microwave_bowl
# Env:   AGENTIC_HAND_CUDA_DEVICES (default 2), AGENTIC_HAND_OUTPUT_DIR
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(dirname "$root")
task=${1:-tennis_ball}
shift || true
gpu=${AGENTIC_HAND_CUDA_DEVICES:-2}
output=${AGENTIC_HAND_OUTPUT_DIR:-$root/outputs/sim-server-gpu${gpu}}
mkdir -p "$output/home" "$output/kit"

jammy=/tmp/zly-vt-magic-jammy/rootfs
runtime="$workspace/uniagent/robodojo-runtime/robodojo/0.1.1-9a339c4d5fc10282"
kit="$runtime/venv/lib/python3.11/site-packages/isaacsim/kit"

if [[ -d "$jammy/lib/x86_64-linux-gnu" ]]; then
    mkdir -p "$output/kit-data" "$output/kit-logs" "$kit/cache" "$kit/data" "$kit/logs"
    bwrap_die=()
    if [[ "${AGENTIC_HAND_DETACH:-0}" != "1" ]]; then
        bwrap_die=(--die-with-parent)
    fi
    launch=(bwrap "${bwrap_die[@]}" --ro-bind / / --bind /tmp /tmp --bind "$output" "$output" --dev-bind /dev /dev --proc /proc)
    for lib in ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libpthread.so.0 libdl.so.2 librt.so.1 libutil.so.1 libresolv.so.2 libnss_files.so.2 libnss_dns.so.2 libthread_db.so.1; do
        launch+=(--ro-bind "$jammy/lib/x86_64-linux-gnu/$lib" "$(readlink -f "/lib/x86_64-linux-gnu/$lib")")
    done
    launch+=(--bind "$output/kit" "$kit/cache" --bind "$output/kit-data" "$kit/data" --bind "$output/kit-logs" "$kit/logs" --bind "$output/home" /home/zly)
    launch+=(--setenv LD_PRELOAD "$workspace/miniconda3/lib/libstdc++.so.6")
    launch+=(--setenv LD_LIBRARY_PATH "$jammy/lib/x86_64-linux-gnu")
    launch+=(--setenv VK_ICD_FILENAMES /etc/vulkan/icd.d/nvidia_icd.json)
    launch+=(--setenv CUDA_VISIBLE_DEVICES "$gpu")
    launch+=(--setenv ENABLE_CAMERAS 1)
    mkdir -p "$output/xdg-cache" "$output/xdg-data" "$output/xdg-config" "$output/tmp"
    launch+=(--setenv XDG_CACHE_HOME "$output/xdg-cache" --setenv XDG_DATA_HOME "$output/xdg-data")
    launch+=(--setenv XDG_CONFIG_HOME "$output/xdg-config" --setenv WARP_CACHE_PATH "$output/xdg-cache/warp")
    launch+=(--setenv TMPDIR "$output/tmp" --setenv TEMP "$output/tmp" --setenv TMP "$output/tmp" --setenv PYTHONDONTWRITEBYTECODE 1)
    launch+=(--chdir "$workspace/Bench2Dex")
    exec "${launch[@]}" "$runtime/venv/bin/python" -u "$root/bench2dex_server/sim_hardware_server.py" \
        --task "$task" --bench2dex-root "$workspace/Bench2Dex" "$@" <<< Yes
else
    export CUDA_VISIBLE_DEVICES="$gpu"
    export ENABLE_CAMERAS=1
    export VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json
    export XDG_CACHE_HOME="$output/xdg-cache"
    export XDG_DATA_HOME="$output/xdg-data"
    export XDG_CONFIG_HOME="$output/xdg-config"
    export PYTHONDONTWRITEBYTECODE=1
    cd "$workspace/Bench2Dex"
    exec "$runtime/venv/bin/python" -u "$root/bench2dex_server/sim_hardware_server.py" \
        --task "$task" --bench2dex-root "$workspace/Bench2Dex" "$@" <<< Yes
fi
