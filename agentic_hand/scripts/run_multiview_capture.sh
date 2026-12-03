#!/usr/bin/env bash
# Capture 4-view calibrated RGB + offline GT snapshots across Bench2Dex profiles
# (`none`, `spat`, `vis`, `full`) in parallel on idle GPUs (~35s total).
#
# Usage:
#   bash scripts/run_multiview_capture.sh [TASK=canned_food_tray_arrangement] [SEED=413] [GPUS=2,3,4,5]
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
workspace=$(dirname "$root")

TASK="${1:-canned_food_tray_arrangement}"
SEED="${2:-413}"
GPUS_CSV="${3:-2,3,4,5}"
OUT_BASE="${AGENTIC_CAPTURE_OUT:-$root/outputs/sam3_accuracy_test/${TASK}}"
mkdir -p "$OUT_BASE"

IFS=',' read -r -a GPU_ARR <<< "$GPUS_CSV"
PROFILES=(none spat vis full)

jammy=/tmp/zly-vt-magic-jammy/rootfs
runtime="$workspace/uniagent/robodojo-runtime/robodojo/0.1.1-9a339c4d5fc10282"
kit="$runtime/venv/lib/python3.11/site-packages/isaacsim/kit"

run_one() {
    local profile="$1"
    local gpu="$2"
    local eval_seed="$SEED"
    if [[ "$profile" == "full" ]]; then
        eval_seed=$((200000000 + SEED - 413))
    fi
    local scene_out="$OUT_BASE/${profile}_seed${eval_seed}"
    local tmp_out="$OUT_BASE/_sim_tmp_${profile}_gpu${gpu}"
    mkdir -p "$scene_out" "$tmp_out/home" "$tmp_out/kit" "$tmp_out/xdg-cache" "$tmp_out/xdg-data" "$tmp_out/xdg-config" "$tmp_out/tmp"
    local log="$OUT_BASE/capture_${profile}.log"

    echo "[capture] Launching profile=$profile seed=$eval_seed on GPU $gpu -> $scene_out"
    if [[ -d "$jammy/lib/x86_64-linux-gnu" ]]; then
        mkdir -p "$tmp_out/kit-data" "$tmp_out/kit-logs" "$kit/cache" "$kit/data" "$kit/logs"
        local launch=(bwrap --die-with-parent --ro-bind / / --bind /tmp /tmp --bind "$OUT_BASE" "$OUT_BASE" --dev-bind /dev /dev --proc /proc)
        for lib in ld-linux-x86-64.so.2 libc.so.6 libm.so.6 libpthread.so.0 libdl.so.2 librt.so.1 libutil.so.1 libresolv.so.2 libnss_files.so.2 libnss_dns.so.2 libthread_db.so.1; do
            launch+=(--ro-bind "$jammy/lib/x86_64-linux-gnu/$lib" "$(readlink -f "/lib/x86_64-linux-gnu/$lib")")
        done
        launch+=(--bind "$tmp_out/kit" "$kit/cache" --bind "$tmp_out/kit-data" "$kit/data" --bind "$tmp_out/kit-logs" "$kit/logs" --bind "$tmp_out/home" /home/zly)
        launch+=(--setenv LD_PRELOAD "$workspace/miniconda3/lib/libstdc++.so.6")
        launch+=(--setenv LD_LIBRARY_PATH "$jammy/lib/x86_64-linux-gnu")
        launch+=(--setenv VK_ICD_FILENAMES /etc/vulkan/icd.d/nvidia_icd.json)
        launch+=(--setenv CUDA_VISIBLE_DEVICES "$gpu")
        launch+=(--setenv ENABLE_CAMERAS 1)
        launch+=(--setenv XDG_CACHE_HOME "$tmp_out/xdg-cache" --setenv XDG_DATA_HOME "$tmp_out/xdg-data")
        launch+=(--setenv XDG_CONFIG_HOME "$tmp_out/xdg-config" --setenv WARP_CACHE_PATH "$tmp_out/xdg-cache/warp")
        launch+=(--setenv TMPDIR "$tmp_out/tmp" --setenv TEMP "$tmp_out/tmp" --setenv TMP "$tmp_out/tmp" --setenv PYTHONDONTWRITEBYTECODE 1)
        launch+=(--chdir "$workspace/Bench2Dex")
        "${launch[@]}" "$runtime/venv/bin/python" -u "$root/scripts/capture_multiview_benchmark.py" \
            --task "$TASK" --profile "$profile" --eval-seed "$eval_seed" \
            --output-dir "$scene_out" --bench2dex-root "$workspace/Bench2Dex" \
            <<< Yes >"$log" 2>&1
    else
        CUDA_VISIBLE_DEVICES="$gpu" ENABLE_CAMERAS=1 VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
            XDG_CACHE_HOME="$tmp_out/xdg-cache" XDG_DATA_HOME="$tmp_out/xdg-data" \
            XDG_CONFIG_HOME="$tmp_out/xdg-config" PYTHONDONTWRITEBYTECODE=1 \
            "$runtime/venv/bin/python" -u "$root/scripts/capture_multiview_benchmark.py" \
            --task "$TASK" --profile "$profile" --eval-seed "$eval_seed" \
            --output-dir "$scene_out" --bench2dex-root "$workspace/Bench2Dex" \
            <<< Yes >"$log" 2>&1
    fi
    echo "[capture] DONE profile=$profile (log: $log)"
}

PIDS=()
for i in "${!PROFILES[@]}"; do
    gpu="${GPU_ARR[$((i % ${#GPU_ARR[@]}))]}"
    run_one "${PROFILES[$i]}" "$gpu" &
    PIDS+=($!)
    sleep 2
done

FAIL=0
for p in "${PIDS[@]}"; do
    if ! wait "$p"; then
        FAIL=1
    fi
done

if (( FAIL != 0 )); then
    echo "[capture] ERROR: one or more captures failed; check $OUT_BASE/capture_*.log" >&2
    exit 1
fi
echo "[capture] ALL 4 PROFILES CAPTURED in $OUT_BASE"
