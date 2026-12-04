#!/usr/bin/env bash
# Universal resumable official Bench2Dex runner for `none` | `spat` | `vis` | `full`.
# Usage:
#   bash scripts/run_profile_eval.sh <profile: spat|vis|full|none> [num_episodes=8] [start_offset=0] [tag=v7]
# Examples:
#   bash scripts/run_profile_eval.sh spat 8 0 v7      # 8-GPU quick test on spatial perturbation (ep00..07)
#   bash scripts/run_profile_eval.sh vis 8 0 v7       # 8-GPU quick test on visual perturbation (ep00..07)
#   bash scripts/run_profile_eval.sh full 8 0 v7      # 8-GPU quick test on full (spat+vis) perturbation (ep00..07)
#   bash scripts/run_profile_eval.sh full 50 0 v7     # Full 50-episode official Bench2Dex `full` benchmark
set -euo pipefail

PROFILE="${1:-full}"
TOTAL_EPS="${2:-8}"
START_OFFSET="${3:-0}"
TAG="${4:-v7}"
TASK="${5:-microwave_bowl_loading}"

case "$PROFILE" in
    none|spat|vis|full) ;;
    *) echo "ERROR: profile must be one of: none | spat | vis | full (got '$PROFILE')" >&2; exit 1 ;;
esac

ROOT="/mnt/hwdata/zly/agentic_hand"
PY="/mnt/hwdata/zly/miniconda3/bin/python"
if [[ "$TASK" == "microwave_bowl_loading" ]]; then
    ANCHOR_DIR="/mnt/hwdata/zly/teleopdata/dataset/44_microwave_bowl_loading/replay-generalization"
elif [[ "$TASK" == "canned_food_tray_arrangement" ]]; then
    ANCHOR_DIR="/mnt/hwdata/zly/teleopdata/dataset/26_canned_food_tray_line_arrangement/replay-generalization"
else
    ANCHOR_DIR=""
fi
if [[ -n "$ANCHOR_DIR" && ! -d "$ANCHOR_DIR" ]]; then
    echo "[info] No local anchor dir at $ANCHOR_DIR; running profile=$PROFILE with fresh official seeds."
    ANCHOR_DIR=""
fi
OUT_BASE="$ROOT/outputs/$TASK"
mkdir -p "$OUT_BASE"

cd "$ROOT"

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    read -rsp "Enter OPENAI_API_KEY (used for profile=$PROFILE, $TOTAL_EPS episodes): " OPENAI_API_KEY
    echo
fi
# Strip accidental bracketed-paste escapes (\e[200~ / \e[201~) and whitespace
OPENAI_API_KEY=$(RAW_KEY="$OPENAI_API_KEY" "$PY" -c '
import os, re
k = os.environ.get("RAW_KEY", "")
k = re.sub(r"\x1b\[[0-9;]*[A-Za-z~]", "", k)
k = "".join(ch for ch in k if 33 <= ord(ch) <= 126)
print(k, end="")
')
if [[ -z "$OPENAI_API_KEY" ]]; then
    echo "ERROR: OPENAI_API_KEY cannot be empty." >&2
    exit 1
fi
export OPENAI_API_KEY

# Fast 2-second API key preflight check BEFORE launching 8 Isaac Sim servers
"$PY" - "$ROOT/configs/default_config.json" <<'PYEOF'
import json, os, sys, urllib.error, urllib.request
cfg = json.load(open(sys.argv[1]))["llm"]
key = os.environ["OPENAI_API_KEY"]
masked = (key[:6] + "..." + key[-4:]) if len(key) >= 12 else ("*" * len(key))
base = (cfg.get("base_url") or os.environ.get(cfg.get("base_url_env", "OPENAI_BASE_URL"), "") or "https://api.openai.com/v1").rstrip("/")
print(f"[preflight] Checking API key ({masked}, len={len(key)}) against {base} (model={cfg.get('model')})...", flush=True)
req = urllib.request.Request(
    f"{base}/models",
    headers={"Authorization": f"Bearer {key}", "User-Agent": "openai-python/1.68.0"},
    method="GET",
)
try:
    with urllib.request.urlopen(req, timeout=15.0) as resp:
        print(f"[preflight] API key OK (HTTP {resp.status}).", flush=True)
except urllib.error.HTTPError as e:
    body = e.read().decode("utf-8", "replace")[:300]
    if e.code in (401, 403):
        print(f"[preflight] ERROR: API key rejected by {base} (HTTP {e.code}): {body}", file=sys.stderr)
        print(f"[preflight] Please double-check your key (masked={masked}, len={len(key)}) or run: export OPENAI_API_KEY='sk-...'", file=sys.stderr)
        sys.exit(1)
    print(f"[preflight] /models returned HTTP {e.code} (not an auth error); continuing.", flush=True)
except Exception as e:
    print(f"[preflight] Warning: could not verify /models ({e}); continuing.", flush=True)
PYEOF

END_OFFSET=$((START_OFFSET + TOTAL_EPS))
BATCH_DIRS=()
BATCH_OFFSETS=()

offset=$START_OFFSET
batch_idx=0
BATCH_SIZE="${AGENTIC_BATCH_SIZE:-4}"
if [[ "${AGENTIC_PERCEPTION_MODE:-}" == "sam3_multiview" ]]; then
    SAM3_PORT="${AGENTIC_SAM3_PORT:-19190}"
    SAM3_GPU="${AGENTIC_SAM3_GPU:-7}"
    SAM3_URL="${AGENTIC_SAM3_URL:-http://127.0.0.1:${SAM3_PORT}}"
    export AGENTIC_SAM3_URL="$SAM3_URL"
    if ! curl -sf "${SAM3_URL}/health" >/dev/null 2>&1; then
        echo "[sam3] SAM 3 perception server not running at ${SAM3_URL}; auto-starting on GPU ${SAM3_GPU}..."
        AGENTIC_SAM3_DETACH=1 bash "$ROOT/scripts/launch_sam3_server.sh" "$SAM3_GPU" "$SAM3_PORT"
    else
        echo "[sam3] SAM 3 perception server healthy at ${SAM3_URL}."
    fi
    # Reserve SAM3_GPU unless AGENTIC_SAM3_SHARE_GPU=1 (RTX 3090 24GB easily fits 1 sim 4GB + SAM3 7GB = 11GB)
    if [[ "${AGENTIC_SAM3_SHARE_GPU:-0}" != "1" ]] && (( BATCH_SIZE > SAM3_GPU )); then
        BATCH_SIZE="$SAM3_GPU"
        echo "[sam3] Capping sim BATCH_SIZE to $BATCH_SIZE (reserving GPU $SAM3_GPU for SAM 3; set AGENTIC_SAM3_SHARE_GPU=1 to run all 8 GPUs)."
    fi
fi
total_batches=$(( (TOTAL_EPS + BATCH_SIZE - 1) / BATCH_SIZE ))

while (( offset < END_OFFSET )); do
    batch_idx=$((batch_idx + 1))
    rem=$((END_OFFSET - offset))
    n_gpus=$(( rem < BATCH_SIZE ? rem : BATCH_SIZE ))
    ep_end=$((offset + n_gpus - 1))
    gpu_list=$(seq -s, 0 $((n_gpus - 1)))
    seed=$((601 + offset))
    bname="8gpu-official-${PROFILE}-ep${offset}-${ep_end}-${TAG}"
    out_dir="$OUT_BASE/$bname"

    BATCH_DIRS+=("$out_dir")
    BATCH_OFFSETS+=("$offset")

    batch_done=0
    if [[ -f "$out_dir/combined_summary.json" ]]; then
        batch_done=$("$PY" -c 'import json,sys; s=json.load(open(sys.argv[1])); n=int(sys.argv[2]); print(1 if bool(s.get("batch_complete", int(s.get("completed_trials",0)) >= n)) and int(s.get("completed_trials",0)) >= n and len(s.get("trials",[])) >= n else 0)' "$out_dir/combined_summary.json" "$n_gpus" 2>/dev/null || echo 0)
    fi

    if [[ "$batch_done" == "1" ]]; then
        echo "============================================================"
        echo "[$batch_idx/$total_batches] SKIPPING $bname (already completed $n_gpus/$n_gpus)"
        echo "============================================================"
    else
        echo "============================================================"
        echo "[$batch_idx/$total_batches] Launching profile=$PROFILE for ep${offset}..ep${ep_end} ($n_gpus GPUs, tag=$TAG)..."
        echo "============================================================"
        pkill -9 -f sim_hardware_server.py || true
        sleep 2
        if [[ "$PROFILE" == "full" || -z "$ANCHOR_DIR" ]]; then
            bash "$ROOT/scripts/launch_8gpu_servers.sh" "$TASK" "" "$PROFILE" "$offset" "$n_gpus"
        else
            bash "$ROOT/scripts/launch_8gpu_servers.sh" "$TASK" "$ANCHOR_DIR" "$PROFILE" "$offset" "$n_gpus"
        fi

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
        if [[ "${AGENTIC_REQUIRE_FROZEN_BUNDLE:-0}" == "1" ]]; then
            EVAL_EXTRA+=(--require-frozen-bundle)
        fi
        "$PY" "$ROOT/scripts/run_8gpu_eval.py" \
            --task "$TASK" \
            --gpus "$gpu_list" \
            --trials "$n_gpus" \
            --seed "$seed" \
            --max-rounds 22 \
            --eval-split test \
            --output "$out_dir" \
            "${EVAL_EXTRA[@]}" || echo "[profile-eval] WARNING: batch $bname is INCOMPLETE (run_8gpu_eval exit=$?); it will be reported as missing, not as a success rate."
    fi

    offset=$((offset + n_gpus))
done

pkill -9 -f sim_hardware_server.py || true

echo "============================================================"
echo "[SUMMARY] Aggregating profile=$PROFILE (ep${START_OFFSET}..ep$((END_OFFSET-1)), tag=$TAG)..."
echo "============================================================"
"$PY" - "$PROFILE" "$START_OFFSET" "$((END_OFFSET-1))" "$TAG" "$OUT_BASE" "${BATCH_OFFSETS[@]}" "--" "${BATCH_DIRS[@]}" << 'EOF'
import json, math, sys
from pathlib import Path

profile, s_ep, e_ep, tag, out_base = sys.argv[1:6]
rest = sys.argv[6:]
sep = rest.index("--")
offsets = [int(x) for x in rest[:sep]]
dirs = [Path(x) for x in rest[sep + 1:]]

all_eps = []
missing_eps: list[int] = []
expected_eps = list(range(int(s_ep), int(e_ep) + 1))
for off, d in zip(offsets, dirs):
    p = d / "combined_summary.json"
    if not p.exists():
        print(f"  [MISSING] {p}")
        continue
    s = json.loads(p.read_text())
    trials = sorted(s.get("trials", []), key=lambda x: int(x["gpu"]))
    if not trials:
        print(f"  [EMPTY/FAILED] {d.name}: completed_trials=0 (check {d}/gpu0.log)")
        continue
    ok = sum(1 for t in trials if t["success"])
    st = s.get("batch_status", "COMPLETE" if int(s.get("completed_trials", 0)) >= int(s.get("requested_trials", 0)) else "INCOMPLETE_INVALID")
    print(f"  Batch {d.name} [{st}]: {ok}/{len(trials)} completed | mean_rounds={s['mean_rounds']} | cost=${s['estimated_cost_usd']:.2f}")
    for t in trials:
        all_eps.append({
            "episode": off + int(t["gpu"]),
            "batch": d.name,
            "gpu": int(t["gpu"]),
            "success": bool(t["success"]),
            "rounds": int(t["rounds"]),
            "verify_rejections": int(t.get("verify_rejections", 0)),
            "cost_usd": float((t.get("token_usage") or {}).get("estimated_cost_usd", 0.0)),
            "termination": t.get("termination"),
        })

if all_eps or expected_eps:
    done_ids = {e["episode"] for e in all_eps}
    missing_eps = [ep for ep in expected_eps if ep not in done_ids]
    n_req = len(expected_eps)
    n = len(all_eps)
    complete = (n_req > 0) and not missing_eps
    succ = sum(1 for e in all_eps if e["success"])
    def _wilson(k, m):
        if m <= 0:
            return [0.0, 0.0]
        ph = k / m
        z = 1.96
        dn = 1.0 + z * z / m
        c = (ph + z * z / (2.0 * m)) / dn
        h = (z / dn) * math.sqrt((ph * (1.0 - ph) + z * z / (4.0 * m)) / m)
        return [round(max(0.0, c - h), 4), round(min(1.0, c + h), 4)]
    p_hat = succ / max(1, n_req)
    ci = _wilson(succ, n_req)
    mean_r = round(sum(e["rounds"] for e in all_eps) / max(1, n), 2)
    total_cost = round(sum(e["cost_usd"] for e in all_eps), 2)
    total_rej = sum(e["verify_rejections"] for e in all_eps)
    agg = {
        "profile": profile,
        "tag": tag,
        "episodes": f"ep{s_ep}..ep{e_ep}",
        "requested_episodes": n_req,
        "total_trials": n,
        "missing_episodes": missing_eps,
        "coverage": round(n / max(1, n_req), 4),
        "status": "COMPLETE" if complete else "INCOMPLETE_INVALID",
        "successes": succ,
        "success_rate": round(p_hat, 4) if complete else None,
        "wilson_95_ci": ci if complete else None,
        "success_rate_completed_only": round(succ / max(1, n), 4),
        "success_rate_missing_as_failure": round(p_hat, 4),
        "mean_rounds": mean_r,
        "total_verify_rejections": total_rej,
        "total_cost_usd": total_cost,
        "per_episode": all_eps,
    }
    out_p = Path(out_base) / f"official-{profile}-{n_req}-ep{s_ep}-{e_ep}-{tag}-summary.json"
    out_p.write_text(json.dumps(agg, indent=2, ensure_ascii=False))
    if complete:
        print(f"\n>>> OFFICIAL {profile.upper()} ({n_req} EPISODES ep{s_ep}..ep{e_ep}, {tag}): {succ}/{n_req} = {100*p_hat:.1f}% | Wilson 95% CI={ci} | mean_rounds={mean_r} | verify_rej={total_rej} | total_cost=${total_cost:.2f}")
    else:
        print(f"\n>>> INCOMPLETE {profile.upper()} benchmark ({n}/{n_req} episodes; missing={missing_eps}) -> success_rate WITHHELD. completed-only={succ}/{n} (diagnostic only)")
    print(f"Saved: {out_p}")
EOF
