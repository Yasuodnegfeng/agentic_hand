#!/usr/bin/env bash
# End-to-end Cut-2 Closed-Loop Co-Evolution strictly pinned to ep0 (NEVER touches held-out ep1+!).
#
# Usage:
#   bash scripts/run_evolution_loop.sh <task> <start_bundle_dir> <out_prefix> [epochs=2] [group_size=4] [dev_profile=none]
#
# Example (evolve video-compiled v0 -> v1 -> v2 on ep0 with G=4 parallel GPUs per epoch):
#   export OPENAI_API_KEY=...
#   bash scripts/run_evolution_loop.sh \
#       <task_name> \
#       skills/compiled/<task_name>_v0 \
#       skills/compiled/<task_name> \
#       2 4 none
#
# Optional env vars:
#   AGENTIC_MODEL=<model_override>
#   AGENTIC_NO_OPAQUE_ORACLE=1   # Label-free evolution (pure Physical Surrogate Verifier, zero terminal oracle)
set -euo pipefail

TASK="${1:?Usage: bash scripts/run_evolution_loop.sh <task_name> [start_bundle_dir] [out_prefix] [epochs] [group_size] [dev_profile]}"
START_BUNDLE="${2:-skills/compiled/${TASK}_v0}"
OUT_PREFIX="${3:-skills/compiled/${TASK}}"
EPOCHS="${4:-2}"
GROUP_SIZE="${5:-7}"
DEV_PROFILE="${6:-full}"
export AGENTIC_PERCEPTION_MODE="${AGENTIC_PERCEPTION_MODE:-sam3_multiview}"
export AGENTIC_TACTILE_MODE="${AGENTIC_TACTILE_MODE:-unfiltered_net}"
export AGENTIC_GENERALIZATION_SPLIT="${AGENTIC_GENERALIZATION_SPLIT:-seen}"

ROOT="/mnt/hwdata/zly/agentic_hand"
PY="/mnt/hwdata/zly/miniconda3/bin/python"
cd "$ROOT"

if [[ ! -d "$START_BUNDLE" ]]; then
    echo "ERROR: Starting bundle directory not found: $START_BUNDLE" >&2
    echo "Run scripts/compile_video_skills.py (or scripts/evolve_role_skills.py --init-empty) first." >&2
    exit 1
fi

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    read -rsp "Enter OPENAI_API_KEY (used for ${EPOCHS} evolution epochs x G=${GROUP_SIZE} ep0 rollouts): " OPENAI_API_KEY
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

# Fast 2-second API key preflight check BEFORE launching 7 Isaac Sim servers
"$PY" - "$ROOT/configs/default_config.json" <<'PYEOF'
import json, os, sys, urllib.error, urllib.request
cfg = json.load(open(sys.argv[1]))["llm"]
key = os.environ["OPENAI_API_KEY"]
masked = (key[:6] + "..." + key[-4:]) if len(key) >= 12 else ("*" * len(key))
base = (cfg.get("base_url") or os.environ.get(cfg.get("base_url_env", "OPENAI_BASE_URL"), "") or "https://api.openai.com/v1").rstrip("/")
print(f"[preflight] Checking API key ({masked}, len={len(key)}) against {base} (model={cfg.get('model')}, wire_api={cfg.get('wire_api')})...", flush=True)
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
        sys.exit(1)
    print(f"[preflight] /models returned HTTP {e.code} (not an auth error); continuing.", flush=True)
except Exception as e:
    print(f"[preflight] Warning: could not verify /models ({e}); continuing.", flush=True)
PYEOF

CUR_BUNDLE="$START_BUNDLE"
PREFIX_BASE="$(basename "$OUT_PREFIX")"
echo "============================================================"
echo "[EVOLUTION LOOP] task=$TASK | start=$CUR_BUNDLE | epochs=$EPOCHS | G=$GROUP_SIZE | profile=$DEV_PROFILE"
echo "============================================================"

for ((ep=1; ep<=EPOCHS; ep++)); do
    CUR_VER="$("$PY" -c 'import json,sys; p=sys.argv[1]; print(json.load(open(p)).get("version","v0"))' "$CUR_BUNDLE/manifest.json" 2>/dev/null || echo "v$((ep - 1))")"
    NEXT_VER="$("$PY" -c 'import sys; s=sys.argv[1].strip().lower(); print(f"v{int(s[1:])+1}" if s.startswith("v") and s[1:].isdigit() else "v1")' "$CUR_VER")"
    NEXT_BUNDLE="${OUT_PREFIX}_${NEXT_VER}"
    TAG="evo-${PREFIX_BASE}-${CUR_VER}-to-${NEXT_VER}"
    ROLLOUT_DIR="$ROOT/outputs/$TASK/dev-ep0-${DEV_PROFILE}-x${GROUP_SIZE}-${TAG}"
    DEV_OFFSET="$("$PY" -c 'import sys; s=sys.argv[1].strip().lower(); ep=int(sys.argv[2]); print(int(s[1:])*10 if s.startswith("v") and s[1:].isdigit() else (ep-1)*10)' "$CUR_VER" "$ep")"

    if [[ -f "$NEXT_BUNDLE/manifest.json" ]]; then
        echo "------------------------------------------------------------"
        echo "[Epoch $ep/$EPOCHS] Skipping $CUR_VER -> $NEXT_VER ($NEXT_BUNDLE/manifest.json already exists)"
        echo "------------------------------------------------------------"
        CUR_BUNDLE="$NEXT_BUNDLE"
        continue
    fi

    rollout_done=0
    if [[ -f "$ROLLOUT_DIR/combined_summary.json" ]]; then
        rollout_done="$("$PY" -c 'import json,sys; s=json.load(open(sys.argv[1])); g=int(sys.argv[2]); ex=s.get("worker_exit_codes") or {}; ok_ex=bool(ex) and all(int(v)==0 for v in ex.values()); print(1 if int(s.get("completed_trials",0))>=g and len(s.get("trials",[]))>=g and ok_ex else 0)' "$ROLLOUT_DIR/combined_summary.json" "$GROUP_SIZE" 2>/dev/null || echo 0)"
    fi

    if [[ "$rollout_done" == "1" ]]; then
        echo "------------------------------------------------------------"
        echo "[Epoch $ep/$EPOCHS] Reusing completed G=$GROUP_SIZE dev rollouts at $ROLLOUT_DIR"
        echo "------------------------------------------------------------"
    else
        echo "------------------------------------------------------------"
        echo "[Epoch $ep/$EPOCHS] Running G=$GROUP_SIZE parallel dev rollouts (profile=$DEV_PROFILE, split=$AGENTIC_GENERALIZATION_SPLIT, perception=$AGENTIC_PERCEPTION_MODE, tactile=$AGENTIC_TACTILE_MODE): $CUR_BUNDLE ($CUR_VER -> $NEXT_VER)"
        echo "------------------------------------------------------------"
        AGENTIC_SKILL_MODE=compiled \
        AGENTIC_ROLE_SKILLS_DIR="$(cd "$CUR_BUNDLE" && pwd)" \
        AGENTIC_DEV_SEED_OFFSET="$DEV_OFFSET" \
            bash "$ROOT/scripts/run_dev_ep0.sh" "$TASK" "$GROUP_SIZE" "$TAG" "$DEV_PROFILE"
    fi

    echo "------------------------------------------------------------"
    echo "[Epoch $ep/$EPOCHS] Running Physical Surrogate Verifier + Role-Factorized TF-GRPO -> $NEXT_BUNDLE"
    echo "------------------------------------------------------------"
    EVO_EXTRA=()
    if [[ -n "${AGENTIC_MODEL:-}" ]]; then
        EVO_EXTRA+=(--model "$AGENTIC_MODEL")
    fi
    if [[ "${AGENTIC_NO_OPAQUE_ORACLE:-0}" == "1" ]]; then
        EVO_EXTRA+=(--no-opaque-oracle)
    fi

    "$PY" "$ROOT/scripts/evolve_role_skills.py" \
        --task "$TASK" \
        --parent-bundle "$CUR_BUNDLE" \
        --rollouts "$ROLLOUT_DIR" \
        --out "$NEXT_BUNDLE" \
        "${EVO_EXTRA[@]}"

    CUR_BUNDLE="$NEXT_BUNDLE"
done

echo "============================================================"
echo "[EVOLUTION COMPLETE] Final evolved bundle ready for held-out ep1+ evaluation:"
echo "  $CUR_BUNDLE"
echo ""
echo "Next step — evaluate on held-out full perturbation (ep1..ep8):"
echo "  AGENTIC_SKILL_MODE=compiled \\"
echo "  AGENTIC_ROLE_SKILLS_DIR=\"$(cd "$CUR_BUNDLE" && pwd)\" \\"
echo "    bash scripts/run_profile_eval.sh full 8 1 evo-v${EPOCHS} $TASK"
echo "============================================================"
