#!/usr/bin/env bash
# End-to-end 8-GPU Role-Factorized Visuo-Tactile Hypothesis Population Evolution (strictly pinned to ep0!).
#
# Per epoch:
#   1. Mine failure hotspots + render 3 role-private Visuo-Tactile PNG sheets -> LLM proposes K=4
#      structurally distinct RoleSkillBundle candidates (cand_0_elite + 3 diverse hypotheses).
#   2. Evaluate ALL K=4 candidates in parallel across 8 GPUs (2 GPUs/candidate, pinned to ep0).
#   3. Run Informationally Isolated Physical Surrogate Verifier + Elitist Promotion / Rollback +
#      update persistent `evolution_ledger.json` (eliminated_hypotheses + elite_history).
#
# Usage:
#   bash scripts/run_population_evo.sh <task> <start_bundle_dir> <out_prefix> [epochs=2] [K=4] [total_gpus=8] [seed_rollout_dir=""]
# Example:
#   export OPENAI_API_KEY=...
#   bash scripts/run_population_evo.sh \
#       canned_food_tray_arrangement \
#       skills/compiled/canned_food_tray_arrangement_v2 \
#       skills/compiled/canned_pop \
#       2 4 8 \
#       outputs/canned_food_tray_arrangement/dev-ep0-none-x8-evo-canned_food_tray_arrangement-v1-to-v2
set -euo pipefail

TASK="${1:-canned_food_tray_arrangement}"
START_BUNDLE="${2:-skills/compiled/${TASK}_v0}"
OUT_PREFIX="${3:-skills/compiled/${TASK}_pop}"
EPOCHS="${4:-2}"
K_CANDS="${5:-3}"
TOTAL_GPUS="${6:-6}"
PRIOR_ROLLOUT="${7:-}"
DEV_PROFILE="${AGENTIC_DEV_PROFILE:-full}"
TARGET_SR="${AGENTIC_TARGET_SR:-}"
export AGENTIC_PERCEPTION_MODE="${AGENTIC_PERCEPTION_MODE:-sam3_multiview}"
export AGENTIC_TACTILE_MODE="${AGENTIC_TACTILE_MODE:-unfiltered_net}"
export AGENTIC_GENERALIZATION_SPLIT="${AGENTIC_GENERALIZATION_SPLIT:-seen}"

ROOT="/mnt/hwdata/zly/agentic_hand"
PY="/mnt/hwdata/zly/miniconda3/bin/python"
cd "$ROOT"

if [[ ! -d "$START_BUNDLE" ]]; then
    echo "ERROR: Starting bundle not found: $START_BUNDLE" >&2
    exit 1
fi
if [[ -z "${OPENAI_API_KEY:-}" ]]; then
    read -rsp "Enter OPENAI_API_KEY (used for ${EPOCHS} epochs x K=${K_CANDS} candidates on ${TOTAL_GPUS} GPUs): " OPENAI_API_KEY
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

# Fast 2-second API key preflight check BEFORE proposing or launching sim servers
"$PY" - "$ROOT/configs/default_config.json" <<'PYEOF'
import json, os, sys, urllib.error, urllib.request
cfg = json.load(open(sys.argv[1]))["llm"]
key = os.environ["OPENAI_API_KEY"]
masked = (key[:6] + "..." + key[-4:]) if len(key) >= 12 else ("*" * len(key))
base = (cfg.get("base_url") or os.environ.get(cfg.get("base_url_env", "OPENAI_BASE_URL"), "") or "https://api.openai.com/v1").rstrip("/")
print(f"[preflight] Checking API key ({masked}, len={len(key)}) against {base} (model={cfg.get('model')}, wire_api={cfg.get('wire_api')}, effort={cfg.get('reasoning_effort')})...", flush=True)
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
LEDGER_FILE="${OUT_PREFIX}_ledger.json"
LAST_ROLLOUT_ROOT="$PRIOR_ROLLOUT"

echo "========================================================================"
echo "[POPULATION EVO] task=$TASK | start=$CUR_BUNDLE | epochs=$EPOCHS | K=$K_CANDS | GPUs=$TOTAL_GPUS"
echo "  ledger=$LEDGER_FILE | seed_rollouts=${LAST_ROLLOUT_ROOT:-none}"
echo "========================================================================"

for ((ep=1; ep<=EPOCHS; ep++)); do
    CUR_VER="$("$PY" -c 'import json,sys; p=sys.argv[1]; print(json.load(open(p)).get("version","v0"))' "$CUR_BUNDLE/manifest.json" 2>/dev/null || echo "v$((ep - 1))")"
    NEXT_VER="$("$PY" -c 'import sys; s=sys.argv[1].strip().lower(); print(f"v{int(s[1:])+1}" if s.startswith("v") and s[1:].isdigit() else "v1")' "$CUR_VER")"
    CAND_DIR="${OUT_PREFIX}_pop_${CUR_VER}_to_${NEXT_VER}_cands"
    ROLLOUT_ROOT="$ROOT/outputs/$TASK/pop-ep0-${DEV_PROFILE}-k${K_CANDS}-g${TOTAL_GPUS}-${PREFIX_BASE}-${CUR_VER}-to-${NEXT_VER}"
    NEXT_BUNDLE="${OUT_PREFIX}_${NEXT_VER}"
    DEV_OFFSET="$("$PY" -c 'import sys; s=sys.argv[1].strip().lower(); ep=int(sys.argv[2]); print(int(s[1:])*10 if s.startswith("v") and s[1:].isdigit() else (ep-1)*10)' "$CUR_VER" "$ep")"

    if [[ -f "$NEXT_BUNDLE/manifest.json" ]]; then
        echo "------------------------------------------------------------------------"
        echo "[Epoch $ep/$EPOCHS] Skipping $CUR_VER -> $NEXT_VER ($NEXT_BUNDLE/manifest.json already exists)"
        echo "------------------------------------------------------------------------"
        CUR_BUNDLE="$NEXT_BUNDLE"
        LAST_ROLLOUT_ROOT="$ROLLOUT_ROOT"
        continue
    fi

    EVO_EXTRA=()
    if [[ -n "${AGENTIC_MODEL:-}" ]]; then
        EVO_EXTRA+=(--model "$AGENTIC_MODEL")
    fi
    if [[ "${AGENTIC_NO_OPAQUE_ORACLE:-0}" == "1" ]]; then
        EVO_EXTRA+=(--no-opaque-oracle)
    fi

    if [[ -f "$CAND_DIR/population_plan.json" ]]; then
        echo "------------------------------------------------------------------------"
        echo "[Epoch $ep/$EPOCHS | Step 1/3] Reusing existing K=$K_CANDS candidates in $CAND_DIR"
        echo "------------------------------------------------------------------------"
    else
        echo "------------------------------------------------------------------------"
        echo "[Epoch $ep/$EPOCHS | Step 1/3] Proposing K=$K_CANDS visuo-tactile diverse candidates -> $CAND_DIR"
        echo "------------------------------------------------------------------------"
        PRIOR_ARGS=()
        if [[ -n "$LAST_ROLLOUT_ROOT" && -d "$LAST_ROLLOUT_ROOT" ]]; then
            PRIOR_ARGS+=(--rollouts "$LAST_ROLLOUT_ROOT")
        fi
        "$PY" "$ROOT/scripts/evolve_role_skills.py" \
            --task "$TASK" \
            --parent-bundle "$CUR_BUNDLE" \
            --propose-population "$K_CANDS" \
            --out "$CAND_DIR" \
            --ledger "$LEDGER_FILE" \
            "${PRIOR_ARGS[@]}" \
            "${EVO_EXTRA[@]}"
    fi

    echo "------------------------------------------------------------------------"
    echo "[Epoch $ep/$EPOCHS | Step 2/3] Running all K=$K_CANDS candidates in parallel across $TOTAL_GPUS GPUs (profile=$DEV_PROFILE, split=$AGENTIC_GENERALIZATION_SPLIT, paired seed offset=$DEV_OFFSET)..."
    echo "------------------------------------------------------------------------"
    AGENTIC_DEV_SEED_OFFSET="$DEV_OFFSET" \
        bash "$ROOT/scripts/run_dev_ep0_population.sh" "$TASK" "$CAND_DIR" "$ROLLOUT_ROOT" "$TOTAL_GPUS" "$DEV_PROFILE"

    echo "------------------------------------------------------------------------"
    echo "[Epoch $ep/$EPOCHS | Step 3/3] Surrogate Verify + Elitist Promotion/Rollback -> $NEXT_BUNDLE"
    echo "------------------------------------------------------------------------"
    mapfile -t CAND_PAIRS < <("$PY" - "$CAND_DIR" "$ROLLOUT_ROOT" <<'EOF'
import json, sys
from pathlib import Path
plan = json.loads((Path(sys.argv[1]) / "population_plan.json").read_text(encoding="utf-8"))
rroot = Path(sys.argv[2])
for c in plan["candidates"]:
    cid = c["candidate_id"]
    print(f"{cid}={rroot / cid}")
EOF
    )
    "$PY" "$ROOT/scripts/evolve_role_skills.py" \
        --task "$TASK" \
        --select-population "$CAND_DIR" \
        --candidate-rollouts "${CAND_PAIRS[@]}" \
        --out "$NEXT_BUNDLE" \
        --ledger "$LEDGER_FILE" \
        "${EVO_EXTRA[@]}"

    CUR_BUNDLE="$NEXT_BUNDLE"
    LAST_ROLLOUT_ROOT="$ROLLOUT_ROOT"

    if [[ -n "$TARGET_SR" ]]; then
        STOP_NOW="$("$PY" - "$NEXT_BUNDLE/population_selection_report.json" "$TARGET_SR" <<'EOF'
import json, sys
from pathlib import Path
rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
target = float(sys.argv[2])
lb = rep.get("leaderboard") or []
tot_n = sum(int(r.get("n_rollouts") or 0) for r in lb)
tot_ok = sum(round(float(r.get("opaque_success_rate") or 0.0) * int(r.get("n_rollouts") or 0)) for r in lb)
overall_sr = tot_ok / max(1, tot_n)
win_cid = rep.get("selected_candidate")
win_row = next((r for r in lb if r.get("candidate_id") == win_cid), lb[0] if lb else {})
win_sr = float(win_row.get("opaque_success_rate") or 0.0)
print(f"[Epoch check] overall_8gpu_sr={tot_ok}/{tot_n} ({overall_sr*100:.1f}%) | winner({win_cid})_sr={win_sr*100:.1f}% | target={target*100:.0f}%", file=sys.stderr)
print("1" if overall_sr >= target else "0")
EOF
        )"
        if [[ "$STOP_NOW" == "1" ]]; then
            echo "========================================================================"
            echo "[TARGET REACHED] 8-GPU overall success rate >= ${TARGET_SR}! Stopping early at $CUR_BUNDLE."
            echo "========================================================================"
            break
        fi
    fi
done

echo "========================================================================"
echo "[POPULATION EVO COMPLETE] Final evolved elite bundle ready for held-out ep1+ eval:"
echo "  $CUR_BUNDLE"
echo "  Ledger: $LEDGER_FILE"
echo "========================================================================"
