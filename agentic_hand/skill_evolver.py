"""Role-Factorized Training-Free GRPO + Informationally Isolated Physical Surrogate Verifier (Cut 2).

Evolves anatomically factorized private skills (`planner_skill.md`, `thumb_skill.md`, `four_finger_skill.md`)
and VeriCUA-style observable `physical_rubric.json` across a group of G parallel physical rollouts (e.g., G=4 on ep0)
with ZERO model weight updates and ZERO privileged sub-stage evaluator leakage.

Core pillars unified cleanly:
  1. Informationally Isolated Physical Surrogate Verifier (CoEvoSkills + VeriCUA):
     - Evaluates each rollout strictly from observable multi-modal evidence (RGB keyframes, raw 3D bounding boxes,
       articulation `qpos`, tactile forces, action outcomes) against `physical_rubric.json`.
     - NEVER sees privileged sub-stage oracle fields (`status` / `final_metrics`) or even the terminal pass/fail bit
       during verification.
     - Verifier Test Escalation: ONLY when `surrogate_pass == True` while the opaque black-box terminal outcome is
       `0` (False Positive), an isolated Rubric Escalator inspects observable final evidence and adds/tightens a
       missing observable `hard` check in `physical_rubric.json`.
  2. Role-Factorized Training-Free GRPO (arXiv:2510.08191 -> Multi-Agent Dexterous Hand):
     - Ranks the G rollouts into Better/Winner group (G+) vs Worse/Loser group (G-) using opaque outcome +
       surrogate attested progress + efficiency.
     - Computes 3 DISJOINT Group Relative Semantic Advantages:
         * Planner Advantage A_text^(P)     — macro phase order, arm choice, clearances, release geometry
         * Thumb Advantage A_text^(T)       — private 3-phalange tactile + THJ5 opposition/depth/yaw/anti-tilt
         * Four-Finger Advantage A_text^(4F)— private 12-phalange tactile + I/M/R/L roles, J4 spread, preload
     - Applies structured `Add / Modify / Merge / Delete` skill refinements to produce an immutable next-version
       RoleSkillBundle (`v0 -> v1 -> v2`), keeping skills concise and non-bloated.
  3. Visual-Occlusion -> Tactile-Attested Hypothesis Resolution:
     - Feeds open `[OCCLUDED · HYPOTHESIS]` items from `physical_rubric.json["tactile_verification_queue"]`
       into Thumb & Four-Finger evolution so real private tactile rollouts explicitly upgrade visually occluded
       contact hypotheses into `[TACTILE-ATTESTED]` rules!
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .l1_contract import (
    FOUR_FINGER_PARAM_KEYS,
    PLANNER_PARAM_KEYS,
    THUMB_PARAM_KEYS,
    extract_l1_source_excerpts_for_anomalies,
    render_l1_contract,
)
from .llm_client import VLMClient, format_usage_brief, summarize_usage
from .sdk_spec import FOUR_FINGER_NAMES
from .skill_manager import RoleSkillBundle, load_role_skill_bundle
from .video_skill_compiler import UNIVERSAL_SDK_CONTRACT
from .visuo_tactile_diagnostics import (
    build_role_hotspot_diagnostics,
    detect_step_observable_disturbances,
)


def _run_vlm_batch(
    tasks: list[tuple[str, Callable[[], Any]]],
    vlm: Any,
    *,
    max_workers: int = 8,
    force_parallel: bool = False,
) -> dict[str, Any]:
    """Run independent offline VLM calls concurrently via ThreadPoolExecutor.

    Automatically stays sequential for deterministic mock VLMs unless `force_parallel=True`,
    while executing real network VLM calls in parallel with zero change to prompts or reasoning.
    """
    if not tasks:
        return {}
    is_mock = str(getattr(vlm, "model", "")).lower().startswith("mock")
    workers = min(max(1, int(max_workers)), len(tasks))
    if (is_mock and not force_parallel) or workers <= 1:
        return {k: fn() for k, fn in tasks}
    results: dict[str, Any] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [(k, pool.submit(fn)) for k, fn in tasks]
        for k, fut in futs:
            results[k] = fut.result()
    return results


# ---------------------------------------------------------------------------
# 1. Firewall-Sanitized Observable Rollout Loader (ZERO Sub-Stage Oracle Leak)
# ---------------------------------------------------------------------------


@dataclass
class SanitizedRollout:
    """Strictly sanitized rollout representation with ALL privileged sub-stage fields stripped."""

    rollout_id: str
    trial_dir: Path
    opaque_success: bool | None  # Black-box terminal 0/1 ONLY; NEVER passed to Surrogate Verifier!
    rounds: int
    verify_rejections: int
    termination: str
    observable_rounds: list[dict[str, Any]]
    keyframe_pngs: list[bytes] = field(default_factory=list)
    keyframe_labels: list[str] = field(default_factory=list)
    final_status_summary: str = ""


def _strip_privileged_info(info: Any) -> dict[str, Any]:
    """Keep strictly observable physical/kinematic/tactile execution fields; drop any privileged status."""
    if not isinstance(info, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in info.items():
        kl = str(k).lower()
        if kl in ("status", "final_metrics") or "official" in kl or "oracle" in kl:
            continue
        out[k] = v
    return out


def _select_rollout_keyframes(trial_dir: Path, max_images: int = 3) -> tuple[list[bytes], list[str]]:
    """Select initial, middle, and TRUE post-final-action terminal RGB keyframes from a rollout directory."""
    imgs = sorted(trial_dir.glob("round_*_planner.png"))
    if imgs:
        final_p = trial_dir / "final_planner.png"
        if final_p.is_file():
            imgs.append(final_p)
    else:
        imgs = sorted(trial_dir.glob("round_*_view0.png"))
        final_v = trial_dir / "final_view0.png"
        if final_v.is_file():
            imgs.append(final_v)
    if not imgs:
        for fallback_name in ("final_planner.png", "final_view0.png"):
            fp = trial_dir / fallback_name
            if fp.is_file():
                imgs = [fp]
                break
    if not imgs:
        return [], []
    if len(imgs) <= max_images:
        chosen = imgs
    else:
        idxs = sorted({0, len(imgs) // 2, len(imgs) - 1})
        chosen = [imgs[i] for i in idxs[:max_images]]
        if imgs[-1] not in chosen:
            chosen[-1] = imgs[-1]
    pngs: list[bytes] = []
    labels: list[str] = []
    for p in chosen:
        try:
            pngs.append(p.read_bytes())
            labels.append(p.name)
        except OSError:
            pass
    return pngs, labels


_HELD_OUT_DIR_RE = re.compile(
    r"(8gpu-official|official-(?:spat|vis|full|none)|(?:^|[-_])ep0*[1-9]\d*(?:[-_]|$))",
    flags=re.IGNORECASE,
)


def validate_dev_only_rollouts(
    trial_dirs: list[Path],
    *,
    allow_non_dev: bool = False,
) -> dict[str, Any]:
    """Hard anti-leakage guardrail ensuring skill evolution ONLY consumes `dev` rollouts.

    Permits `dev` rollouts (`eval_split='dev'` / `dev-ep0-*` / `pop-ep0-*`, including `full+seen`)
    and strictly rejects held-out `test` split rollouts, `unseen` split snapshots,
    `8gpu-official-*` evaluation batches, and any `ep1+` episodes unless `allow_non_dev=True`.
    """
    violations: list[str] = []
    source_batches: set[str] = set()
    for td in trial_dirs:
        td_res = Path(td).expanduser().resolve()
        ancestors = [td_res.name, td_res.parent.name, td_res.parent.parent.name, td_res.parent.parent.parent.name]
        batch_label = td_res.parent.parent.name if td_res.parent.name.startswith("gpu") else td_res.parent.name
        source_batches.add(batch_label)
        has_dev_prefix = any(
            a.lower().startswith(("dev-ep0", "pop-ep0")) for a in ancestors
        )

        eval_split = ""
        for cand_dir in (td_res, td_res.parent, td_res.parent.parent):
            snap_p = cand_dir / "config_snapshot.json"
            if snap_p.is_file():
                try:
                    snap = json.loads(snap_p.read_text(encoding="utf-8"))
                except Exception:
                    snap = {}
                if isinstance(snap, dict):
                    es = str(snap.get("eval_split") or "").strip().lower()
                    if es:
                        eval_split = es
                    if es == "test":
                        violations.append(f"{td_res}: config_snapshot.json marks eval_split='test' (held-out test rollout)")
                    gen_split = str(
                        snap.get("generalization_split")
                        or (snap.get("config") or {}).get("_generalization_split")
                        or ""
                    ).strip().lower()
                    if gen_split == "unseen":
                        violations.append(f"{td_res}: config_snapshot.json marks generalization_split='unseen' (held-out test split)")
                    prof = str(
                        snap.get("generalization_profile")
                        or (snap.get("config") or {}).get("_generalization_profile")
                        or ""
                    ).strip().lower()
                    if prof in ("spat", "vis", "full", "cov_only", "inv_only", "inv_cov") and eval_split != "dev" and not has_dev_prefix:
                        violations.append(f"{td_res}: non-dev generalization_profile={prof!r} in config_snapshot.json")
                break

        for aname in ancestors:
            if _HELD_OUT_DIR_RE.search(aname):
                violations.append(f"{td_res}: ancestor directory `{aname}` matches held-out/non-ep0 pattern")
                break

        if "outputs" in td_res.parts:
            if eval_split != "dev" and not has_dev_prefix:
                violations.append(
                    f"{td_res}: rollout under `outputs/` lacks `eval_split='dev'` or `dev-ep0`/`pop-ep0` batch prefix"
                )

    if violations and not allow_non_dev:
        uniq = list(dict.fromkeys(violations))
        raise ValueError(
            "DEV-ONLY ANTI-LEAKAGE GUARD: Skill evolution strictly forbids held-out / non-ep0 rollouts!\n  - "
            + "\n  - ".join(uniq[:12])
            + ("\n  (Pass --allow-non-dev-debug ONLY for controlled local debugging.)" if len(uniq) <= 12 else f"\n  ... (+{len(uniq)-12} more)")
        )
    return {
        "dev_only_verified": len(violations) == 0,
        "allow_non_dev_override": bool(allow_non_dev),
        "checked_trials": len(trial_dirs),
        "source_batches": sorted(source_batches),
    }


def discover_trial_dirs(paths: list[str | Path]) -> list[Path]:
    """Find all `trial_XXX` rollout directories under the supplied paths (batch dirs or direct trial dirs)."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in paths:
        p = Path(raw).expanduser().resolve()
        if not p.exists():
            continue
        if (p / "trace.json").is_file():
            if p not in seen:
                seen.add(p)
                found.append(p)
            continue
        for tr in sorted(p.rglob("trace.json")):
            td = tr.parent.resolve()
            if td not in seen:
                seen.add(td)
                found.append(td)
    return found


def load_sanitized_rollout(
    trial_dir: str | Path,
    *,
    rollout_id: str | None = None,
    use_opaque_oracle: bool = True,
    max_keyframes: int = 3,
) -> SanitizedRollout:
    """Load ONE rollout with a hard firewall stripping privileged sub-stage oracle fields."""
    td = Path(trial_dir).expanduser().resolve()
    rid = rollout_id or f"{td.parent.name}/{td.name}"

    res_path = td / "result.json"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {}
    # Extract ONLY the single opaque terminal 0/1 success bit (never final_metrics!)
    opaque_succ: bool | None = None
    if use_opaque_oracle and "success" in res:
        opaque_succ = bool(res["success"])
    verify_rej = int(res.get("verify_rejections") or 0)
    term_raw = str(res.get("termination") or "unknown")
    # Never leak "official_success" label into termination string seen by surrogate verifier
    termination = "terminated_early" if "official" in term_raw.lower() else term_raw

    # Index observable `status_summary` per round + true post-final-action `final_state` from trace.jsonl
    obs_summary_by_round: dict[int, str] = {}
    verify_by_round: dict[int, dict[str, Any]] = {}
    final_status_summary = ""
    jl_path = td / "trace.jsonl"
    if jl_path.is_file():
        for line in jl_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if rec.get("kind") == "negotiation":
                r_num = int(rec.get("round") or 0)
                if r_num > 0 and rec.get("status_summary"):
                    obs_summary_by_round[r_num] = str(rec["status_summary"])
                if r_num > 0 and isinstance(rec.get("verify"), dict):
                    verify_by_round[r_num] = dict(rec["verify"])
            elif rec.get("kind") == "final_state" and rec.get("status_summary"):
                final_status_summary = str(rec["status_summary"])

    trace_path = td / "trace.json"
    raw_trace = json.loads(trace_path.read_text(encoding="utf-8")) if trace_path.is_file() else []
    obs_rounds: list[dict[str, Any]] = []
    for entry in raw_trace:
        if not isinstance(entry, dict):
            continue
        r_num = int(entry.get("round") or len(obs_rounds) + 1)
        # HARD FIREWALL: explicitly omit `status` (privileged sub-stage oracle)!
        obs_rounds.append({
            "round": r_num,
            "stage": str(entry.get("stage") or ""),
            "arm": str(entry.get("arm") or ""),
            "action": str(entry.get("action") or ""),
            "object_id": str(entry.get("object_id") or ""),
            "skill_chain": str(entry.get("skill_chain") or ""),
            "args": dict(entry.get("args") or {}),
            "right_forces": dict(entry.get("right_forces") or {}),
            "left_forces": dict(entry.get("left_forces") or {}),
            "right_phalanges": dict(entry.get("right_phalanges") or {}) if isinstance(entry.get("right_phalanges"), dict) else {},
            "left_phalanges": dict(entry.get("left_phalanges") or {}) if isinstance(entry.get("left_phalanges"), dict) else {},
            "negotiation": dict(entry.get("negotiation") or {}),
            "info": _strip_privileged_info(entry.get("info")),
            "status_summary": obs_summary_by_round.get(r_num, ""),
            "verify": verify_by_round.get(r_num, {}),
        })

    kf_pngs, kf_labels = _select_rollout_keyframes(td, max_images=max_keyframes)
    return SanitizedRollout(
        rollout_id=rid,
        trial_dir=td,
        opaque_success=opaque_succ,
        rounds=len(obs_rounds),
        verify_rejections=verify_rej,
        termination=termination,
        observable_rounds=obs_rounds,
        keyframe_pngs=kf_pngs,
        keyframe_labels=kf_labels,
        final_status_summary=final_status_summary,
    )


# ---------------------------------------------------------------------------
# 2. Role-Factorized Trajectory Formatters (Strict Information Partitioning)
# ---------------------------------------------------------------------------


def format_verifier_digest(rollout: SanitizedRollout) -> str:
    """Observable-only digest for the informationally isolated Physical Surrogate Verifier.

    Contains ZERO `opaque_success`, ZERO sub-stage oracle booleans, and ZERO generator CoT!
    """
    lines = [
        f"Rollout ID: {rollout.rollout_id} | Executed rounds: {rollout.rounds} | Verify rejections: {rollout.verify_rejections}",
        f"Attached observable keyframes: {rollout.keyframe_labels}",
        "",
        "【Chronological Observable Action & Physical Outcome Trace】",
    ]
    for rd in rollout.observable_rounds:
        info = rd["info"]
        arm = rd["arm"]
        forces = rd["left_forces"] if arm == "left" else rd["right_forces"]
        obs_bits: list[str] = []
        if info.get("verify_rejected"):
            obs_bits.append(f"VERIFY_REJECTED({info.get('feedback', '')})")
        if info.get("door_result"):
            dr = info["door_result"]
            obs_bits.append(f"door_joint_rad={dr.get('door_joint_rad')}")
        if info.get("z_lifted_cm") is not None:
            obs_bits.append(f"lift={info['z_lifted_cm']}cm held_ok={info.get('held_ok')} full_contact={info.get('full_contact')}")
        if info.get("ik_desc_err_cm") is not None:
            obs_bits.append(f"ik_desc_err={info['ik_desc_err_cm']}cm")
        if info.get("ik_max_err_cm") is not None:
            obs_bits.append(f"ik_max_err={info['ik_max_err_cm']}cm")
        if info.get("tilt_after"):
            obs_bits.append(str(info["tilt_after"]).split(" |")[0])
        if info.get("obstruction_suspected"):
            obs_bits.append(f"OBSTRUCTION(obj_delta={info.get('obj_delta_cm')}cm, ik_err={info.get('ik_err_cm')}cm)")
        if info.get("ik_unreachable") or info.get("released") is False:
            obs_bits.append(
                f"PLACE_IK_UNREACHABLE(released=False, final_xy_err={info.get('final_xy_err_cm')}cm, actual_hand_xy={info.get('actual_hand_xy_cm')}cm)"
            )
        if info.get("target_xy_cm"):
            obs_bits.append(
                f"placed_xy={info['target_xy_cm']}cm obj_after={info.get('object_after_cm')}cm"
                + (f" xy_drift={info['target_vs_actual_xy_cm']}cm" if info.get("target_vs_actual_xy_cm") else "")
            )
        if info.get("grasp_lost"):
            obs_bits.append("GRASP_LOST")
        lines.append(
            f"  R{rd['round']:02d} [{rd['stage']}] {arm}:{rd['action']}({rd['object_id']}) "
            f"-> {'; '.join(obs_bits) if obs_bits else 'ok'} | forces({arm})={forces}"
        )

    # Append raw observable 3D scene/qpos/tactile snapshot from initial round and true post-action terminal state
    summaries = [(rd["round"], rd["status_summary"]) for rd in rollout.observable_rounds if rd.get("status_summary")]
    if summaries:
        lines.append("")
        lines.append(f"【Initial Observable Sensor Snapshot (Round {summaries[0][0]})】")
        lines.append(summaries[0][1][:1400])
    if rollout.final_status_summary:
        lines.append("")
        lines.append(f"【Final Post-Action Observable Sensor Snapshot (after Round {rollout.rounds})】")
        lines.append(rollout.final_status_summary[:2000])
    elif len(summaries) > 1:
        lines.append("")
        lines.append(f"【Latest Pre-Action Observable Sensor Snapshot (Round {summaries[-1][0]})】")
        lines.append(summaries[-1][1][:1800])
    return "\n".join(lines)


def format_planner_trajectory_view(
    rollout: SanitizedRollout,
    verdict: dict[str, Any],
) -> str:
    """Macro trajectory view strictly scoped to Planner's decision space."""
    n_retract = sum(1 for rd in rollout.observable_rounds if rd.get("action") == "retract_arm")
    n_move = sum(1 for rd in rollout.observable_rounds if rd.get("action") == "move_held")
    n_noop_move = sum(
        1
        for rd in rollout.observable_rounds
        if rd.get("action") == "move_held"
        and (rd.get("info") or {}).get("obj_delta_cm") == [0.0, 0.0, 0.0]
    )
    n_reor = sum(1 for rd in rollout.observable_rounds if rd.get("action") == "reorient_held")
    lines = [
        f"=== Rollout `{rollout.rollout_id}` | rounds={rollout.rounds} | verify_rej={rollout.verify_rejections} "
        f"| surrogate_progress={verdict.get('progress_score', 0.0):.2f} | failure_phase={verdict.get('dominant_failure_phase', 'none')} ===",
        f"Step-Budget Audit: retract_arm={n_retract}, move_held={n_move} (zero_delta={n_noop_move}), reorient_held={n_reor}",
        f"Surrogate Diagnosis: {verdict.get('dominant_failure_diagnosis', '')}",
    ]
    obs_rounds = rollout.observable_rounds
    for r_idx, rd in enumerate(obs_rounds):
        args = rd["args"]
        info = rd["info"]
        spatial = {
            k: args[k]
            for k in (
                "affordance",
                "target_container_id",
                "move_mode",
                "dx_cm",
                "dy_cm",
                "dz_cm",
                "target_x_cm",
                "target_y_cm",
                "target_z_cm",
                "arc_radius_cm",
                "sweep_start_deg",
                "sweep_end_deg",
                "contact_z_offset_cm",
            )
            if args.get(k) is not None
        }
        param_str = str(spatial) if spatial else "SDK_DEFAULTS"
        outcome: list[str] = []
        if info.get("verify_rejected"):
            outcome.append(f"REJECTED:{info.get('feedback')}")
        for k in (
            "held_ok",
            "z_lifted_cm",
            "ik_desc_err_cm",
            "ik_max_err_cm",
            "ik_err_cm",
            "final_ik_err_cm",
            "final_xy_err_cm",
            "actual_hand_xy_cm",
            "released",
            "ik_unreachable",
            "obj_delta_cm",
            "obstruction_suspected",
            "grasp_lost",
            "place_z_cm",
            "object_after_cm",
            "target_vs_actual_xy_cm",
            "joint_limit_near",
            "abort_reason",
        ):
            if info.get(k) is not None:
                outcome.append(f"{k}={info[k]}")
        clamped_p = {
            k: v for k, v in (info.get("clamped_params") or {}).items()
            if k in PLANNER_PARAM_KEYS
        } if isinstance(info.get("clamped_params"), dict) else {}
        if clamped_p:
            outcome.append(f"clamped_params={clamped_p}")
        if info.get("door_result"):
            outcome.append(f"door_rad={info['door_result'].get('door_joint_rad')}")
        if info.get("tilt_after"):
            outcome.append(str(info["tilt_after"]).split(" |")[0])
        nxt_summary = (
            str(obs_rounds[r_idx + 1].get("status_summary") or "")
            if r_idx + 1 < len(obs_rounds)
            else str(rollout.final_status_summary or "")
        )
        for dist in detect_step_observable_disturbances(
            str(rd.get("status_summary") or ""),
            nxt_summary,
            target_oid=str(rd.get("object_id") or ""),
            action=str(rd.get("action") or ""),
        ):
            if dist["kind"] == "collateral_disturbed":
                t_info = (
                    f", tilt {dist['tilt_before']}->{dist['tilt_after']}deg"
                    if dist.get("tilt_after") is not None
                    else ""
                )
                outcome.append(f"COLLATERAL_DISTURBED({dist['object_id']}: dxy={dist['dxy_cm']}cm{t_info})")
            elif dist["kind"] == "post_release_toppled":
                outcome.append(f"POST_RELEASE_TOPPLED({dist['object_id']}: tilt={dist['tilt_after']}deg)")
        lines.append(
            f"  R{rd['round']:02d} [{rd['stage']}] {rd['arm']}:{rd['action']}({rd['object_id']}) "
            f"gen={args.get('general_skill')} params={param_str} => {', '.join(outcome)}"
        )
    return "\n".join(lines)


def format_thumb_trajectory_view(
    rollout: SanitizedRollout,
    verdict: dict[str, Any],
) -> str:
    """PRIVATE Thumb-only trajectory view (Thumb control params + Thumb tactile ONLY — zero 4F private forces!)."""
    lines = [
        f"=== Rollout `{rollout.rollout_id}` | surrogate_progress={verdict.get('progress_score', 0.0):.2f} "
        f"| failure_phase={verdict.get('dominant_failure_phase', 'none')} ===",
        f"Surrogate Diagnosis: {verdict.get('dominant_failure_diagnosis', '')}",
    ]
    for rd in rollout.observable_rounds:
        arm = rd["arm"]
        neg = rd.get("negotiation") or {}
        th = neg.get("thumb") or {}
        fp = neg.get("fine_params") or {}
        info = rd["info"]
        # STRICT PRIVACY: extract ONLY thumb force (never index/middle/ring/little!)
        f_map = rd["left_forces"] if arm == "left" else rd["right_forces"]
        th_after = f_map.get("thumb")
        clos = info.get("forces_at_closure") or {}
        th_clos = clos.get("thumb") if isinstance(clos, dict) else None
        cp_list = neg.get("counter_proposals") or []
        cp_note = f" | 4F_counter={[c.get('status') for c in cp_list]}" if cp_list else ""
        th_params = (
            f"role={th.get('thumb_role')} opp={th.get('thumb_opposition_deg')}deg "
            f"F_th={th.get('clamp_force_n')}N depth={fp.get('grasp_depth_cm')}cm "
            f"rad={fp.get('radial_inward_cm')}cm rim={fp.get('rim_angle_deg')} "
            f"wrist=(p={fp.get('wrist_pitch_deg')},r={fp.get('wrist_roll_deg')})"
        )
        out_bits: list[str] = []
        if info.get("verify_rejected"):
            out_bits.append(f"REJECTED:{info.get('feedback')}")
        if th_clos is not None:
            out_bits.append(f"thumb_closure={th_clos}N")
        ps = info.get("probe_summary") if isinstance(info.get("probe_summary"), dict) else None
        if ps:
            pr = ps.get("probe_report") or {}
            th_pr = pr.get("thumb_force_n")
            out_bits.append(
                f"probe(thumb={th_pr}N verdict={ps.get('verdict')} retried={ps.get('retried')} rescue={ps.get('rescue_success')})"
            )
            rev = ps.get("revised_params")
            if ps.get("retried") and isinstance(rev, dict):
                # STRICT PRIVACY: expose ONLY thumb control keys + thumb retry probe force (ZERO 4F keys!)
                r_bits: list[str] = []
                for rk, lbl in (
                    ("thumb_opposition_deg", "opp"),
                    ("clamp_force_n", "F_th"),
                    ("grasp_depth_cm", "depth"),
                    ("radial_inward_cm", "rad"),
                    ("lateral_shift_cm", "lat"),
                    ("rim_angle_deg", "rim"),
                    ("wrist_pitch_deg", "pitch"),
                    ("wrist_roll_deg", "roll"),
                ):
                    if rev.get(rk) is not None:
                        r_bits.append(f"{lbl}={rev[rk]}")
                rpr = ps.get("retry_probe_report") if isinstance(ps.get("retry_probe_report"), dict) else {}
                if rpr.get("thumb_force_n") is not None:
                    r_bits.append(f"retry_probe_thumb={rpr['thumb_force_n']}N")
                if r_bits:
                    out_bits.append(f"RESCUE_EXECUTED_THUMB({', '.join(r_bits)})")
        if th_after is not None:
            out_bits.append(f"thumb_after={th_after}N")
        if info.get("z_lifted_cm") is not None:
            out_bits.append(f"lift={info['z_lifted_cm']}cm held={info.get('held_ok')}")
        if info.get("ik_desc_err_cm") is not None and float(info.get("ik_desc_err_cm") or 0.0) >= 2.0:
            out_bits.append(f"ik_desc_err={info['ik_desc_err_cm']}cm")
        if info.get("ik_unreachable") or info.get("released") is False:
            out_bits.append(
                f"PLACE_IK_UNREACHABLE(released=False, final_xy_err={info.get('final_xy_err_cm')}cm)"
            )
        if info.get("joint_limit_near"):
            out_bits.append(f"joint_limit_near={info['joint_limit_near']}")
        clamped_t = {
            k: v for k, v in (info.get("clamped_params") or {}).items()
            if k in THUMB_PARAM_KEYS
        } if isinstance(info.get("clamped_params"), dict) else {}
        if clamped_t:
            out_bits.append(f"clamped_thumb={clamped_t}")
        if info.get("tilt_before") or info.get("tilt_after"):
            tb = str(info.get("tilt_before") or "").split(" |")[0]
            ta = str(info.get("tilt_after") or "").split(" |")[0]
            out_bits.append(f"{tb}->{ta}" if tb else ta)
        if info.get("grasp_lost"):
            out_bits.append("GRASP_LOST")
        lines.append(
            f"  R{rd['round']:02d} [{rd['stage']}] {arm}:{rd['action']}({rd['object_id']}) "
            f"[{th_params}]{cp_note} => {', '.join(out_bits)}"
        )
    return "\n".join(lines)


def format_four_finger_trajectory_view(
    rollout: SanitizedRollout,
    verdict: dict[str, Any],
) -> str:
    """PRIVATE Four-Finger trajectory view (16-DOF controls + I/M/R/L private tactile ONLY — zero thumb private force!)."""
    lines = [
        f"=== Rollout `{rollout.rollout_id}` | surrogate_progress={verdict.get('progress_score', 0.0):.2f} "
        f"| failure_phase={verdict.get('dominant_failure_phase', 'none')} ===",
        f"Surrogate Diagnosis: {verdict.get('dominant_failure_diagnosis', '')}",
    ]
    for rd in rollout.observable_rounds:
        arm = rd["arm"]
        neg = rd.get("negotiation") or {}
        ff = neg.get("four_fingers") or {}
        fp = neg.get("fine_params") or {}
        info = rd["info"]
        # STRICT PRIVACY: extract ONLY index/middle/ring/little forces (NEVER thumb!)
        f_map = rd["left_forces"] if arm == "left" else rd["right_forces"]
        ff_after = {f: round(float(f_map.get(f, 0.0)), 2) for f in FOUR_FINGER_NAMES if f in f_map}
        clos = info.get("forces_at_closure") or {}
        ff_clos = (
            {f: round(float(clos.get(f, 0.0)), 2) for f in FOUR_FINGER_NAMES if f in clos}
            if isinstance(clos, dict)
            else {}
        )
        pfc = fp.get("per_finger_clamp_n") or {}
        ff_cmd_f = {f: pfc[f] for f in FOUR_FINGER_NAMES if f in pfc}
        ff_roles = {f: ff.get(f) for f in FOUR_FINGER_NAMES if ff.get(f)}
        rad_sum = round(ff_after.get("index", 0.0) + ff_after.get("middle", 0.0), 2)
        uln_sum = round(ff_after.get("ring", 0.0) + ff_after.get("little", 0.0), 2)
        ff_params = (
            f"roles={ff_roles} F_4f={ff_cmd_f} spread={fp.get('finger_spread_deg')}deg "
            f"preload={fp.get('preload_bump_deg')}deg hold+={fp.get('hold_tighten_deg')} "
            f"bal={ff.get('force_balance_status')} consensus={ff.get('consensus')}"
        )
        out_bits: list[str] = []
        if info.get("verify_rejected"):
            out_bits.append(f"REJECTED:{info.get('feedback')}")
        if ff_clos:
            out_bits.append(f"4F_closure={ff_clos}N")
        ps = info.get("probe_summary") if isinstance(info.get("probe_summary"), dict) else None
        if ps:
            pr = ps.get("probe_report") or {}
            ff_pr = pr.get("ff_forces_n") or {}
            out_bits.append(
                f"probe(4F={ff_pr}N verdict={ps.get('verdict')} retried={ps.get('retried')} rescue={ps.get('rescue_success')})"
            )
            rev = ps.get("revised_params")
            if ps.get("retried") and isinstance(rev, dict):
                # STRICT PRIVACY: expose ONLY 4F control keys + 4F retry probe forces (ZERO thumb keys/forces!)
                r_bits: list[str] = []
                if isinstance(rev.get("finger_roles"), dict):
                    rr = {f: rev["finger_roles"][f] for f in FOUR_FINGER_NAMES if f in rev["finger_roles"]}
                    if rr:
                        r_bits.append(f"roles={rr}")
                if isinstance(rev.get("per_finger_clamp_n"), dict):
                    rf = {f: rev["per_finger_clamp_n"][f] for f in FOUR_FINGER_NAMES if f in rev["per_finger_clamp_n"]}
                    if rf:
                        r_bits.append(f"F_4f={rf}")
                for rk, lbl in (
                    ("finger_spread_deg", "spread"),
                    ("preload_bump_deg", "preload"),
                    ("hold_tighten_deg", "hold+"),
                ):
                    if rev.get(rk) is not None:
                        r_bits.append(f"{lbl}={rev[rk]}")
                rpr = ps.get("retry_probe_report") if isinstance(ps.get("retry_probe_report"), dict) else {}
                if isinstance(rpr.get("ff_forces_n"), dict) and rpr["ff_forces_n"]:
                    r_bits.append(f"retry_probe_4F={rpr['ff_forces_n']}N")
                if r_bits:
                    out_bits.append(f"RESCUE_EXECUTED_4F({', '.join(r_bits)})")
        if ff_after:
            out_bits.append(f"4F_after={ff_after}N (I+M={rad_sum} vs R+L={uln_sum})")
        if info.get("engaged_opposing_fingers") is not None:
            out_bits.append(f"engaged_4F={info['engaged_opposing_fingers']}")
        if info.get("z_lifted_cm") is not None:
            out_bits.append(f"lift={info['z_lifted_cm']}cm held={info.get('held_ok')}")
        clamped_f = {
            k: v for k, v in (info.get("clamped_params") or {}).items()
            if k in FOUR_FINGER_PARAM_KEYS
        } if isinstance(info.get("clamped_params"), dict) else {}
        if clamped_f:
            out_bits.append(f"clamped_4F={clamped_f}")
        if info.get("obstruction_suspected"):
            out_bits.append("OBSTRUCTION")
        if info.get("grasp_lost"):
            out_bits.append("GRASP_LOST")
        lines.append(
            f"  R{rd['round']:02d} [{rd['stage']}] {arm}:{rd['action']}({rd['object_id']}) "
            f"[{ff_params}] => {', '.join(out_bits)}"
        )
    return "\n".join(lines)


def _extract_container_geometry_lines(rollout: SanitizedRollout) -> list[str]:
    """Extract observable `[CONTAINER]` geometry summary lines from the first status summary (task-agnostic)."""
    obs_rounds = rollout.observable_rounds
    src = str(obs_rounds[0].get("status_summary") or "") if obs_rounds else str(rollout.final_status_summary or "")
    out: list[str] = []
    for ln in src.splitlines():
        if "[CONTAINER]" in ln:
            out.append(ln.strip()[:180])
    return out[:3]


def format_joint_ctde_trajectory_view(
    rollout: SanitizedRollout,
    verdict: dict[str, Any],
) -> str:
    """OFFLINE-ONLY CTDE Centralized Trajectory View for Joint Cross-Role Credit Assignment.

    Combines Planner geometry/outcomes, Thumb 3-phalange telemetry/controls, and Four-Finger
    12-phalange telemetry/controls on a single chronological timeline, with explicit cross-step
    `[PRECEDING_GRASP ...]` attribution links on every placement round. Strictly offline dev-time
    only (never passed to online test-time execution agents, preserving 3-vs-12 runtime privacy).
    """
    lines = [
        f"=== Rollout `{rollout.rollout_id}` | opaque_success={rollout.opaque_success} "
        f"| surrogate_progress={verdict.get('progress_score', 0.0):.2f} "
        f"| rounds={rollout.rounds} | failure_phase={verdict.get('dominant_failure_phase', 'none')} ===",
        f"Surrogate Diagnosis: {verdict.get('dominant_failure_diagnosis', '')}",
    ]
    for cln in _extract_container_geometry_lines(rollout):
        lines.append(f"Container Geometry: {cln}")

    obs_rounds = rollout.observable_rounds
    # Track the most recent successful grasp telemetry per object for cross-step grasp->place attribution
    last_grasp_by_obj: dict[str, str] = {}

    for r_idx, rd in enumerate(obs_rounds):
        arm = rd["arm"]
        action = str(rd.get("action") or "")
        obj_id = str(rd.get("object_id") or "")
        args = rd.get("args") or {}
        info = rd.get("info") or {}
        neg = rd.get("negotiation") or {}
        th = neg.get("thumb") or {}
        ff = neg.get("four_fingers") or {}
        fp = neg.get("fine_params") or {}
        f_map = (rd.get("left_forces") if arm == "left" else rd.get("right_forces")) or {}

        # Compact Planner spatial args
        spatial = {
            k: args[k]
            for k in (
                "affordance",
                "target_container_id",
                "target_x_cm",
                "target_y_cm",
                "target_z_cm",
                "dx_cm",
                "dy_cm",
                "dz_cm",
            )
            if args.get(k) is not None
        }
        parts: list[str] = []
        if spatial:
            parts.append(f"plan={spatial}")

        # Compact Thumb + 4F control summary for grasp/reorient rounds
        if action in ("grasp_object", "reorient_held", "move_held"):
            th_s = (
                f"opp={th.get('thumb_opposition_deg')} F={th.get('clamp_force_n')} "
                f"d={fp.get('grasp_depth_cm')} rad={fp.get('radial_inward_cm')} rim={fp.get('rim_angle_deg')}"
            )
            pfc = fp.get("per_finger_clamp_n") or {}
            ff_cmd_f = {f[0].upper(): pfc[f] for f in FOUR_FINGER_NAMES if f in pfc}
            ff_roles = {f[0].upper(): str(ff.get(f) or "")[:1].upper() for f in FOUR_FINGER_NAMES if ff.get(f)}
            ff_s = f"roles={ff_roles} F={ff_cmd_f} spr={fp.get('finger_spread_deg')} pre={fp.get('preload_bump_deg')}"
            parts.append(f"TH[{th_s}]")
            parts.append(f"4F[{ff_s}]")

        # Joint observable outcomes
        out_bits: list[str] = []
        if info.get("verify_rejected"):
            out_bits.append(f"REJECTED:{info.get('feedback')}")
        for k in (
            "held_ok",
            "z_lifted_cm",
            "released",
            "ik_unreachable",
            "ik_desc_err_cm",
            "ik_max_err_cm",
            "final_ik_err_cm",
            "final_xy_err_cm",
            "place_z_cm",
            "actual_hand_xy_cm",
            "object_after_cm",
            "target_vs_actual_xy_cm",
            "joint_limit_near",
            "obstruction_suspected",
            "grasp_lost",
        ):
            if info.get(k) is not None:
                out_bits.append(f"{k}={info[k]}")

        if info.get("tilt_after"):
            out_bits.append(str(info["tilt_after"]).split(" |")[0])

        # Joint tactile forces (Thumb + 4F + engaged_4F) on grasp/probe steps
        th_after = round(float(f_map.get("thumb", 0.0)), 2) if "thumb" in f_map else None
        ff_after = {f[0].upper(): round(float(f_map.get(f, 0.0)), 2) for f in FOUR_FINGER_NAMES if f in f_map}
        eng_4f = info.get("engaged_opposing_fingers")
        if action == "grasp_object" or (th_after and th_after > 0.1) or any(v > 0.1 for v in ff_after.values()):
            tac_bits: list[str] = []
            if th_after is not None:
                tac_bits.append(f"th={th_after}N")
            if ff_after:
                tac_bits.append(f"4F={ff_after}N")
            if eng_4f is not None:
                tac_bits.append(f"engaged_4F={eng_4f}")
            if tac_bits:
                out_bits.append(f"tactile({', '.join(tac_bits)})")

        ps = info.get("probe_summary") if isinstance(info.get("probe_summary"), dict) else None
        if ps and ps.get("retried"):
            out_bits.append(f"touch_rescue(verdict={ps.get('verdict')}, ok={ps.get('rescue_success')})")

        # Observable cross-step disturbances (topple / collateral disturbance)
        nxt_summary = (
            str(obs_rounds[r_idx + 1].get("status_summary") or "")
            if r_idx + 1 < len(obs_rounds)
            else str(rollout.final_status_summary or "")
        )
        step_dists = detect_step_observable_disturbances(
            str(rd.get("status_summary") or ""),
            nxt_summary,
            target_oid=obj_id,
            action=action,
        )
        for dist in step_dists:
            if dist["kind"] == "collateral_disturbed":
                t_info = (
                    f", tilt {dist['tilt_before']}->{dist['tilt_after']}deg"
                    if dist.get("tilt_after") is not None
                    else ""
                )
                out_bits.append(f"COLLATERAL_DISTURBED({dist['object_id']}: dxy={dist['dxy_cm']}cm{t_info})")
            elif dist["kind"] == "post_release_toppled":
                out_bits.append(f"POST_RELEASE_TOPPLED({dist['object_id']}: tilt={dist['tilt_after']}deg)")

        # Record successful grasp snapshot for downstream place attribution
        if action == "grasp_object" and info.get("held_ok") is True and obj_id:
            g_tilt = str(info.get("tilt_after") or "tilt=?").split(" |")[0]
            last_grasp_by_obj[obj_id] = (
                f"R{rd['round']:02d}({g_tilt}, engaged_4F={eng_4f}, th={th_after}N, 4F={ff_after}N)"
            )
        elif action == "reorient_held" and obj_id:
            g_tilt = str(info.get("tilt_after") or "tilt=?").split(" |")[0]
            prev_g = last_grasp_by_obj.get(obj_id, "")
            last_grasp_by_obj[obj_id] = f"{prev_g} -> R{rd['round']:02d}_reoriented({g_tilt})".strip(" ->")
        elif action == "place_object" and obj_id in last_grasp_by_obj:
            out_bits.append(f"PRECEDING_GRASP[{last_grasp_by_obj[obj_id]}]")

        meta_s = " | ".join(parts)
        lines.append(
            f"  R{rd['round']:02d} [{rd['stage']}] {arm}:{action}({obj_id}) {meta_s} => {', '.join(out_bits)}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. Informationally Isolated Physical Surrogate Verifier & Escalator
# ---------------------------------------------------------------------------

SURROGATE_VERIFIER_SYSTEM_PROMPT = """You are an Informationally Isolated Physical Surrogate Verifier (VeriCUA + CoEvoSkills discipline) for dexterous robotic manipulation.

Your job is to audit ONE robot rollout against the observable `physical_rubric` checks using ONLY:
  1. Attached observable RGB keyframes (initial, midpoint, final)
  2. Observable 3D object bounding boxes, spans, tilts, articulation `qpos`, and tactile force telemetry
  3. Observable action outcomes (lift delta, IK error, obstruction warnings, placement coordinates)

STRICT EVIDENCE DISCIPLINE (VeriCUA):
- Distinguish ATTESTED physical evidence from ASSERTED agent intent!
- Mark a check `attested_pass` ONLY if the observable telemetry and/or RGB keyframes concretely prove the physical invariant holds.
- Mark `attested_fail` if observable evidence contradicts the requirement (e.g., object slipped/dropped, door qpos still open, object outside target bounds, tilt exceeded).
- Mark `unverified_abstain` if evidence is genuinely missing/ambiguous — NEVER rubber-stamp unverified claims as pass!
- **PHYSICAL INVARIANTS VS INCIDENTAL DEMO ORDER**: Distinguish true causal physical prerequisites (e.g., an articulated door must open before inserting an object inside, or a container must hold its contents before moving the loaded container) from incidental demonstration ordering among independent objects. NEVER mark a `hard` check `attested_fail` solely because independent objects were placed in a different order than the demonstration video (or because a rubric phrase incidentally says "the previously placed <item>" when that other item is placed later and all items end physically supported, upright, and undisturbed). Only fail an ordering check when the task instruction explicitly mandates that order OR a real physical violation occurred (e.g., colliding with or knocking over an already-placed object, or inserting into a closed cavity).
- Set `surrogate_pass=true` ONLY if EVERY `hard` check in the rubric is `attested_pass`."""

SURROGATE_VERIFIER_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_surrogate_verdict",
        "description": "Emit attested per-check verification results and progress score for one rollout.",
        "parameters": {
            "type": "object",
            "properties": {
                "check_results": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "check_id": {"type": "string"},
                            "severity": {"type": "string", "enum": ["hard", "soft"]},
                            "status": {
                                "type": "string",
                                "enum": ["attested_pass", "attested_fail", "unverified_abstain"],
                            },
                            "evidence": {
                                "type": "string",
                                "description": "Concrete numeric/visual evidence observed in the trace supporting this verdict.",
                            },
                        },
                        "required": ["check_id", "severity", "status", "evidence"],
                    },
                },
                "surrogate_pass": {
                    "type": "boolean",
                    "description": "True ONLY if every `hard` rubric check is `attested_pass`.",
                },
                "progress_score": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "Continuous attested task completion progress in [0.0, 1.0].",
                },
                "dominant_failure_phase": {
                    "type": "string",
                    "description": "First phase_id where the rollout failed or stalled (or 'none' if fully completed).",
                },
                "dominant_failure_diagnosis": {
                    "type": "string",
                    "description": "Concise physical root-cause diagnosis strictly grounded in observable evidence.",
                },
            },
            "required": [
                "check_results",
                "surrogate_pass",
                "progress_score",
                "dominant_failure_phase",
                "dominant_failure_diagnosis",
            ],
        },
    },
}


RUBRIC_ESCALATOR_SYSTEM_PROMPT = """You are the Surrogate Verifier Escalator (CoEvoSkills Verifier Escalation).

A rollout PASSED all current observable checks in `physical_rubric.json`, YET an opaque external black-box environment evaluator returned terminal outcome = 0 (FAIL).

Inspect the rollout's FINAL observable RGB keyframes and raw observable 3D bounding boxes / `qpos` / tactile telemetry to hypothesize what observable physical requirement is MISSING or TOO LOOSE in `physical_rubric.json` (for example: an object slightly overhanging a boundary, residual tilt, an articulated joint not fully closed, or an un-retracted hand still touching an object).

Emit strictly OBSERVABLE `hard` check additions or tightenings (grounded only in `vision`, `3d_bbox`, `articulation_qpos`, `tactile`, or `multi_modal`) — NEVER reference hidden benchmark internals."""

RUBRIC_ESCALATOR_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_rubric_escalation",
        "description": "Tighten or add observable Hard physical verification checks after a surrogate false positive.",
        "parameters": {
            "type": "object",
            "properties": {
                "missed_gap_hypothesis": {
                    "type": "string",
                    "description": "Observable physical gap explaining why the rollout passed the old rubric yet failed externally.",
                },
                "add_checks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "check_id": {"type": "string"},
                            "phase_id": {"type": "string"},
                            "severity": {"type": "string", "enum": ["hard", "soft"]},
                            "observable_modality": {
                                "type": "string",
                                "enum": ["vision", "3d_bbox", "articulation_qpos", "tactile", "multi_modal"],
                            },
                            "attested_condition": {"type": "string"},
                            "asserted_pitfall": {"type": "string"},
                        },
                        "required": [
                            "check_id",
                            "phase_id",
                            "severity",
                            "observable_modality",
                            "attested_condition",
                            "asserted_pitfall",
                        ],
                    },
                },
                "tighten_checks": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "check_id": {"type": "string"},
                            "new_attested_condition": {"type": "string"},
                            "new_asserted_pitfall": {"type": "string"},
                        },
                        "required": ["check_id", "new_attested_condition"],
                    },
                },
            },
            "required": ["missed_gap_hypothesis", "add_checks", "tighten_checks"],
        },
    },
}


# ---------------------------------------------------------------------------
# 4. Role-Factorized Training-Free GRPO Prompts & Tool Schemas
# ---------------------------------------------------------------------------

_TF_GRPO_EDIT_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_role_skill_evolution",
        "description": "Compute Role-Factorized Group Relative Semantic Advantage (Winner vs Loser rollouts) and emit refined private skill.",
        "parameters": {
            "type": "object",
            "properties": {
                "group_relative_semantic_advantage": {
                    "type": "string",
                    "description": (
                        "Training-Free GRPO semantic advantage A_text: crisp causal contrast explaining specifically "
                        "what decisions in this role's control space made Winner rollouts beat Loser rollouts."
                    ),
                },
                "edit_operations": {
                    "type": "array",
                    "description": "Structured Training-Free GRPO library edits (`add`, `modify`, `merge`, `delete`) applied to this role's private skill.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "op": {"type": "string", "enum": ["add", "modify", "merge", "delete"]},
                            "target_section": {"type": "string"},
                            "rationale": {"type": "string"},
                        },
                        "required": ["op", "target_section", "rationale"],
                    },
                },
                "resolved_occluded_hypotheses": {
                    "type": "array",
                    "description": "For Thumb / Four-Finger roles: any previously `[OCCLUDED · HYPOTHESIS]` entries now attested or refuted by real private tactile rollouts.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "phase_id": {"type": "string"},
                            "resolution": {
                                "type": "string",
                                "enum": ["tactile_attested", "tactile_refuted_and_updated", "still_unverified"],
                            },
                            "tactile_evidence": {"type": "string"},
                            "updated_rule": {"type": "string"},
                        },
                        "required": ["phase_id", "resolution", "tactile_evidence", "updated_rule"],
                    },
                },
                "section_grades": {
                    "type": "array",
                    "description": "Grade each consulted section of the parent skill (`useful`, `misleading`, `wrong`, `not_applicable`) strictly from observed success rates & visuo-tactile hotspot sheets.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "section": {"type": "string"},
                            "grade": {"type": "string", "enum": ["useful", "misleading", "wrong", "not_applicable"]},
                            "evidence": {"type": "string"},
                        },
                        "required": ["section", "grade", "evidence"],
                    },
                },
                "newly_eliminated_hypotheses": {
                    "type": "array",
                    "description": "Low-yield (<30% success) or refuted parameter bands in this role's control space to record in the Eliminated Ledger so future epochs do not repeat them.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string"},
                            "failed_band": {"type": "string"},
                            "empirical_rate": {"type": "string"},
                            "reason": {"type": "string"},
                        },
                        "required": ["target", "failed_band", "reason"],
                    },
                },
                "updated_skill_markdown": {
                    "type": "string",
                    "description": (
                        "Complete, clean, concise updated Markdown body for THIS role's private skill ONLY "
                        "(WITHOUT YAML `---` frontmatter; replace resolved `[OCCLUDED · HYPOTHESIS]` badges with `[TACTILE-ATTESTED]` where proven)."
                    ),
                },
            },
            "required": [
                "group_relative_semantic_advantage",
                "edit_operations",
                "resolved_occluded_hypotheses",
                "updated_skill_markdown",
            ],
        },
    },
}


def _role_grpo_system_prompt(role: str) -> str:
    if role == "planner":
        scope = (
            "You are evolving the **PLANNER AGENT'S PRIVATE SKILL** (`planner_skill.md`).\n"
            "SCOPE (strictly macro orchestration): phase order, arm choice & obstruction avoidance, minimal round-efficient universal action sequences, "
            "spatial clearance/release height/depth criteria relative to live observable object bounding boxes, and clear forward-advancement gates.\n"
            f"\n{render_l1_contract('planner', compact=False)}\n\n"
            "COLLISION-FREE PLACEMENT ORDER & DRIFT COMPENSATION (CRITICAL FOR MULTI-OBJECT PLACEMENT):\n"
            "- For independent items placed into an open container/tray/workspace, ALWAYS optimize placement order for **physical collision-free arm/wrist clearance and interior stability** — NEVER lock placement order to an incidental demonstration-video order or soft layout-fidelity check if that order causes `COLLATERAL_DISTURBED` wrist-sweep knockovers or squeezes later items onto unstable sloped rims!\n"
            "- Whenever `COLLATERAL_DISTURBED(...)` or `POST_RELEASE_TOPPLED(...)` occurs after placing a nearer/front/rim-adjacent item in front of an already-placed farther/rear item (e.g., because the approaching/retracting hand shifted by `hand_minus_held` sweeps across the rear occupant, or the rear occupant's systematic landing drift `target_vs_actual_xy_cm` crowds the front item onto a sloped rim), explicitly **place the nearer/front/rim-adjacent item FIRST with generous flat-interior clearance, then place the farther/rear item SECOND behind it** (or pick the order whose swept hand corridor stays clear) and bias targets to compensate for systematic `target_vs_actual_xy_cm` landing drift!\n"
            "- Never emit an ambiguous `place_object` with zero relative offset `(dx=0, dy=0)` onto an occupied container center, and never re-grasp an already upright, supported item inside the destination just for minor benign placement drift.\n\n"
            "DO NOT write low-level thumb THJ5 angles or individual 4-finger J4 spreads (those belong privately to the hand agents)."
        )
    elif role == "thumb":
        scope = (
            "You are evolving the **THUMB AGENT'S PRIVATE SKILL** (`thumb_skill.md`).\n"
            "SCOPE (strictly Thumb's control & 3-phalange private tactile space): thumb contact surface anchors, THJ5 opposition (`thumb_opposition_deg`), "
            "thumb normal clamp force (`clamp_force_n`), grasp depth (`grasp_depth_cm`), radial/lateral alignment, wrist yaw/rim azimuth (`rim_angle_deg`), "
            "and anti-tilt wrist pitch/roll (`wrist_pitch_deg`, `wrist_roll_deg`).\n"
            f"\n{render_l1_contract('thumb', compact=False)}\n\n"
            "OCCLUSION -> TACTILE-ATTESTED RESOLUTION: Inspect any `[OCCLUDED · HYPOTHESIS]` items in the current thumb skill against real thumb closure/lift tactile "
            "traces. Wherever physical rollouts confirm or refute a hypothesis, upgrade its badge to `[TACTILE-ATTESTED]` with concrete operating bands!\n"
            "DO NOT write four-finger J4 spread or per-finger I/M/R/L force rules."
        )
    else:
        scope = (
            "You are evolving the **FOUR-FINGER AGENT'S PRIVATE SKILL** (`four_finger_skill.md`).\n"
            "SCOPE (strictly the 16-DOF Four-Finger control & 12-phalange private tactile space): opposing contact surfaces, "
            "per-finger roles (index/middle/ring/little), independent per-finger clamp forces (`index/middle/ring/little_force_n`), "
            "J4 abduction spread (`finger_spread_deg`), preload/hold stiffness (`preload_bump_deg`, `hold_tighten_deg`), "
            "radial (I+M) vs ulnar (R+L) load balance, and avoiding interior obstacles or conical-wall wedging.\n"
            f"\n{render_l1_contract('four_fingers', compact=False)}\n\n"
            "OCCLUSION -> TACTILE-ATTESTED RESOLUTION (CORE OBJECTIVE): During video compilation, fingers inside hollow containers or behind objects "
            "were visually occluded and marked `[OCCLUDED · HYPOTHESIS]`. Use the REAL 12-phalange closure/lift tactile contrast between Winner and Loser rollouts "
            "to turn those blind spots into concrete `[TACTILE-ATTESTED]` operating rules!\n"
            "DO NOT prescribe Thumb's THJ5 angle or global arm sequencing."
        )

    return (
        f"{scope}\n\n"
        "TRAINING-FREE GRPO OPTIMIZATION RULES (arXiv:2510.08191):\n"
        "1. **Group Relative Semantic Advantage A_text**: Contrast Better/Winner rollouts (G+) against Worse/Loser rollouts (G-) to isolate the exact causal action, geometry, or tactile parameter that separated progress from failure/stall.\n"
        "2. **Anti-Regression Preservation vs Anti-Survivor-Bias (CRITICAL!)**:\n"
        "   - PRESERVE sections whose empirical success rate is HIGH (>=50%, e.g., 1-shot grasp or 1-shot place that works reliably) — grade them `useful` and NEVER break them!\n"
        "   - FIRST-ATTEMPT VS RECOVERY SEPARATION: Whenever the Mined Failure Hotspot table shows HIGH first-attempt success (>=60%) alongside low recovery/retry success (<30%), NEVER alter or degrade the working Phase-1 INITIAL recipe! Restrict edits strictly to post-disturbance recovery or upstream placement stability.\n"
        "   - ANTI-SURVIVOR-BIAS: Whenever the Mined Failure Hotspot table flags a **LOW-YIELD TRAP (<30% success over >=4 attempts)**, NEVER preserve that failing parameter band as a 'golden recipe' just because 1-2 lucky retries succeeded! Grade that parent section `misleading` or `wrong`, record the failing band in `newly_eliminated_hypotheses`, and OVERWRITE it with a decisively different physical hypothesis grounded in the attached Visuo-Tactile Hotspot Diagnostic Sheet!\n"
        "3. **Visuo-Tactile Hotspot Diagnosis**: Carefully inspect the attached role-private Visuo-Tactile Diagnostic PNG sheet (RGB wrist/probe close-ups + anatomical phalange contact heatmap + closure-to-lift retention strip). Diagnose whether failures stem from under-clamping/slip (closure -> 0N on lift -> raise force/preload or recruit more opposing fingers), single-finger/edge wedging (one phalange spiking >=10N -> change depth, spread, or azimuth), or spatial misalignment.\n"
        "4. **Eliminated Ledger Compliance**: Respect any `Eliminated Hypotheses` carried from prior epochs — do NOT re-prescribe an already-refuted parameter band unless pairing it with a clear structural change.\n"
        "5. **Step-Budget Efficiency & Anti-Abandonment**: Penalize and eliminate wasted rounds (`retract_arm` after actions that already auto-retract, `move_held` with zero displacement or before open-space `place_object`, repeated `reorient_held` when already near level, or re-grasping an object that observable 3D offset + RGB already show inside its destination). NEVER instruct the Planner to give up/abandon an unfinished required task object after 1-2 failed grasps or loop idle `retract_arm` calls while round budget remains — always keep dispatching concrete geometry-refreshed attempts on unfinished required objects.\n"
        "6. **Online-to-Offline Tactile Rescue Distillation (CRITICAL!)**: Whenever a grasp only succeeded AFTER an in-contact Touch-Check rescue (`retried=True, rescue=True` with `RESCUE_EXECUTED_THUMB(...)` or `RESCUE_EXECUTED_4F(...)`), NEVER attribute the win to the failed initial command and NEVER erase the object's section into vague non-committal prose ('no fixed force tuple is validated'). Instead, distill the consistent `RESCUE_EXECUTED_*` parameters directly into a **CONCRETE, EXECUTABLE Phase-1 INITIAL starting recipe** (not merely a post-failure fallback!) so the very first attempt avoids edge wedges and succeeds one-shot without retries.\n"
        "7. **Decisive Actionable Playbook Style (NO Defensive Legal Filler!)**: State ONLY what is TRUE NOW — every required object MUST retain a concrete, executable numeric starting recipe grounded in winning lifts/rescues (overwrite refuted numbers cleanly instead of keeping old numbers next to caveats or deleting into vague prose). Keep epistemic notes inside `group_relative_semantic_advantage` and `resolved_occluded_hypotheses`; keep `updated_skill_markdown` crisp, positive, geometry-relative (NEVER hardcoded world coordinates from ep0), and <= 65 lines."
    )


# ---------------------------------------------------------------------------
# 4b. CTDE Centralized Joint Credit-Assignment Critic (Offline Training ONLY)
# ---------------------------------------------------------------------------

_CTDE_JOINT_CRITIC_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_ctde_joint_diagnosis",
        "description": (
            "Emit centralized offline multi-agent credit assignment across Planner, Thumb, and Four-Fingers "
            "under CTDE (Centralized Training, Decentralized Execution)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "joint_credit_assignment": {
                    "type": "string",
                    "description": (
                        "Concise root-cause contrast separating Winners (G+) from Losers (G-) across all 3 roles "
                        "and across coupled steps (grasp quality -> subsequent place stability, thumb <-> 4F opposition coupling, "
                        "and placement height/IK/drift/clearance)."
                    ),
                },
                "preserve_locks": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "High-yield (>=60% initial success) recipes/behaviors across Planner, Thumb, and Four-Fingers "
                        "that MUST be preserved verbatim without regression."
                    ),
                },
                "planner_directive": {
                    "type": "string",
                    "description": (
                        "Actionable offline update directive for `planner_skill.md`. MUST obey online decentralization: "
                        "rules may condition ONLY on signals Planner observes online (3D boxes, tilts, container geometry, "
                        "place_z/target_z, IK error, drift, released/held_ok) — NEVER raw private finger forces."
                    ),
                },
                "thumb_directive": {
                    "type": "string",
                    "description": (
                        "Actionable offline update directive for `thumb_skill.md`. MUST obey online decentralization: "
                        "rules may condition ONLY on Thumb's 3-phalange private tactile + global geometry and prescribe "
                        "ONLY Thumb L1 controls (THJ5 opposition, thumb clamp, depth, radial/lateral, rim, wrist pitch/roll) "
                        "— NEVER reference I/M/R/L forces or 4F spreads."
                    ),
                },
                "four_finger_directive": {
                    "type": "string",
                    "description": (
                        "Actionable offline update directive for `four_finger_skill.md`. MUST obey online decentralization: "
                        "rules may condition ONLY on Four-Finger 12-phalange private tactile + global geometry and prescribe "
                        "ONLY 4F L1 controls (roles, per-finger I/M/R/L forces, spread, preload, hold_tighten) "
                        "— NEVER reference Thumb force or THJ5."
                    ),
                },
                "cross_role_coordination_notes": {
                    "type": "string",
                    "description": (
                        "How the 3 decentralized skill updates harmonize without conflicting edits "
                        "(e.g., aligning grasp stability with placement thresholds and avoiding simultaneous conflicting parameter shifts)."
                    ),
                },
            },
            "required": [
                "joint_credit_assignment",
                "preserve_locks",
                "planner_directive",
                "thumb_directive",
                "four_finger_directive",
                "cross_role_coordination_notes",
            ],
        },
    },
}


def _ctde_joint_critic_system_prompt(task_name: str, task_instruction: str) -> str:
    return (
        "You are the **CTDE Centralized Joint Credit-Assignment Critic** for a 3-agent dexterous manipulation system "
        "(Planner + Thumb Agent + Four-Finger Agent) operating under **Centralized Training with Decentralized Execution (CTDE)**.\n\n"
        f"【Task】{task_name}: {task_instruction}\n\n"
        "YOUR UNIQUE OFFLINE ROLE:\n"
        "During online execution, the 3 agents are strictly decentralized (3-vs-12 private tactile channels + macro Planner). "
        "During OFFLINE dev evolution, ONLY YOU see all 3 current skills and the complete joint trajectory simultaneously so you can solve "
        "**cross-role and cross-step credit assignment** that blind independent role evolvers miss:\n"
        "1. **Grasp-to-Place Causal Attribution (CRITICAL!)**: Whenever a `place_object` suffers `POST_RELEASE_TOPPLED`, large `target_vs_actual_xy_cm` drift, "
        "or failed release, inspect BOTH its placement telemetry (`target_xy_cm`, `target_z_cm`, `place_z_cm`, `final_ik_err_cm`, `ik_max_err_cm`, container bounds) "
        "AND its `PRECEDING_GRASP[...]` snapshot (`tilt`, `engaged_4F`, `th`, `4F` per-finger forces)! Compare Winners (G+) vs Losers (G-) quantitatively:\n"
        "   - Did Losers lift with missing opposing fingers (e.g., `engaged_4F<=3` or a zero-force primary finger) plus moderate held tilt (`15-22 deg`) that caused roll/topple on touchdown, whereas Winners either engaged fuller opposing fingers or leveled via `reorient_held`?\n"
        "   - Did Losers release with too-low/too-high `place_z_cm` relative to the container/support surface or elevated `final_ik_err_cm` (`>=1.2 cm`) causing compression/rebound topple, whereas Winners had clean clearance and low IK error (`<=0.6 cm`)?\n"
        "2. **Thumb <-> Four-Finger Bilateral Coupling**: Ensure Thumb changes (depth, radial offset, rim angle, THJ5, clamp) and Four-Finger changes "
        "(finger roles, spread, preload, per-finger forces) complement each other to achieve stable multi-finger force closure rather than fighting each other.\n"
        "3. **Anti-Regression Locks**: Explicitly identify every object/phase with HIGH first-attempt success (`>=60%`) across the batch and LOCK those initial recipes in `preserve_locks` so no writer accidentally degrades them.\n"
        "4. **STRICT DECENTRALIZED EXECUTION REDLINE (NON-NEGOTIABLE!)**:\n"
        "   - Because the Critic is discarded at test time, EVERY rule you direct into `planner_directive`, `thumb_directive`, and `four_finger_directive` "
        "MUST be 100% executable using ONLY that agent's OWN online observations and OWN L1 control parameters!\n"
        "   - NEVER instruct `planner_skill.md` to condition on raw finger forces (Planner sees global 3D geometry, tilts, container bounds, IK errors, drift, held/released status).\n"
        "   - NEVER instruct `thumb_skill.md` to read I/M/R/L forces or prescribe 4F spread/roles.\n"
        "   - NEVER instruct `four_finger_skill.md` to read Thumb force or prescribe THJ5/depth/rim.\n"
        "   - Instead, translate every cross-role root cause into clean, synchronized, locally-observable rules for each responsible agent "
        "(e.g., Four-Fingers strengthens missing-finger engagement during grasp AND/OR Planner lowers its `reorient_held` tilt threshold when held tilt is moderate, or raises placement clearance/rejects high-IK-error targets)."
    )


def _run_ctde_joint_critic(
    *,
    vlm: VLMClient,
    task_name: str,
    task_instruction: str,
    prev_ver: str,
    contrast_mode: str,
    parent_bundle: RoleSkillBundle,
    winners: list[SanitizedRollout],
    losers: list[SanitizedRollout],
    verdicts: dict[str, dict[str, Any]],
    vt_diag: dict[str, Any],
    ledger: dict[str, Any],
) -> dict[str, Any]:
    """Run one Centralized Joint Credit-Assignment Critic call (offline CTDE Stage A)."""
    w_blocks = [format_joint_ctde_trajectory_view(r, verdicts[r.rollout_id]) for r in winners] or [
        "(None — all rollouts failed; identify causal blockers across roles to reach the next milestone)"
    ]
    l_blocks = [format_joint_ctde_trajectory_view(r, verdicts[r.rollout_id]) for r in losers] or [
        "(None — all rollouts succeeded; identify efficiency or robustness margins)"
    ]
    hotspots_summary = json.dumps(vt_diag.get("hotspots") or [], indent=2, ensure_ascii=False)
    elim_items = (ledger.get("eliminated_hypotheses") or [])[-16:]
    elim_block = (
        f"\n【Recent Eliminated Hypotheses Across All Roles】\n{json.dumps(elim_items, indent=2, ensure_ascii=False)}\n"
        if elim_items
        else ""
    )
    critic_user_text = (
        f"【Contrast Mode】{contrast_mode} (group_size G={len(winners) + len(losers)}, parent_version={prev_ver})\n\n"
        f"【Current Planner Skill ({prev_ver})】\n{parent_bundle.planner_skill}\n\n"
        f"【Current Thumb Private Skill ({prev_ver})】\n{parent_bundle.thumb_skill}\n\n"
        f"【Current Four-Finger Private Skill ({prev_ver})】\n{parent_bundle.four_finger_skill}\n\n"
        f"【Mined Failure Hotspots (All Roles Combined)】\n{hotspots_summary}\n"
        f"{elim_block}\n"
        f"【BETTER / WINNER ROLLOUTS (G+) — FULL JOINT CTDE VIEW】\n"
        + "\n\n".join(w_blocks)
        + "\n\n【WORSE / LOSER ROLLOUTS (G-) — FULL JOINT CTDE VIEW】\n"
        + "\n\n".join(l_blocks)
        + "\n\nPerform centralized cross-role & cross-step credit assignment contrasting G+ vs G-, lock all high-yield initial recipes, "
        "and emit synchronized, strictly decentralized-safe directives for Planner, Thumb, and Four-Fingers."
    )
    return vlm.call_tool(
        agent_name="ctde_joint_critic",
        system_prompt=_ctde_joint_critic_system_prompt(task_name, task_instruction),
        user_text=critic_user_text,
        images_png=[],
        tool_schema=_CTDE_JOINT_CRITIC_SCHEMA,
    )


def _format_ctde_directive_for_role(ctde_critic: dict[str, Any] | None, role_key: str) -> str:
    """Format the offline CTDE Joint Critic output for a specific role writer (preserving online privacy redline)."""
    if not isinstance(ctde_critic, dict) or not ctde_critic:
        return ""
    dir_key = {
        "planner": "planner_directive",
        "thumb": "thumb_directive",
        "four_fingers": "four_finger_directive",
    }.get(role_key, f"{role_key}_directive")
    locks = ctde_critic.get("preserve_locks") or []
    locks_txt = "\n".join(f"  - {x}" for x in locks) if isinstance(locks, list) and locks else "  (none specified)"
    return (
        "\n【CTDE Centralized Joint Critic Directive (OFFLINE Credit Assignment ONLY)】\n"
        f"- Joint Root-Cause Diagnosis: {ctde_critic.get('joint_credit_assignment', '')}\n"
        f"- Preserve Locks (DO NOT regress):\n{locks_txt}\n"
        f"- Your Synchronized Role Directive (`{role_key}`): {ctde_critic.get(dir_key, '')}\n"
        f"- Cross-Role Coordination Notes: {ctde_critic.get('cross_role_coordination_notes', '')}\n"
        "- ONLINE PRIVACY REDLINE: Use this offline joint diagnosis to align with the other agents, "
        "but EVERY rule written into `updated_skill_markdown` MUST condition ONLY on signals THIS role observes online "
        "and prescribe ONLY THIS role's own L1 control space (zero cross-agent force leakage at execution time!).\n"
    )


# ---------------------------------------------------------------------------
# 5. Main Evolution Orchestrator
# ---------------------------------------------------------------------------


def _next_version_label(prev_version: str) -> str:
    s = str(prev_version or "v0").strip().lower()
    if s.startswith("v") and s[1:].isdigit():
        return f"v{int(s[1:]) + 1}"
    return "v1"


def _with_frontmatter(
    body: str,
    *,
    layer: str,
    bundle_name: str,
    task_name: str,
    embodiment: str,
    version: str,
    parent_bundle: str,
) -> str:
    clean_body = body.strip()
    # Strip accidental YAML frontmatter if the LLM emitted one
    if clean_body.startswith("---"):
        parts = clean_body.split("---", 2)
        if len(parts) == 3:
            clean_body = parts[2].strip()
    header = "\n".join([
        "---",
        f"layer: {layer}",
        f"bundle: {bundle_name}",
        f"task: {task_name}",
        f"embodiment: {embodiment}",
        f"version: {version}",
        f"parent_bundle: {parent_bundle}",
        "---",
    ])
    return header + "\n" + clean_body + "\n"


def _apply_rubric_escalation(
    checks: list[dict[str, Any]], escalation: dict[str, Any]
) -> list[dict[str, Any]]:
    """Apply Verifier Test Escalation (`tighten_checks` + `add_checks`) cleanly without duplicates."""
    updated = [dict(c) for c in checks]
    by_id = {str(c.get("check_id") or ""): c for c in updated}
    for t in escalation.get("tighten_checks") or []:
        cid = str(t.get("check_id") or "")
        if cid in by_id:
            if t.get("new_attested_condition"):
                by_id[cid]["attested_condition"] = str(t["new_attested_condition"])
            if t.get("new_asserted_pitfall"):
                by_id[cid]["asserted_pitfall"] = str(t["new_asserted_pitfall"])
            by_id[cid]["escalated"] = True
    for a in escalation.get("add_checks") or []:
        cid = str(a.get("check_id") or "")
        if cid and cid not in by_id:
            item = dict(a)
            item["escalated"] = True
            updated.append(item)
            by_id[cid] = item
    return updated


def _update_occlusion_queue(
    queue: list[dict[str, Any]],
    role: str,
    resolutions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Mark occluded hypotheses as `tactile_attested` / `tactile_refuted_and_updated` when resolved."""
    res_map = {str(r.get("phase_id") or ""): r for r in resolutions if r.get("phase_id")}
    out: list[dict[str, Any]] = []
    for item in queue:
        cp = dict(item)
        if cp.get("role") == role and str(cp.get("phase_id") or "") in res_map:
            r = res_map[str(cp["phase_id"])]
            status = str(r.get("resolution") or "still_unverified")
            if status in ("tactile_attested", "tactile_refuted_and_updated"):
                cp["evidence_status"] = status
                cp["tactile_evidence"] = str(r.get("tactile_evidence") or "")
                cp["updated_rule"] = str(r.get("updated_rule") or "")
        out.append(cp)
    return out


def create_empty_seed_bundle(
    output_dir: str | Path,
    *,
    task_name: str,
    task_instruction: str,
) -> Path:
    """Create a minimal cold-start RoleSkillBundle (no video prior) for from-scratch evolution ablations."""
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    bname = out.name
    (out / "planner_skill.md").write_text(
        _with_frontmatter(
            f"# Cold-Start Planner Skill (v0): `{bname}`\n\n"
            f"Task goal: {task_instruction}\n\n"
            "- Judge progress strictly from observable 3D geometry, RGB views, articulation `qpos`, and tactile forces.\n"
            "- Retract each arm clear before switching arms across the workspace.\n",
            layer="compiled_planner",
            bundle_name=bname,
            task_name=task_name,
            embodiment="cold_start",
            version="v0",
            parent_bundle="none",
        ),
        encoding="utf-8",
    )
    (out / "thumb_skill.md").write_text(
        _with_frontmatter(
            f"# Cold-Start Thumb Private Skill (v0): `{bname}`\n\n"
            "- Establish direct palmar opposition (THJ5 ~40-50 deg) with moderate thumb clamp force (1.8-2.4 N).\n"
            "- Verify persistent thumb tactile load after lift and correct severe tilt smoothly.\n",
            layer="compiled_thumb",
            bundle_name=bname,
            task_name=task_name,
            embodiment="cold_start",
            version="v0",
            parent_bundle="none",
        ),
        encoding="utf-8",
    )
    (out / "four_finger_skill.md").write_text(
        _with_frontmatter(
            f"# Cold-Start Four-Finger Private Skill (v0): `{bname}`\n\n"
            "- Coordinate index+middle as primary opposing support and ring+little as stabilizing cradle.\n"
            "- Keep J4 spread neutral (~0 deg) on curved rims and balance radial vs ulnar tactile loads.\n",
            layer="compiled_four_fingers",
            bundle_name=bname,
            task_name=task_name,
            embodiment="cold_start",
            version="v0",
            parent_bundle="none",
        ),
        encoding="utf-8",
    )
    rubric = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": "v0",
        "source_video": "none (cold_start)",
        "embodiment_detected": "cold_start",
        "checks": [
            {
                "check_id": "chk_01_task_complete",
                "phase_id": "final",
                "severity": "hard",
                "observable_modality": "multi_modal",
                "attested_condition": f"All physical goal states required by the task instruction hold in final observable RGB, 3D bboxes, articulation qpos, and zero residual hand forces: {task_instruction}",
                "asserted_pitfall": "Claiming task complete while an object is still held, tilted, outside target bounds, or a door remains ajar.",
            }
        ],
        "tactile_verification_queue": [],
    }
    (out / "physical_rubric.json").write_text(json.dumps(rubric, indent=2, ensure_ascii=False), encoding="utf-8")
    manifest = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": "v0",
        "embodiment_detected": "cold_start",
        "source_video": "none",
        "num_rubric_checks": 1,
        "num_occluded_hypotheses": 0,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_evolution_ledger(ledger_path: str | Path | None, fallback_bundle_dir: Path | None = None) -> dict[str, Any]:
    """Load persistent evolution ledger (`eliminated_hypotheses` + `elite_history`)."""
    candidates: list[Path] = []
    if ledger_path is not None:
        candidates.append(Path(ledger_path))
    if fallback_bundle_dir is not None:
        candidates.append(Path(fallback_bundle_dir) / "evolution_ledger.json")
    for p in candidates:
        if p.is_file():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    data.setdefault("eliminated_hypotheses", [])
                    data.setdefault("elite_history", [])
                    return data
            except Exception:
                pass
    return {"eliminated_hypotheses": [], "elite_history": []}


def save_evolution_ledger(ledger: dict[str, Any], *paths: Path | None) -> None:
    txt = json.dumps(ledger, indent=2, ensure_ascii=False)
    for p in paths:
        if p is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(txt, encoding="utf-8")


def _format_ledger_for_role(ledger: dict[str, Any], role: str) -> str:
    """Strictly role-filtered Eliminated Hypotheses block (respects 3-vs-12 privacy!)."""
    items = [
        e for e in (ledger.get("eliminated_hypotheses") or [])
        if isinstance(e, dict) and str(e.get("role") or role) in (role, "global")
    ]
    if not items:
        return ""
    lines = ["【Eliminated / Refuted Hypotheses Ledger (DO NOT re-prescribe without a new structural change)】"]
    for e in items[-12:]:
        lines.append(
            f"  - [{e.get('epoch', '?')}] target={e.get('target', '?')} | failed_band={e.get('failed_band', '?')} "
            f"| rate={e.get('empirical_rate', '?')} | reason={e.get('reason', '')}"
        )
    return "\n".join(lines) + "\n"


def _merge_eliminated_entries(
    ledger: dict[str, Any],
    *,
    role: str,
    epoch_label: str,
    new_entries: list[dict[str, Any]],
) -> None:
    existing = ledger.setdefault("eliminated_hypotheses", [])
    seen = {(str(x.get("role")), str(x.get("target")), str(x.get("failed_band"))) for x in existing if isinstance(x, dict)}
    for item in new_entries:
        if not isinstance(item, dict):
            continue
        tgt = str(item.get("target") or "").strip()
        band = str(item.get("failed_band") or "").strip()
        if not tgt or not band:
            continue
        key = (role, tgt, band)
        if key in seen:
            continue
        seen.add(key)
        existing.append({
            "role": role,
            "epoch": epoch_label,
            "target": tgt,
            "failed_band": band,
            "empirical_rate": str(item.get("empirical_rate") or "low_yield"),
            "reason": str(item.get("reason") or ""),
        })


def evolve_role_skills_from_group(
    *,
    parent_bundle_dir: str | Path,
    rollout_dirs: list[str | Path],
    output_bundle_dir: str | Path,
    task_name: str,
    task_instruction: str,
    vlm: VLMClient,
    use_opaque_oracle: bool = True,
    pricing_usd_per_1m: dict[str, Any] | None = None,
    max_keyframes_per_rollout: int = 3,
    ledger_path: str | Path | None = None,
    allow_non_dev: bool = False,
    use_ctde_critic: bool = True,
) -> dict[str, Any]:
    """Run ONE full Cut 2 Co-Evolution Epoch (Surrogate Verify -> Escalate -> CTDE Joint Critic -> 3-Role TF-GRPO)."""
    t0 = time.monotonic()
    parent_bundle = load_role_skill_bundle(parent_bundle_dir)
    out_dir = Path(output_bundle_dir).expanduser().resolve()
    hist_start = len(getattr(vlm, "history", []))

    trial_dirs = discover_trial_dirs(rollout_dirs)
    if not trial_dirs:
        raise FileNotFoundError(f"No `trial_XXX/trace.json` rollouts found under: {rollout_dirs}")
    dev_audit = validate_dev_only_rollouts(trial_dirs, allow_non_dev=allow_non_dev)
    out_dir.mkdir(parents=True, exist_ok=True)

    parent_manifest = dict(parent_bundle.manifest)
    prev_ver = str(parent_manifest.get("version") or "v0")
    next_ver = _next_version_label(prev_ver)
    embodiment = str(parent_manifest.get("embodiment_detected") or "unknown")
    bname = out_dir.name

    # Load full rubric + tactile occlusion queue
    rubric_path = parent_bundle.bundle_dir / "physical_rubric.json"
    rubric_raw = json.loads(rubric_path.read_text(encoding="utf-8")) if rubric_path.is_file() else {}
    rubric_checks: list[dict[str, Any]] = list(
        rubric_raw.get("checks") if isinstance(rubric_raw, dict) else parent_bundle.physical_rubric
    )
    occlusion_queue: list[dict[str, Any]] = list(
        rubric_raw.get("tactile_verification_queue") or []
    ) if isinstance(rubric_raw, dict) else []
    escalation_log: list[dict[str, Any]] = list(
        rubric_raw.get("escalation_log") or []
    ) if isinstance(rubric_raw, dict) else []

    # 1. Load & Firewall-Sanitize all G rollouts
    print(f"[skill-evolve] Step 1/4: Loading & sanitizing {len(trial_dirs)} rollout(s) (zero sub-stage oracle leak)...", flush=True)
    rollouts = [
        load_sanitized_rollout(
            td,
            rollout_id=f"R{idx + 1}_{td.parent.name}_{td.name}",
            use_opaque_oracle=use_opaque_oracle,
            max_keyframes=max_keyframes_per_rollout,
        )
        for idx, td in enumerate(trial_dirs)
    ]

    # 2. Informationally Isolated Physical Surrogate Verifier (runs WITHOUT seeing opaque_success!, concurrent offline)
    print(f"[skill-evolve] Step 2/4: Running informationally isolated Physical Surrogate Verifier on {len(rollouts)} rollout(s)...", flush=True)
    verdicts: dict[str, dict[str, Any]] = {}
    rubric_json_str = json.dumps(rubric_checks, indent=2, ensure_ascii=False)

    verifier_system = (
        f"{SURROGATE_VERIFIER_SYSTEM_PROMPT}\n\n"
        f"【Task Instruction】{task_instruction}\n\n"
        f"【Observable Physical Verification Rubric】\n{rubric_json_str}"
    )

    def _verify_one(ro: SanitizedRollout) -> dict[str, Any]:
        v_user = (
            f"【Observable Rollout Evidence (zero hidden oracle flags)】\n{format_verifier_digest(ro)}\n\n"
            "Evaluate EVERY check in the rubric strictly from the attested sensor telemetry and attached keyframes."
        )
        verdict = vlm.call_tool(
            agent_name="surrogate_verifier",
            system_prompt=verifier_system,
            user_text=v_user,
            images_png=ro.keyframe_pngs,
            tool_schema=SURROGATE_VERIFIER_SCHEMA,
        )
        chk_res = verdict.get("check_results") or []
        hard_checks = [c for c in chk_res if str(c.get("severity", "hard")).lower() == "hard"]
        if hard_checks and any(c.get("status") != "attested_pass" for c in hard_checks):
            verdict["surrogate_pass"] = False
        return verdict

    verdicts = _run_vlm_batch(
        [(r.rollout_id, (lambda ro=r: _verify_one(ro))) for r in rollouts],
        vlm,
        max_workers=8,
    )
    for r in rollouts:
        verdict = verdicts[r.rollout_id]
        print(
            f"  [surrogate] {r.rollout_id}: surrogate_pass={verdict.get('surrogate_pass')} "
            f"progress={float(verdict.get('progress_score') or 0.0):.2f} "
            f"fail_phase={verdict.get('dominant_failure_phase')} "
            f"(opaque_oracle={r.opaque_success})",
            flush=True,
        )

    # 3. CoEvoSkills Verifier Test Escalation (ONLY when surrogate_pass=True but opaque_success=False)
    false_positives = [
        r for r in rollouts
        if bool(verdicts[r.rollout_id].get("surrogate_pass")) and r.opaque_success is False
    ]
    escalations_this_epoch: list[dict[str, Any]] = []
    if false_positives:
        print(
            f"[skill-evolve] Step 2b: Verifier Test Escalation triggered by {len(false_positives)} "
            "surrogate false positive(s)!",
            flush=True,
        )
        fp_r = false_positives[0]
        esc_user = (
            f"【Task Instruction】{task_instruction}\n\n"
            f"【Current Observable Physical Rubric (passed falsely)】\n{json.dumps(rubric_checks, indent=2, ensure_ascii=False)}\n\n"
            f"【False-Positive Rollout Observable Trace (external black-box terminal outcome = 0 / FAIL)】\n"
            f"{format_verifier_digest(fp_r)}\n\n"
            "Identify what observable physical gap caused the current rubric to falsely accept this rollout, "
            "and emit strictly observable `hard` check additions or tightenings."
        )
        esc_out = vlm.call_tool(
            agent_name="rubric_escalator",
            system_prompt=RUBRIC_ESCALATOR_SYSTEM_PROMPT,
            user_text=esc_user,
            images_png=fp_r.keyframe_pngs[-1:] if fp_r.keyframe_pngs else [],
            tool_schema=RUBRIC_ESCALATOR_SCHEMA,
        )
        rubric_checks = _apply_rubric_escalation(rubric_checks, esc_out)
        esc_record = {
            "epoch_version": next_ver,
            "trigger_rollout": fp_r.rollout_id,
            **esc_out,
        }
        escalations_this_epoch.append(esc_record)
        escalation_log.append(esc_record)
        # Re-mark false positive's diagnosis with the escalated gap so GRPO roles learn from it!
        for fpr in false_positives:
            verdicts[fpr.rollout_id]["surrogate_pass"] = False
            verdicts[fpr.rollout_id]["dominant_failure_diagnosis"] = (
                f"[ESCALATED GAP] {esc_out.get('missed_gap_hypothesis', '')} | "
                + str(verdicts[fpr.rollout_id].get("dominant_failure_diagnosis") or "")
            )

    # 4. Group Partitioning for Role-Factorized Training-Free GRPO (G+ Winners vs G- Losers)
    def _group_rank_key(r: SanitizedRollout) -> tuple[float, float, float]:
        v = verdicts[r.rollout_id]
        prog = float(v.get("progress_score") or 0.0)
        if r.opaque_success is not None:
            term_s = 1.0 if r.opaque_success else 0.0
        else:
            term_s = 1.0 if bool(v.get("surrogate_pass")) else 0.0
        eff = -0.01 * float(r.rounds) - 0.05 * float(r.verify_rejections)
        return (term_s, prog, eff)

    ranked = sorted(rollouts, key=_group_rank_key, reverse=True)
    has_true_winners = any(_group_rank_key(r)[0] > 0.5 for r in ranked)
    has_true_losers = any(_group_rank_key(r)[0] < 0.5 for r in ranked)
    if has_true_winners and has_true_losers:
        winners = [r for r in ranked if _group_rank_key(r)[0] > 0.5]
        losers = [r for r in ranked if _group_rank_key(r)[0] < 0.5]
        contrast_mode = "mixed_pass_vs_fail"
    elif len(ranked) >= 2:
        split = max(1, len(ranked) // 2)
        winners = ranked[:split]
        losers = ranked[split:]
        contrast_mode = "all_pass_efficiency_contrast" if has_true_winners else "all_fail_progress_contrast"
    else:
        winners = ranked if has_true_winners else []
        losers = [] if has_true_winners else ranked
        contrast_mode = "single_rollout_fallback"

    print(
        f"[skill-evolve] Step 3/4: Role-Factorized Visuo-Tactile TF-GRPO ({contrast_mode}) | "
        f"G+={[r.rollout_id for r in winners]} vs G-={[r.rollout_id for r in losers]}...",
        flush=True,
    )

    ledger = load_evolution_ledger(ledger_path, fallback_bundle_dir=parent_bundle.bundle_dir)
    vt_diag = build_role_hotspot_diagnostics(rollouts, out_dir=out_dir, top_k=5)

    ctde_critic: dict[str, Any] | None = None
    if use_ctde_critic:
        print(
            "[skill-evolve] Step 3a/4: Running CTDE Centralized Joint Credit-Assignment Critic "
            "(offline cross-role & grasp->place attribution)...",
            flush=True,
        )
        ctde_critic = _run_ctde_joint_critic(
            vlm=vlm,
            task_name=task_name,
            task_instruction=task_instruction,
            prev_ver=prev_ver,
            contrast_mode=contrast_mode,
            parent_bundle=parent_bundle,
            winners=winners,
            losers=losers,
            verdicts=verdicts,
            vt_diag=vt_diag,
            ledger=ledger,
        )
        print(
            f"  [ctde-critic] locks={len(ctde_critic.get('preserve_locks') or [])} | "
            f"diagnosis={str(ctde_critic.get('joint_credit_assignment') or '')[:180]}",
            flush=True,
        )

    role_outputs: dict[str, dict[str, Any]] = {}
    role_specs = (
        ("planner", "compiled_planner", parent_bundle.planner_skill, format_planner_trajectory_view),
        ("thumb", "compiled_thumb", parent_bundle.thumb_skill, format_thumb_trajectory_view),
        ("four_fingers", "compiled_four_fingers", parent_bundle.four_finger_skill, format_four_finger_trajectory_view),
    )

    role_tasks: list[tuple[str, Callable[[], dict[str, Any]]]] = []
    for role_key, layer_name, cur_skill_md, fmt_fn in role_specs:
        w_blocks = [fmt_fn(r, verdicts[r.rollout_id]) for r in winners] or ["(None — all rollouts failed; extract what failed and how to reach the next milestone)"]
        l_blocks = [fmt_fn(r, verdicts[r.rollout_id]) for r in losers] or ["(None — all rollouts succeeded; tighten efficiency and robustness)"]

        open_occ = [
            q for q in occlusion_queue
            if q.get("role") == role_key and q.get("evidence_status") == "occluded_hypothesis"
        ]
        occ_block = (
            f"\n【Open Visually-Occluded Hypotheses to Verify/Resolve via Real Tactile Evidence】\n"
            f"{json.dumps(open_occ, indent=2, ensure_ascii=False)}\n"
            if open_occ
            else ""
        )
        role_diag = vt_diag.get(role_key) or {}
        hotspot_block = f"\n{role_diag.get('text', '')}\n" if role_diag.get("text") else ""
        ledger_block = _format_ledger_for_role(ledger, role_key)
        l1_code_block = extract_l1_source_excerpts_for_anomalies(rollouts, role=role_key)
        ctde_block = _format_ctde_directive_for_role(ctde_critic, role_key)

        role_user_text = (
            f"【Task】{task_name}: {task_instruction}\n"
            f"【Contrast Mode】{contrast_mode} (group_size G={len(rollouts)})\n\n"
            f"【Current Private Skill ({role_key}, {prev_ver})】\n{cur_skill_md}\n"
            f"{ctde_block}"
            f"{hotspot_block}"
            f"{ledger_block}"
            f"{l1_code_block}"
            f"{occ_block}\n"
            f"【BETTER / WINNER ROLLOUT GROUP (G+) — {role_key} view ONLY】\n"
            + "\n\n".join(w_blocks)
            + f"\n\n【WORSE / LOSER ROLLOUT GROUP (G-) — {role_key} view ONLY】\n"
            + "\n\n".join(l_blocks)
            + "\n\nInspect the attached role-private Visuo-Tactile Hotspot Diagnostic PNG (if attached), grade parent skill sections "
            "(`useful`/`misleading`/`wrong`), record any <30% low-yield parameter bands into `newly_eliminated_hypotheses`, "
            "compute this role's Group Relative Semantic Advantage A_text, resolve open occluded hypotheses backed by real tactile evidence, "
            "and emit the concise updated private skill Markdown."
        )
        imgs_for_role = list(role_diag.get("images_png") or [])
        role_tasks.append((
            role_key,
            (lambda rk=role_key, ut=role_user_text, ims=imgs_for_role: vlm.call_tool(
                agent_name=f"tf_grpo_{rk}",
                system_prompt=_role_grpo_system_prompt(rk),
                user_text=ut,
                images_png=ims,
                tool_schema=_TF_GRPO_EDIT_SCHEMA,
            )),
        ))

    role_outputs = _run_vlm_batch(role_tasks, vlm, max_workers=3)
    for role_key, layer_name, cur_skill_md, _ in role_specs:
        out = role_outputs[role_key]
        _merge_eliminated_entries(
            ledger,
            role=role_key,
            epoch_label=next_ver,
            new_entries=list(out.get("newly_eliminated_hypotheses") or []),
        )
        if role_key in ("thumb", "four_fingers"):
            occlusion_queue = _update_occlusion_queue(
                occlusion_queue, role_key, list(out.get("resolved_occluded_hypotheses") or [])
            )

        updated_body = str(out.get("updated_skill_markdown") or "").strip()
        if not updated_body:
            raise RuntimeError(
                f"[skill-evolve] Role `{role_key}` returned empty `updated_skill_markdown` "
                f"(keys={list(out.keys())}); refusing silent fallback to parent skill."
            )
        updated_md = _with_frontmatter(
            updated_body,
            layer=layer_name,
            bundle_name=bname,
            task_name=task_name,
            embodiment=embodiment,
            version=next_ver,
            parent_bundle=str(parent_bundle.bundle_dir),
        )
        fname = {
            "planner": "planner_skill.md",
            "thumb": "thumb_skill.md",
            "four_fingers": "four_finger_skill.md",
        }[role_key]
        (out_dir / fname).write_text(updated_md, encoding="utf-8")

    # Preserve keyframes reference from parent bundle if present
    parent_kf = parent_bundle.bundle_dir / "keyframes"
    if parent_kf.is_dir() and not (out_dir / "keyframes").exists():
        try:
            shutil.copytree(parent_kf, out_dir / "keyframes")
        except Exception:
            pass

    # 5. Write updated rubric, evolution report, and manifest
    print(f"[skill-evolve] Step 4/4: Writing evolved RoleSkillBundle `{bname}` ({next_ver})...", flush=True)
    new_rubric_payload = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": next_ver,
        "parent_bundle": str(parent_bundle.bundle_dir),
        "source_video": parent_manifest.get("source_video", ""),
        "embodiment_detected": embodiment,
        "checks": rubric_checks,
        "tactile_verification_queue": occlusion_queue,
        "escalation_log": escalation_log,
    }
    (out_dir / "physical_rubric.json").write_text(
        json.dumps(new_rubric_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    recs = getattr(vlm, "history", [])[hist_start:]
    usage = summarize_usage(recs, pricing_usd_per_1m)
    open_occ_after = [q for q in occlusion_queue if q.get("evidence_status") == "occluded_hypothesis"]
    attested_occ_after = [
        q for q in occlusion_queue
        if q.get("evidence_status") in ("tactile_attested", "tactile_refuted_and_updated")
    ]
    opaque_pass_cnt = sum(1 for r in rollouts if r.opaque_success is True)
    surr_pass_cnt = sum(1 for r in rollouts if bool(verdicts[r.rollout_id].get("surrogate_pass")))

    evolution_report = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": next_ver,
        "parent_bundle": str(parent_bundle.bundle_dir),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_time_s": round(time.monotonic() - t0, 2),
        "group_size": len(rollouts),
        "dev_only_verified": dev_audit["dev_only_verified"],
        "dev_source_audit": dev_audit,
        "contrast_mode": contrast_mode,
        "ctde_enabled": bool(use_ctde_critic),
        "use_opaque_oracle": use_opaque_oracle,
        "group_opaque_successes": opaque_pass_cnt if use_opaque_oracle else None,
        "group_surrogate_passes": surr_pass_cnt,
        "verifier_escalations": escalations_this_epoch,
        "winners": [r.rollout_id for r in winners],
        "losers": [r.rollout_id for r in losers],
        "failure_hotspots": vt_diag.get("hotspots") or [],
        "diagnostic_sheets": {
            rk: (vt_diag.get(rk) or {}).get("image_paths") or []
            for rk in ("planner", "thumb", "four_fingers")
        },
        "surrogate_verdicts": verdicts,
        "ctde_joint_critic": ctde_critic,
        "role_evolution": role_outputs,
        "occlusion_resolution_summary": {
            "total_tracked": len(occlusion_queue),
            "resolved_tactile_attested": len(attested_occ_after),
            "remaining_open": len(open_occ_after),
        },
        "token_usage": usage,
    }
    (out_dir / "evolution_report.json").write_text(
        json.dumps(evolution_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    save_evolution_ledger(ledger, out_dir / "evolution_ledger.json", Path(ledger_path) if ledger_path else None)

    manifest = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": next_ver,
        "parent_bundle": str(parent_bundle.bundle_dir),
        "created_at": evolution_report["created_at"],
        "wall_time_s": evolution_report["wall_time_s"],
        "model": getattr(vlm, "model", "unknown"),
        "source_video": parent_manifest.get("source_video", ""),
        "embodiment_detected": embodiment,
        "group_size": len(rollouts),
        "dev_only_verified": dev_audit["dev_only_verified"],
        "dev_source_audit": dev_audit,
        "contrast_mode": contrast_mode,
        "ctde_enabled": bool(use_ctde_critic),
        "group_opaque_successes": evolution_report["group_opaque_successes"],
        "num_rubric_checks": len(rubric_checks),
        "num_verifier_escalations": len(escalation_log),
        "num_occluded_hypotheses": len(open_occ_after),
        "num_tactile_attested_resolutions": len(attested_occ_after),
        "token_usage": usage,
        "files": {
            "planner_skill": "planner_skill.md",
            "thumb_skill": "thumb_skill.md",
            "four_finger_skill": "four_finger_skill.md",
            "physical_rubric": "physical_rubric.json",
            "evolution_report": "evolution_report.json",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[skill-evolve] DONE! Evolved bundle saved to: {out_dir}\n"
        f"  version={next_ver} | G={len(rollouts)} ({contrast_mode}) | "
        f"escalations={len(escalations_this_epoch)} | "
        f"tactile_resolved={len(attested_occ_after)}/{len(occlusion_queue)} | "
        f"{format_usage_brief(usage)}",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# 6. Deterministic Offline Dry-Run Mock VLM (for CI & strict anti-leakage tests)
# ---------------------------------------------------------------------------


class MockSkillEvolverVLM:
    """Deterministic mock VLM for end-to-end testing of Cut 2 (Surrogate Verify + Escalate + 3-Role TF-GRPO)."""

    def __init__(self, *, force_false_positive_on_first: bool = False) -> None:
        self.model = "mock-skill-evolver-vlm"
        self.force_false_positive_on_first = force_false_positive_on_first
        self.history: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []
        self._verify_idx = 0

    def call_tool(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_text: str,
        images_png: list[bytes],
        tool_schema: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls.append({
            "agent_name": agent_name,
            "system_prompt": system_prompt,
            "user_text": user_text,
            "num_images": len(images_png),
        })
        self.history.append({"agent": agent_name, "usage": {"input_tokens": 120, "output_tokens": 60, "total_tokens": 180}})

        if agent_name == "surrogate_verifier":
            idx = self._verify_idx
            self._verify_idx += 1
            if self.force_false_positive_on_first and idx == 0:
                return {
                    "check_results": [
                        {"check_id": "chk_01_lifted_hold", "severity": "hard", "status": "attested_pass", "evidence": "Object lifted cleanly."},
                        {"check_id": "chk_02_stable_release", "severity": "hard", "status": "attested_pass", "evidence": "Appeared released inside bounds."},
                    ],
                    "surrogate_pass": True,
                    "progress_score": 1.0,
                    "dominant_failure_phase": "none",
                    "dominant_failure_diagnosis": "All checks appeared satisfied.",
                }
            # Distinguish higher-progress rollouts vs stalled rollouts strictly from observable cues
            has_drop = "GRASP_LOST" in user_text or "held_ok=False" in user_text
            if not has_drop and idx % 2 == 0:
                return {
                    "check_results": [
                        {"check_id": "chk_01_lifted_hold", "severity": "hard", "status": "attested_pass", "evidence": "Persistent lift & opposing tactile contact attested."},
                        {"check_id": "chk_02_stable_release", "severity": "hard", "status": "attested_pass", "evidence": "Stable resting pose inside target bounds attested."},
                    ],
                    "surrogate_pass": True,
                    "progress_score": 1.0,
                    "dominant_failure_phase": "none",
                    "dominant_failure_diagnosis": "none",
                }
            return {
                "check_results": [
                    {"check_id": "chk_01_lifted_hold", "severity": "hard", "status": "attested_fail", "evidence": "Insufficient lift or lost contact during transport."},
                    {"check_id": "chk_02_stable_release", "severity": "hard", "status": "attested_fail", "evidence": "Target placement invariant not reached."},
                ],
                "surrogate_pass": False,
                "progress_score": 0.35,
                "dominant_failure_phase": "01_grasp_and_relocate",
                "dominant_failure_diagnosis": "Grasp slipped during lift before reaching target placement zone.",
            }

        if agent_name == "rubric_escalator":
            return {
                "missed_gap_hypothesis": "Final observable state still had non-zero residual boundary overhang or unclosed articulation joint.",
                "add_checks": [
                    {
                        "check_id": "chk_03_escalated_clearance_and_closure",
                        "phase_id": "02_release_and_clear",
                        "severity": "hard",
                        "observable_modality": "3d_bbox",
                        "attested_condition": "Full object XY bounding span sits strictly inside destination boundary and articulated door joint_0 <= 0.18 rad.",
                        "asserted_pitfall": "Accepting center-only overlap while front edge overhangs threshold or door remains ajar.",
                    }
                ],
                "tighten_checks": [],
            }

        if agent_name == "ctde_joint_critic":
            return {
                "joint_credit_assignment": (
                    "Winner rollouts combined full opposing finger engagement with level release height and low IK error, "
                    "whereas losers lifted with missing opposing finger contact or released with excessive tilt/compression causing post-release topple."
                ),
                "preserve_locks": ["Preserve >=60% initial-success grasp and placement recipes verbatim."],
                "planner_directive": (
                    "Lower reorient_held tilt threshold for moderately tilted held objects and reject high-IK-error or compressed placement heights."
                ),
                "thumb_directive": (
                    "Preserve working initial thumb anchors and keep low-profile recovery depth within 0.8-3.0 cm."
                ),
                "four_finger_directive": (
                    "Ensure full multi-finger opposing engagement on grasp so subsequent placement remains stable without edge wedging."
                ),
                "cross_role_coordination_notes": (
                    "All three directives rely strictly on locally observable online telemetry and own L1 control contracts."
                ),
            }

        if agent_name == "tf_grpo_planner":
            return {
                "group_relative_semantic_advantage": "Winner rollouts retracted the previous arm clear and lowered gently before release, whereas losers released high or obstructed transit.",
                "edit_operations": [
                    {"op": "modify", "target_section": "Macro Phase Topology", "rationale": "Enforce gentle low release height and full boundary clearance before retracting."}
                ],
                "resolved_occluded_hypotheses": [],
                "updated_skill_markdown": (
                    "# Evolved Planner Skill (v1)\n\n"
                    "- Retract each arm clear before switching arms across the workspace.\n"
                    "- Lower gently to within 2 cm of support height and verify full XY span lies inside destination bounds before release.\n"
                ),
            }

        if agent_name == "tf_grpo_thumb":
            return {
                "group_relative_semantic_advantage": "Winner rollouts maintained palmar opposition 42-46 deg and moderate thumb clamp ~2.0 N, preventing slip during lift.",
                "edit_operations": [
                    {"op": "modify", "target_section": "Phase-by-Phase Thumb Contact Anchors", "rationale": "Refine thumb clamp force band from 3-phalange tactile contrast."}
                ],
                "resolved_occluded_hypotheses": [],
                "updated_skill_markdown": (
                    "# Evolved Thumb Agent Private Skill (v1)\n\n"
                    "### 1. `01_grasp_and_relocate` [TACTILE-ATTESTED]\n"
                    "- Maintain THJ5 palmar opposition 42-46 deg and thumb clamp 1.9-2.2 N; verify persistent thumb contact before lifting.\n"
                ),
            }

        if agent_name.startswith("pop_branch_"):
            role = agent_name.replace("pop_branch_", "")
            return {
                "target_hotspot": "01_grasp_and_relocate",
                "variants": [
                    {
                        "slug": "firm_wrap",
                        "hypothesis": f"{role}: increase clamp/preload and engage fuller opposing contact on low-yield hotspot.",
                        "differs_from_elite": "Moves out of light-force slip band into firm multi-finger opposition.",
                        "updated_skill_markdown": f"# Candidate 1 ({role}) — Firm Wrap\n\n- Preserve working phases; apply firm opposition and higher preload on hotspot.\n",
                    },
                    {
                        "slug": "deep_reanchor",
                        "hypothesis": f"{role}: deepen sidewall anchor and adjust azimuth/spread to clear upper lip.",
                        "differs_from_elite": "Relocates contact deeper onto body sidewall with neutral spread.",
                        "updated_skill_markdown": f"# Candidate 2 ({role}) — Deep Re-Anchor\n\n- Preserve working phases; deepen grasp anchor below lip on hotspot.\n",
                    },
                    {
                        "slug": "alt_strategy",
                        "hypothesis": f"{role}: test structurally distinct contact geometry and clearance angle on hotspot.",
                        "differs_from_elite": "Uses alternative azimuth and staged clearance approach.",
                        "updated_skill_markdown": f"# Candidate 3 ({role}) — Alt Strategy\n\n- Preserve working phases; use alternative approach geometry on hotspot.\n",
                    },
                ],
            }

        return {
            "group_relative_semantic_advantage": "Winner rollouts used neutral parallel J4 spread (~0 deg) with balanced radial (I+M) vs ulnar (R+L) 12-phalange loads, resolving the occluded interior-wall hypothesis.",
            "edit_operations": [
                {"op": "modify", "target_section": "Phase-by-Phase Opposing Contact Anchors", "rationale": "Upgrade occluded interior-wall hypothesis to tactile-attested rule from 12-phalange force balance."}
            ],
            "resolved_occluded_hypotheses": [
                {
                    "phase_id": "01_grasp_and_relocate",
                    "resolution": "tactile_attested",
                    "tactile_evidence": "Winning rollouts showed balanced I+M (~2.0 N each) and R+L (~1.7 N each) with spread=0 deg and zero wedging spikes.",
                    "updated_rule": "Keep finger_spread_deg = 0 deg (neutral parallel) with balanced I/M primary oppose and lighter R/L cradle support.",
                }
            ],
            "updated_skill_markdown": (
                "# Evolved Four-Finger Agent Private Skill (v1)\n\n"
                "### 1. `01_grasp_and_relocate` [TACTILE-ATTESTED]\n"
                "- **Tactile-Attested Opposing Contact**: Keep J4 spread neutral parallel (`finger_spread_deg = 0 deg`) so I/M oppose cleanly and R/L cradle without conical-wall wedging.\n"
            ),
        }


# ---------------------------------------------------------------------------
# 7. Role-Factorized Visuo-Tactile Hypothesis Population Search & Elitist Gate
# ---------------------------------------------------------------------------

_POP_BRANCH_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "propose_role_hypothesis_variants",
        "description": (
            "Generate K-1 structurally distinct private skill variants for THIS anatomical role, targeting "
            "the visuo-tactile failure hotspot while preserving high-success phases and avoiding eliminated bands."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "target_hotspot": {
                    "type": "string",
                    "description": "The primary bottleneck object/phase targeted by these diverse hypotheses.",
                },
                "variants": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": 7,
                    "items": {
                        "type": "object",
                        "properties": {
                            "slug": {"type": "string", "description": "Short lowercase identifier (e.g. firm_wrap, deep_anchor, alt_azimuth)."},
                            "hypothesis": {"type": "string", "description": "Concrete physical hypothesis tested by this variant."},
                            "differs_from_elite": {"type": "string", "description": "How this variant structurally differs from the elite & eliminated bands."},
                            "updated_skill_markdown": {
                                "type": "string",
                                "description": "Complete concise Markdown body (WITHOUT YAML frontmatter, <=65 lines) for THIS role.",
                            },
                        },
                        "required": ["slug", "hypothesis", "differs_from_elite", "updated_skill_markdown"],
                    },
                },
            },
            "required": ["target_hotspot", "variants"],
        },
    },
}


def _pop_branch_system_prompt(role: str, n_variants: int) -> str:
    base = _role_grpo_system_prompt(role)
    return (
        f"{base}\n\n"
        f"POPULATION HYPOTHESIS BRANCHING MODE (generate EXACTLY {n_variants} structurally distinct variants):\n"
        f"- Candidate 0 in our parallel evaluation is ALREADY the unchanged Elite parent skill (guaranteed zero-regression anchor).\n"
        f"- Your job is to emit {n_variants} GENUINELY DIFFERENT physical hypotheses for the top failure hotspot(s) shown in the "
        "attached role-private Visuo-Tactile Hotspot Diagnostic Sheet — NO TWO VARIANTS should fail for the same physical reason!\n"
        "- PRESERVE every high-success (>=50%) section unchanged across all variants so solved phases never regress.\n"
        "- BREAK OUT OF LOW-YIELD (<30%) TRAPS: Never produce minor +/-0.1 tweaks inside a low-yield or Eliminated band! Span distinct "
        "physical regimes across the variants (e.g., Variant 1: substantially stronger clamp force + higher preload + fuller multi-finger "
        "wrap; Variant 2: deeper/repositioned sidewall anchor + adjusted J4 spread/azimuth; Variant 3: structurally distinct contact surface, "
        "finger grouping, or sequencing strategy).\n"
        "- Keep each variant's Markdown crisp, executable, geometry-relative (zero hardcoded world coordinates), and <= 65 lines."
    )


def _slugify(s: str, fallback: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in str(s or "").lower()).strip("_")
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    return cleaned[:24] or fallback


def propose_population_candidates(
    *,
    parent_bundle_dir: str | Path,
    output_candidates_dir: str | Path,
    task_name: str,
    task_instruction: str,
    vlm: VLMClient,
    num_candidates: int = 4,
    prior_rollout_dirs: list[str | Path] | None = None,
    ledger_path: str | Path | None = None,
    pricing_usd_per_1m: dict[str, Any] | None = None,
    allow_non_dev: bool = False,
) -> dict[str, Any]:
    """Generate K parallel RoleSkillBundle candidates (cand_0_elite + K-1 visuo-tactile diverse hypotheses)."""
    t0 = time.monotonic()
    k_total = max(2, int(num_candidates))
    n_mut = k_total - 1
    parent_bundle = load_role_skill_bundle(parent_bundle_dir)
    out_root = Path(output_candidates_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    hist_start = len(getattr(vlm, "history", []))

    parent_manifest = dict(parent_bundle.manifest)
    prev_ver = str(parent_manifest.get("version") or "v0")
    embodiment = str(parent_manifest.get("embodiment_detected") or "unknown")
    ledger = load_evolution_ledger(ledger_path, fallback_bundle_dir=parent_bundle.bundle_dir)

    # 1. Always preserve Candidate 0 as verbatim Elite Anchor (guarantees zero regression)
    cand0_dir = out_root / "cand_0_elite"
    if cand0_dir.exists():
        shutil.rmtree(cand0_dir)
    shutil.copytree(parent_bundle.bundle_dir, cand0_dir)
    (cand0_dir / "hypothesis.json").write_text(
        json.dumps(
            {
                "candidate_id": "cand_0_elite",
                "is_elite_anchor": True,
                "parent_bundle": str(parent_bundle.bundle_dir),
                "hypothesis": "Unchanged elite parent baseline (regression guard).",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # 2. Mine Visuo-Tactile Hotspot Diagnostics from prior rollouts (if available)
    vt_diag: dict[str, Any] = {"hotspots": [], "planner": {}, "thumb": {}, "four_fingers": {}}
    prior_ros: list[SanitizedRollout] = []
    if prior_rollout_dirs:
        trial_dirs = discover_trial_dirs(prior_rollout_dirs)
        if trial_dirs:
            validate_dev_only_rollouts(trial_dirs, allow_non_dev=allow_non_dev)
            print(
                f"[pop-propose] Mining visuo-tactile failure hotspots from {len(trial_dirs)} prior rollout(s)...",
                flush=True,
            )
            prior_ros = [
                load_sanitized_rollout(td, rollout_id=f"P{i + 1}_{td.parent.name}_{td.name}", use_opaque_oracle=False)
                for i, td in enumerate(trial_dirs)
            ]
            vt_diag = build_role_hotspot_diagnostics(prior_ros, out_dir=out_root, top_k=3)

    # 3. Role-Factorized Hypothesis Branching (strictly role-private visuo-tactile sheets!)
    print(
        f"[pop-propose] Branching {n_mut} structurally distinct hypothesis candidate(s) per role from `{parent_bundle.name}`...",
        flush=True,
    )
    role_variants: dict[str, list[dict[str, Any]]] = {}
    role_specs = (
        ("planner", "compiled_planner", parent_bundle.planner_skill),
        ("thumb", "compiled_thumb", parent_bundle.thumb_skill),
        ("four_fingers", "compiled_four_fingers", parent_bundle.four_finger_skill),
    )
    pop_tasks: list[tuple[str, Callable[[], dict[str, Any]]]] = []
    for role_key, _, cur_md in role_specs:
        rdiag = vt_diag.get(role_key) or {}
        h_block = f"\n{rdiag.get('text', '')}\n" if rdiag.get("text") else ""
        l_block = _format_ledger_for_role(ledger, role_key)
        l1_code_block = extract_l1_source_excerpts_for_anomalies(prior_ros, role=role_key) if prior_ros else ""
        user_txt = (
            f"【Task】{task_name}: {task_instruction}\n"
            f"【Current Elite Private Skill ({role_key}, {prev_ver})】\n{cur_md}\n"
            f"{h_block}"
            f"{l_block}"
            f"{l1_code_block}\n"
            f"Inspect the attached role-private Visuo-Tactile Hotspot Diagnostic PNG (if attached) and propose EXACTLY "
            f"{n_mut} structurally distinct candidate skill variants for `{role_key}`. "
            f"Keep high-success phases intact; make variants 1..{n_mut} test genuinely different physical regimes on the bottleneck(s)!"
        )
        imgs_for_role = list(rdiag.get("images_png") or [])
        pop_tasks.append((
            role_key,
            (lambda rk=role_key, ut=user_txt, ims=imgs_for_role: vlm.call_tool(
                agent_name=f"pop_branch_{rk}",
                system_prompt=_pop_branch_system_prompt(rk, n_mut),
                user_text=ut,
                images_png=ims,
                tool_schema=_POP_BRANCH_SCHEMA,
            )),
        ))

    pop_outs = _run_vlm_batch(pop_tasks, vlm, max_workers=3)
    for role_key, _, cur_md in role_specs:
        out = pop_outs[role_key]
        vlist = list(out.get("variants") or [])
        while len(vlist) < n_mut:
            vlist.append({
                "slug": f"fallback_{len(vlist) + 1}",
                "hypothesis": f"Preserve elite {role_key} skill (fallback slot).",
                "differs_from_elite": "Fallback copy.",
                "updated_skill_markdown": cur_md,
            })
        role_variants[role_key] = vlist[:n_mut]

    # 4. Assemble cand_1 .. cand_{K-1} as complete runnable RoleSkillBundles
    cand_records: list[dict[str, Any]] = [
        {
            "candidate_id": "cand_0_elite",
            "bundle_dir": str(cand0_dir),
            "is_elite_anchor": True,
            "hypotheses": {"planner": "elite", "thumb": "elite", "four_fingers": "elite"},
        }
    ]
    rubric_src = parent_bundle.bundle_dir / "physical_rubric.json"
    parent_kf = parent_bundle.bundle_dir / "keyframes"

    for idx in range(n_mut):
        p_v = role_variants["planner"][idx]
        t_v = role_variants["thumb"][idx]
        f_v = role_variants["four_fingers"][idx]
        slug = _slugify(t_v.get("slug") or f_v.get("slug") or p_v.get("slug"), f"hyp_{idx + 1}")
        cid = f"cand_{idx + 1}_{slug}"
        cdir = out_root / cid
        cdir.mkdir(parents=True, exist_ok=True)
        c_ver = f"{prev_ver}_c{idx + 1}"

        for fname, layer, var_d in (
            ("planner_skill.md", "compiled_planner", p_v),
            ("thumb_skill.md", "compiled_thumb", t_v),
            ("four_finger_skill.md", "compiled_four_fingers", f_v),
        ):
            md = _with_frontmatter(
                str(var_d.get("updated_skill_markdown") or ""),
                layer=layer,
                bundle_name=cid,
                task_name=task_name,
                embodiment=embodiment,
                version=c_ver,
                parent_bundle=str(parent_bundle.bundle_dir),
            )
            (cdir / fname).write_text(md, encoding="utf-8")

        if rubric_src.is_file():
            shutil.copy2(rubric_src, cdir / "physical_rubric.json")
        if parent_kf.is_dir() and not (cdir / "keyframes").exists():
            try:
                shutil.copytree(parent_kf, cdir / "keyframes")
            except Exception:
                pass

        hyp_payload = {
            "candidate_id": cid,
            "is_elite_anchor": False,
            "parent_bundle": str(parent_bundle.bundle_dir),
            "roles": {
                "planner": {"slug": p_v.get("slug"), "hypothesis": p_v.get("hypothesis"), "differs_from_elite": p_v.get("differs_from_elite")},
                "thumb": {"slug": t_v.get("slug"), "hypothesis": t_v.get("hypothesis"), "differs_from_elite": t_v.get("differs_from_elite")},
                "four_fingers": {"slug": f_v.get("slug"), "hypothesis": f_v.get("hypothesis"), "differs_from_elite": f_v.get("differs_from_elite")},
            },
        }
        (cdir / "hypothesis.json").write_text(json.dumps(hyp_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        c_man = dict(parent_manifest)
        c_man.update({
            "bundle_name": cid,
            "version": c_ver,
            "parent_bundle": str(parent_bundle.bundle_dir),
            "candidate_hypothesis": hyp_payload["roles"],
        })
        (cdir / "manifest.json").write_text(json.dumps(c_man, indent=2, ensure_ascii=False), encoding="utf-8")
        cand_records.append({
            "candidate_id": cid,
            "bundle_dir": str(cdir),
            "is_elite_anchor": False,
            "hypotheses": {rk: hyp_payload["roles"][rk]["hypothesis"] for rk in ("planner", "thumb", "four_fingers")},
        })

    recs = getattr(vlm, "history", [])[hist_start:]
    usage = summarize_usage(recs, pricing_usd_per_1m)
    plan = {
        "task_name": task_name,
        "parent_bundle": str(parent_bundle.bundle_dir),
        "parent_version": prev_ver,
        "num_candidates": len(cand_records),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_time_s": round(time.monotonic() - t0, 2),
        "hotspots_targeted": vt_diag.get("hotspots") or [],
        "candidates": cand_records,
        "token_usage": usage,
    }
    (out_root / "population_plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[pop-propose] DONE! Generated {len(cand_records)} candidate bundles in {out_root}: "
        f"{[c['candidate_id'] for c in cand_records]} | {format_usage_brief(usage)}",
        flush=True,
    )
    return plan


def _candidate_observable_metrics(
    rollouts: list[SanitizedRollout],
    verdicts: dict[str, dict[str, Any]],
    *,
    use_opaque_oracle: bool,
) -> dict[str, Any]:
    """Compute strictly observable (plus optional opaque 0/1) candidate metrics — ZERO sub-stage oracle!"""
    n = max(1, len(rollouts))
    opaque_sr = (
        sum(1 for r in rollouts if r.opaque_success is True) / n
        if use_opaque_oracle
        else sum(1 for r in rollouts if bool(verdicts[r.rollout_id].get("surrogate_pass"))) / n
    )
    mean_prog = sum(float(verdicts[r.rollout_id].get("progress_score") or 0.0) for r in rollouts) / n
    g_ok = g_tot = places_ok = 0
    for r in rollouts:
        for rd in r.observable_rounds:
            act = str(rd.get("action") or "")
            inf = rd.get("info") or {}
            if act == "grasp_object":
                g_tot += 1
                if inf.get("held_ok"):
                    g_ok += 1
            elif act == "place_object" and not inf.get("verify_rejected") and not inf.get("grasp_lost"):
                places_ok += 1
    grasp_sr = g_ok / max(1, g_tot)
    mean_places = places_ok / n
    mean_rej = sum(r.verify_rejections for r in rollouts) / n
    mean_rounds = sum(r.rounds for r in rollouts) / n
    score_tuple = (
        round(opaque_sr, 4),
        round(mean_prog, 3),
        round(mean_places, 2),
        round(grasp_sr, 3),
        -round(mean_rej, 2),
        -round(mean_rounds, 2),
    )
    return {
        "n_rollouts": len(rollouts),
        "opaque_success_rate": round(opaque_sr, 4),
        "mean_surrogate_progress": round(mean_prog, 3),
        "mean_completed_places": round(mean_places, 2),
        "grasp_success_rate": round(grasp_sr, 3),
        "grasp_ok": g_ok,
        "grasp_total": g_tot,
        "mean_verify_rejections": round(mean_rej, 2),
        "mean_rounds": round(mean_rounds, 2),
        "score_tuple": list(score_tuple),
    }


def select_and_evolve_population(
    *,
    candidates_dir: str | Path,
    candidate_rollout_dirs: dict[str, list[str | Path]],
    output_bundle_dir: str | Path,
    task_name: str,
    task_instruction: str,
    vlm: VLMClient,
    use_opaque_oracle: bool = True,
    ledger_path: str | Path | None = None,
    pricing_usd_per_1m: dict[str, Any] | None = None,
    max_keyframes_per_rollout: int = 3,
    consolidate_winner: bool = True,
    allow_non_dev: bool = False,
    use_ctde_critic: bool = True,
) -> dict[str, Any]:
    """Score K population candidates via Surrogate Verifier, apply Elitist Promotion or Rollback, and update Ledger."""
    t0 = time.monotonic()
    croot = Path(candidates_dir).expanduser().resolve()
    out_dir = Path(output_bundle_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    hist_start = len(getattr(vlm, "history", []))

    plan_path = croot / "population_plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else {}
    elite_dir = croot / "cand_0_elite"
    if not elite_dir.is_dir():
        raise FileNotFoundError(f"Expected elite anchor directory `cand_0_elite` under {croot}")
    elite_bundle = load_role_skill_bundle(elite_dir)
    prev_ver = str(elite_bundle.manifest.get("version") or plan.get("parent_version") or "v0")
    next_ver = _next_version_label(prev_ver)
    embodiment = str(elite_bundle.manifest.get("embodiment_detected") or "unknown")
    bname = out_dir.name

    rubric_path = elite_dir / "physical_rubric.json"
    rubric_raw = json.loads(rubric_path.read_text(encoding="utf-8")) if rubric_path.is_file() else {}
    rubric_checks: list[dict[str, Any]] = list(
        rubric_raw.get("checks") if isinstance(rubric_raw, dict) else elite_bundle.physical_rubric
    )
    occlusion_queue: list[dict[str, Any]] = list(
        rubric_raw.get("tactile_verification_queue") or []
    ) if isinstance(rubric_raw, dict) else []
    escalation_log: list[dict[str, Any]] = list(
        rubric_raw.get("escalation_log") or []
    ) if isinstance(rubric_raw, dict) else []
    ledger = load_evolution_ledger(ledger_path, fallback_bundle_dir=elite_dir)

    # 1. Load & sanitize all rollouts per candidate (strict dev-only guardrail!)
    cand_rollouts: dict[str, list[SanitizedRollout]] = {}
    all_rollouts: list[SanitizedRollout] = []
    all_discovered_tdirs: list[Path] = []
    for cid, rdirs in sorted(candidate_rollout_dirs.items()):
        tdirs = discover_trial_dirs(rdirs)
        all_discovered_tdirs.extend(tdirs)
        ros = [
            load_sanitized_rollout(
                td,
                rollout_id=f"{cid}_R{i + 1}_{td.parent.name}",
                use_opaque_oracle=use_opaque_oracle,
                max_keyframes=max_keyframes_per_rollout,
            )
            for i, td in enumerate(tdirs)
        ]
        if ros:
            cand_rollouts[cid] = ros
            all_rollouts.extend(ros)

    if not all_rollouts:
        raise FileNotFoundError(f"No rollouts found across candidates: {candidate_rollout_dirs}")
    dev_audit = validate_dev_only_rollouts(all_discovered_tdirs, allow_non_dev=allow_non_dev)

    # 2. Informationally Isolated Physical Surrogate Verifier across ALL candidate rollouts (concurrent offline)
    print(
        f"[pop-select] Verifying {len(all_rollouts)} rollout(s) across {len(cand_rollouts)} candidate(s) (zero sub-stage oracle)...",
        flush=True,
    )
    rubric_json_str = json.dumps(rubric_checks, indent=2, ensure_ascii=False)

    cand_verifier_system = (
        f"{SURROGATE_VERIFIER_SYSTEM_PROMPT}\n\n"
        f"【Task Instruction】{task_instruction}\n\n"
        f"【Observable Physical Verification Rubric】\n{rubric_json_str}"
    )

    def _verify_cand_rollout(ro: SanitizedRollout) -> dict[str, Any]:
        v_user = (
            f"【Observable Rollout Evidence (zero hidden oracle flags)】\n{format_verifier_digest(ro)}\n\n"
            "Evaluate EVERY check in the rubric strictly from the attested sensor telemetry and attached keyframes."
        )
        verdict = vlm.call_tool(
            agent_name="surrogate_verifier",
            system_prompt=cand_verifier_system,
            user_text=v_user,
            images_png=ro.keyframe_pngs,
            tool_schema=SURROGATE_VERIFIER_SCHEMA,
        )
        chk_res = verdict.get("check_results") or []
        hard_checks = [c for c in chk_res if str(c.get("severity", "hard")).lower() == "hard"]
        if hard_checks and any(c.get("status") != "attested_pass" for c in hard_checks):
            verdict["surrogate_pass"] = False
        return verdict

    verdicts: dict[str, dict[str, Any]] = _run_vlm_batch(
        [(r.rollout_id, (lambda ro=r: _verify_cand_rollout(ro))) for r in all_rollouts],
        vlm,
        max_workers=8,
    )

    # 2b. Verifier Test Escalation on any false positive
    false_positives = [
        r for r in all_rollouts
        if bool(verdicts[r.rollout_id].get("surrogate_pass")) and r.opaque_success is False
    ]
    escalations_this_epoch: list[dict[str, Any]] = []
    if false_positives:
        fp_r = false_positives[0]
        esc_user = (
            f"【Task Instruction】{task_instruction}\n\n"
            f"【Current Observable Physical Rubric (passed falsely)】\n{json.dumps(rubric_checks, indent=2, ensure_ascii=False)}\n\n"
            f"【False-Positive Rollout Observable Trace (external black-box terminal outcome = 0 / FAIL)】\n"
            f"{format_verifier_digest(fp_r)}\n\n"
            "Identify what observable physical gap caused the current rubric to falsely accept this rollout, "
            "and emit strictly observable `hard` check additions or tightenings."
        )
        esc_out = vlm.call_tool(
            agent_name="rubric_escalator",
            system_prompt=RUBRIC_ESCALATOR_SYSTEM_PROMPT,
            user_text=esc_user,
            images_png=fp_r.keyframe_pngs[-1:] if fp_r.keyframe_pngs else [],
            tool_schema=RUBRIC_ESCALATOR_SCHEMA,
        )
        rubric_checks = _apply_rubric_escalation(rubric_checks, esc_out)
        esc_rec = {"epoch_version": next_ver, "trigger_rollout": fp_r.rollout_id, **esc_out}
        escalations_this_epoch.append(esc_rec)
        escalation_log.append(esc_rec)
        for fpr in false_positives:
            verdicts[fpr.rollout_id]["surrogate_pass"] = False

    # 3. Leaderboard & Strict Elitist Gate (Promote Winner vs Rollback to Elite!)
    leaderboard: list[dict[str, Any]] = []
    for cid, ros in cand_rollouts.items():
        m = _candidate_observable_metrics(ros, verdicts, use_opaque_oracle=use_opaque_oracle)
        cdir = croot / cid
        hyp_p = cdir / "hypothesis.json"
        hyp = json.loads(hyp_p.read_text(encoding="utf-8")) if hyp_p.is_file() else {}
        leaderboard.append({
            "candidate_id": cid,
            "is_elite_anchor": cid == "cand_0_elite",
            "bundle_dir": str(cdir),
            "hypothesis": hyp,
            **m,
        })
    leaderboard.sort(key=lambda x: tuple(x["score_tuple"]), reverse=True)
    for rank_i, row in enumerate(leaderboard, 1):
        print(
            f"  [leaderboard #{rank_i}] {row['candidate_id']}: opaque_sr={row['opaque_success_rate']:.2f} "
            f"prog={row['mean_surrogate_progress']:.2f} places={row['mean_completed_places']:.2f} "
            f"grasp={row['grasp_ok']}/{row['grasp_total']} ({row['grasp_success_rate']*100:.1f}%)",
            flush=True,
        )

    elite_row = next((x for x in leaderboard if x["is_elite_anchor"]), None)
    mut_rows = [x for x in leaderboard if not x["is_elite_anchor"]]
    best_mut = mut_rows[0] if mut_rows else None

    elite_beats_all = (
        elite_row is not None
        and (best_mut is None or tuple(best_mut["score_tuple"]) <= tuple(elite_row["score_tuple"]))
    )

    vt_diag = build_role_hotspot_diagnostics(all_rollouts, out_dir=out_dir, top_k=3)
    role_outputs: dict[str, Any] = {}

    if elite_beats_all:
        decision = "rollback_to_elite"
        winner_cid = "cand_0_elite"
        winner_bundle = elite_bundle
        print(
            f"[pop-select] ELITIST ROLLBACK: No mutated candidate strictly beat `cand_0_elite` "
            f"(elite={elite_row['score_tuple']} vs best_mut={best_mut['score_tuple'] if best_mut else None}). "
            "Preserving elite skills verbatim and logging all failed mutations to Eliminated Ledger!",
            flush=True,
        )
        for fname, layer, raw_md in (
            ("planner_skill.md", "compiled_planner", elite_bundle.planner_skill),
            ("thumb_skill.md", "compiled_thumb", elite_bundle.thumb_skill),
            ("four_finger_skill.md", "compiled_four_fingers", elite_bundle.four_finger_skill),
        ):
            (out_dir / fname).write_text(
                _with_frontmatter(
                    raw_md,
                    layer=layer,
                    bundle_name=bname,
                    task_name=task_name,
                    embodiment=embodiment,
                    version=next_ver,
                    parent_bundle=str(elite_dir),
                ),
                encoding="utf-8",
            )
        # Record every non-improving mutation into Eliminated Ledger
        for mr in mut_rows:
            roles_h = (mr.get("hypothesis") or {}).get("roles") or {}
            rate_s = f"prog={mr['mean_surrogate_progress']:.2f}, grasp={mr['grasp_ok']}/{mr['grasp_total']}"
            for rk in ("planner", "thumb", "four_fingers"):
                rh = roles_h.get(rk) or {}
                if rh.get("hypothesis"):
                    _merge_eliminated_entries(
                        ledger,
                        role=rk,
                        epoch_label=next_ver,
                        new_entries=[{
                            "target": f"{mr['candidate_id']}",
                            "failed_band": str(rh.get("hypothesis")),
                            "empirical_rate": rate_s,
                            "reason": f"Did not beat elite anchor ({mr['score_tuple']} <= {elite_row['score_tuple']}).",
                        }],
                    )
    else:
        assert best_mut is not None
        decision = "promote_and_consolidate" if consolidate_winner else "promote_winner_direct"
        winner_cid = str(best_mut["candidate_id"])
        winner_bundle = load_role_skill_bundle(best_mut["bundle_dir"])
        print(
            f"[pop-select] PROMOTING `{winner_cid}` ({best_mut['score_tuple']} > elite {elite_row['score_tuple'] if elite_row else None})!",
            flush=True,
        )
        # Record strictly worse mutated candidates into Eliminated Ledger
        for mr in mut_rows[1:]:
            if tuple(mr["score_tuple"]) < tuple(best_mut["score_tuple"]):
                roles_h = (mr.get("hypothesis") or {}).get("roles") or {}
                rate_s = f"prog={mr['mean_surrogate_progress']:.2f}, grasp={mr['grasp_ok']}/{mr['grasp_total']}"
                for rk in ("planner", "thumb", "four_fingers"):
                    rh = roles_h.get(rk) or {}
                    if rh.get("hypothesis"):
                        _merge_eliminated_entries(
                            ledger,
                            role=rk,
                            epoch_label=next_ver,
                            new_entries=[{
                                "target": f"{mr['candidate_id']}",
                                "failed_band": str(rh.get("hypothesis")),
                                "empirical_rate": rate_s,
                                "reason": f"Outperformed by {winner_cid} ({mr['score_tuple']} < {best_mut['score_tuple']}).",
                            }],
                        )

        if consolidate_winner:
            win_ros = cand_rollouts[winner_cid]
            lose_ros = [r for cid, ros in cand_rollouts.items() if cid != winner_cid for r in ros]
            pop_ctde_critic: dict[str, Any] | None = None
            if use_ctde_critic:
                pop_ctde_critic = _run_ctde_joint_critic(
                    vlm=vlm,
                    task_name=task_name,
                    task_instruction=task_instruction,
                    prev_ver=prev_ver,
                    contrast_mode="population_winner_vs_peers",
                    parent_bundle=winner_bundle,
                    winners=win_ros,
                    losers=lose_ros[:4],
                    verdicts=verdicts,
                    vt_diag=vt_diag,
                    ledger=ledger,
                )
            role_specs = (
                ("planner", "compiled_planner", winner_bundle.planner_skill, format_planner_trajectory_view),
                ("thumb", "compiled_thumb", winner_bundle.thumb_skill, format_thumb_trajectory_view),
                ("four_fingers", "compiled_four_fingers", winner_bundle.four_finger_skill, format_four_finger_trajectory_view),
            )
            cons_tasks: list[tuple[str, Callable[[], dict[str, Any]]]] = []
            for role_key, layer_name, cur_md, fmt_fn in role_specs:
                w_blocks = [fmt_fn(r, verdicts[r.rollout_id]) for r in win_ros]
                l_blocks = [fmt_fn(r, verdicts[r.rollout_id]) for r in lose_ros[:4]]
                open_occ = [
                    q for q in occlusion_queue
                    if q.get("role") == role_key and q.get("evidence_status") == "occluded_hypothesis"
                ]
                occ_block = (
                    f"\n【Open Visually-Occluded Hypotheses】\n{json.dumps(open_occ, indent=2, ensure_ascii=False)}\n"
                    if open_occ
                    else ""
                )
                rdiag = vt_diag.get(role_key) or {}
                ctde_block = _format_ctde_directive_for_role(pop_ctde_critic, role_key)
                user_txt = (
                    f"【Task】{task_name}: {task_instruction}\n"
                    f"【Population Winner Selected】`{winner_cid}` beat elite & peer candidates!\n\n"
                    f"【Winning Candidate Private Skill ({role_key})】\n{cur_md}\n"
                    f"{ctde_block}"
                    f"\n{rdiag.get('text', '')}\n"
                    f"{_format_ledger_for_role(ledger, role_key)}"
                    f"{occ_block}\n"
                    f"【WINNING CANDIDATE ROLLOUTS (G+) — {role_key} view ONLY】\n" + "\n\n".join(w_blocks)
                    + f"\n\n【LOSING CANDIDATE ROLLOUTS (G-) — {role_key} view ONLY】\n" + "\n\n".join(l_blocks)
                    + "\n\nConsolidate the winning candidate's proven improvements, upgrade any tactile-attested occluded hypotheses, "
                    "and emit the concise promoted private skill Markdown (do NOT weaken what made the winner win!)."
                )
                imgs_for_role = list(rdiag.get("images_png") or [])
                cons_tasks.append((
                    role_key,
                    (lambda rk=role_key, ut=user_txt, ims=imgs_for_role: vlm.call_tool(
                        agent_name=f"tf_grpo_{rk}",
                        system_prompt=_role_grpo_system_prompt(rk),
                        user_text=ut,
                        images_png=ims,
                        tool_schema=_TF_GRPO_EDIT_SCHEMA,
                    )),
                ))

            role_outputs = _run_vlm_batch(cons_tasks, vlm, max_workers=3)
            for role_key, layer_name, cur_md, _ in role_specs:
                out = role_outputs[role_key]
                _merge_eliminated_entries(
                    ledger, role=role_key, epoch_label=next_ver, new_entries=list(out.get("newly_eliminated_hypotheses") or [])
                )
                if role_key in ("thumb", "four_fingers"):
                    occlusion_queue = _update_occlusion_queue(
                        occlusion_queue, role_key, list(out.get("resolved_occluded_hypotheses") or [])
                    )
                updated_body = str(out.get("updated_skill_markdown") or "").strip()
                if not updated_body:
                    raise RuntimeError(
                        f"[pop-select] Role `{role_key}` returned empty `updated_skill_markdown` "
                        f"(keys={list(out.keys())}); refusing silent fallback."
                    )
                fname = {"planner": "planner_skill.md", "thumb": "thumb_skill.md", "four_fingers": "four_finger_skill.md"}[role_key]
                (out_dir / fname).write_text(
                    _with_frontmatter(
                        updated_body,
                        layer=layer_name,
                        bundle_name=bname,
                        task_name=task_name,
                        embodiment=embodiment,
                        version=next_ver,
                        parent_bundle=str(winner_bundle.bundle_dir),
                    ),
                    encoding="utf-8",
                )
        else:
            for fname, layer, raw_md in (
                ("planner_skill.md", "compiled_planner", winner_bundle.planner_skill),
                ("thumb_skill.md", "compiled_thumb", winner_bundle.thumb_skill),
                ("four_finger_skill.md", "compiled_four_fingers", winner_bundle.four_finger_skill),
            ):
                (out_dir / fname).write_text(
                    _with_frontmatter(
                        raw_md,
                        layer=layer,
                        bundle_name=bname,
                        task_name=task_name,
                        embodiment=embodiment,
                        version=next_ver,
                        parent_bundle=str(winner_bundle.bundle_dir),
                    ),
                    encoding="utf-8",
                )

    # Preserve keyframes & write rubric, ledger, selection report, manifest
    parent_kf = elite_dir / "keyframes"
    if parent_kf.is_dir() and not (out_dir / "keyframes").exists():
        try:
            shutil.copytree(parent_kf, out_dir / "keyframes")
        except Exception:
            pass

    new_rubric_payload = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": next_ver,
        "parent_bundle": str(winner_bundle.bundle_dir),
        "source_video": elite_bundle.manifest.get("source_video", ""),
        "embodiment_detected": embodiment,
        "checks": rubric_checks,
        "tactile_verification_queue": occlusion_queue,
        "escalation_log": escalation_log,
    }
    (out_dir / "physical_rubric.json").write_text(
        json.dumps(new_rubric_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    ledger.setdefault("elite_history", []).append({
        "version": next_ver,
        "decision": decision,
        "selected_candidate": winner_cid,
        "score_tuple": (elite_row if elite_beats_all else best_mut)["score_tuple"],
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    save_evolution_ledger(ledger, out_dir / "evolution_ledger.json", Path(ledger_path) if ledger_path else None)

    recs = getattr(vlm, "history", [])[hist_start:]
    usage = summarize_usage(recs, pricing_usd_per_1m)
    open_occ_after = [q for q in occlusion_queue if q.get("evidence_status") == "occluded_hypothesis"]
    attested_occ_after = [
        q for q in occlusion_queue if q.get("evidence_status") in ("tactile_attested", "tactile_refuted_and_updated")
    ]
    sel_report = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": next_ver,
        "decision": decision,
        "selected_candidate": winner_cid,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_time_s": round(time.monotonic() - t0, 2),
        "leaderboard": leaderboard,
        "failure_hotspots": vt_diag.get("hotspots") or [],
        "diagnostic_sheets": {rk: (vt_diag.get(rk) or {}).get("image_paths") or [] for rk in ("planner", "thumb", "four_fingers")},
        "verifier_escalations": escalations_this_epoch,
        "role_evolution": role_outputs,
        "eliminated_count": len(ledger.get("eliminated_hypotheses") or []),
        "token_usage": usage,
    }
    (out_dir / "population_selection_report.json").write_text(
        json.dumps(sel_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    manifest = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": next_ver,
        "parent_bundle": str(winner_bundle.bundle_dir),
        "population_decision": decision,
        "selected_candidate": winner_cid,
        "dev_only_verified": dev_audit["dev_only_verified"],
        "dev_source_audit": dev_audit,
        "created_at": sel_report["created_at"],
        "wall_time_s": sel_report["wall_time_s"],
        "model": getattr(vlm, "model", "unknown"),
        "source_video": elite_bundle.manifest.get("source_video", ""),
        "embodiment_detected": embodiment,
        "num_rubric_checks": len(rubric_checks),
        "num_verifier_escalations": len(escalation_log),
        "num_occluded_hypotheses": len(open_occ_after),
        "num_tactile_attested_resolutions": len(attested_occ_after),
        "num_eliminated_hypotheses": len(ledger.get("eliminated_hypotheses") or []),
        "token_usage": usage,
        "files": {
            "planner_skill": "planner_skill.md",
            "thumb_skill": "thumb_skill.md",
            "four_finger_skill": "four_finger_skill.md",
            "physical_rubric": "physical_rubric.json",
            "population_selection_report": "population_selection_report.json",
            "evolution_ledger": "evolution_ledger.json",
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[pop-select] DONE! {decision} -> `{bname}` ({next_ver}) | winner={winner_cid} | "
        f"eliminated_ledger={len(ledger.get('eliminated_hypotheses') or [])} | {format_usage_brief(usage)}",
        flush=True,
    )
    return manifest
