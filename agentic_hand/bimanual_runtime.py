"""Unified Task-Agnostic Bimanual Agentic Harness (Planner -> Thumb <-> Four-Finger -> Verify -> L1).

Single general harness shared across ALL bimanual Bench2Dex tasks (articulated appliances,
container loading, multi-object tabletop arrangement, etc.) with:
  - ZERO task-specific object IDs, coordinates, clamps, or action names in Python
  - ZERO privileged benchmark-evaluator (`official_stage_status`) leakage into any Agent or gate
  - Symmetric left/right dual-arm state tracking and 8 universal manipulation verbs:
      `open_door`, `close_door`, `grasp_object`, `reorient_held`,
      `move_held`, `place_object`, `release_and_retract`, `retract_arm`
  - Full 3-layer Skill composition (`task -> general -> primitive`) via SkillManager
  - Disjoint bilateral intra-hand negotiation (`Thumb Agent <-> Four-Finger Agent`)
"""

from __future__ import annotations

import json
import math
import re
import time
from pathlib import Path
from typing import Any

from .bilateral_negotiation import (
    FOUR_FINGER_AGENT_PROMPT,
    FOUR_FINGERS_GRASP_SCHEMA,
    THUMB_AGENT_PROMPT,
    THUMB_GRASP_SCHEMA,
    evaluate_contact_belief_violations,
    run_bilateral_negotiation,
    run_in_contact_tactile_equilibrium,
)
from .bimanual_primitives import (
    BimanualPrimitives,
    _articulation_joint_rad,
    _finger_forces,
    _flat_open_hand_deg,
    _is_open_hand_self_collision_only,
    _is_thumb_self_collision_only,
    _lock_preload_deg,
    _object_horiz_radius_m,
    _phalange_breakdown,
    _scene_max_top_z,
    compose_wrist_offset,
    measure_wrist_offset,
    yaw_top_down_quat,
)
from .kinematics import quat_to_rotmat, rotmat_to_quat
from .l1_contract import L1_LIMITS, clamp_with_log, render_l1_contract
from .llm_client import OpenAICompatibleVLM, format_usage_brief, summarize_usage
from .perception import (
    PIL_AVAILABLE,
    compose_annotated_dual_view_png,
    compose_bimanual_planner_triple_view_png,
    overlay_world_x_ruler_on_png,
)
from .protocol import HardwareRPCClient
from .runtime import _append_jsonl, build_run_meta
from .sdk_spec import FOUR_FINGER_NAMES, HardwareObservation
from .skill_manager import RoleSkillBundle, SKILL_MODES, SkillManager, load_role_skill_bundle
from .timeline_viz import render_tactile_timeline


UNIVERSAL_ACTIONS = (
    "open_door",
    "close_door",
    "grasp_object",
    "reorient_held",
    "move_held",
    "place_object",
    "release_and_retract",
    "retract_arm",
)

_ACTION_PRIMITIVE_SKILL = {
    "open_door": "approach",
    "close_door": "approach",
    "grasp_object": "grasp",
    "reorient_held": "lift",
    "move_held": "lift",
    "place_object": "place_release",
    "release_and_retract": "place_release",
    "retract_arm": "approach",
}


def build_bimanual_planner_schema(object_ids: list[str]) -> dict[str, Any]:
    """Build the universal task-agnostic Planner tool schema parameterized by config object IDs."""
    obj_prop: dict[str, Any] = {
        "type": "string",
        "description": "Target scene object ID for this action (required for open_door, close_door, grasp_object, reorient_held, move_held, place_object).",
    }
    cont_prop: dict[str, Any] = {
        "type": "string",
        "description": "Optional destination container object ID for `place_object` when placing/dropping relative to a container's live center.",
    }
    if object_ids:
        obj_prop["enum"] = list(object_ids)
        cont_prop["enum"] = list(object_ids)

    return {
        "type": "function",
        "function": {
            "name": "dispatch_bimanual_skill",
            "description": (
                "Top-down 3-layer Skill dispatch (task_skill -> general_skill -> primitive_skill) "
                "selecting ONE universal dual-arm action, spatial targets, and briefs for the "
                "Thumb Agent and Four-Finger Agent."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reasoning": {
                        "type": "string",
                        "description": "Visual + observable 3D geometry + tactile reasoning for this step.",
                    },
                    "task_skill": {
                        "type": "string",
                        "description": "Top-layer task skill name from catalog (or `none`).",
                    },
                    "general_skill": {
                        "type": "string",
                        "description": "Mid-layer general manipulation skill (e.g. ellipsoid_pinch, rim_pinch, side_rim_pinch, cylindrical_grasp, spherical_wrap, bimanual_coop, none).",
                    },
                    "primitive_skill": {
                        "type": "string",
                        "enum": ["approach", "grasp", "lift", "place_release"],
                        "description": "Bottom-layer atomic motor skill card.",
                    },
                    "stage": {
                        "type": "string",
                        "description": "Concise label of the current high-level phase (e.g. '01_open_door', '02_load_item', '03_place_container', '04_close_door').",
                    },
                    "arm": {
                        "type": "string",
                        "enum": ["left", "right", "both"],
                        "description": "Active robot arm (`left` or `right`; `both` allowed for `retract_arm`).",
                    },
                    "action": {
                        "type": "string",
                        "enum": list(UNIVERSAL_ACTIONS),
                        "description": (
                            "Universal bimanual motor action: "
                            "`open_door` / `close_door` (articulated hinged door); "
                            "`grasp_object` (approach + 100Hz tactile grasp + lift); "
                            "`reorient_held` (slow in-hand wrist leveling without releasing); "
                            "`move_held` (closed-loop translation of currently held object); "
                            "`place_object` (carry currently held object to target coordinates or target_container_id, release gently, and retract); "
                            "`release_and_retract` (flat-finger release in place + relative vertical clear + relative -y pull-out + retract); "
                            "`retract_arm` (safe high retraction + brief settle)."
                        ),
                    },
                    "object_id": obj_prop,
                    "target_container_id": cont_prop,
                    "affordance": {
                        "type": "string",
                        "enum": ["top_center", "near_rim", "near_right_rim"],
                        "description": "Grasp region for `grasp_object`: `top_center` for solid/compact/elongated objects; `near_rim` (0 deg) or `near_right_rim` (side rim) for open container rims.",
                    },
                    "move_mode": {
                        "type": "string",
                        "enum": ["relative", "absolute"],
                        "description": "For `move_held`: `relative` moves by (dx_cm, dy_cm, dz_cm) from current grasp point; `absolute` moves hand grasp point to world (target_x_cm, target_y_cm, target_z_cm).",
                    },
                    "dx_cm": {
                        "type": "number",
                        "description": "Optional relative X offset/delta in cm: for `move_held` (`relative`), OR for `place_object` ONLY when using `target_container_id` WITHOUT `(target_x_cm, target_y_cm)` (MUTUALLY EXCLUSIVE with `target_x_cm/target_y_cm`!).",
                    },
                    "dy_cm": {
                        "type": "number",
                        "description": "Optional relative Y offset/delta in cm: for `move_held` (`relative`), `release_and_retract` pull-out (e.g. -28 cm), OR `place_object` ONLY when using `target_container_id` WITHOUT `(target_x_cm, target_y_cm)` (MUTUALLY EXCLUSIVE with `target_x_cm/target_y_cm`!).",
                    },
                    "dz_cm": {
                        "type": "number",
                        "description": "Optional relative Z offset/delta in cm (for `move_held`, `reorient_held`, `place_object`, or post-release vertical clearance for `release_and_retract`).",
                    },
                    "target_x_cm": {
                        "type": "number",
                        "description": "Optional world X (cm): for `place_object`, desired absolute OBJECT CENTER X (OMIT `dx_cm/dy_cm` when using this!); for `move_held` (`absolute`), desired HAND grasp-point X. OMIT when unused — NEVER pass 0 as a placeholder.",
                    },
                    "target_y_cm": {
                        "type": "number",
                        "description": "Optional world Y (cm): for `place_object`, desired absolute OBJECT CENTER Y (OMIT `dx_cm/dy_cm` when using this!); for `move_held` (`absolute`), desired HAND grasp-point Y. OMIT when unused — NEVER pass 0 as a placeholder.",
                    },
                    "target_z_cm": {
                        "type": "number",
                        "description": "Optional world Z (cm): for `place_object`, desired world Z of the held object's BOTTOM (base) at release; for `move_held` (`absolute`), desired HAND grasp-point Z (> 75 cm). OMIT when unused — NEVER pass 0 as a placeholder.",
                    },
                    "arc_radius_cm": {
                        "type": "number",
                        "description": "Optional for `open_door` / `close_door`: hinge-to-contact radius (cm) along the door panel.",
                    },
                    "sweep_start_deg": {
                        "type": "number",
                        "description": "Optional for `open_door` / `close_door`: starting hinge sweep angle (deg).",
                    },
                    "sweep_end_deg": {
                        "type": "number",
                        "description": "Optional for `open_door` / `close_door`: ending hinge sweep angle (deg).",
                    },
                    "contact_z_offset_cm": {
                        "type": "number",
                        "description": "Optional for `open_door` / `close_door`: vertical contact height offset (cm) relative to the appliance top `z_max`.",
                    },
                    "thumb_brief": {
                        "type": "string",
                        "description": "Subtask instruction to the Thumb Agent for this round.",
                    },
                    "fingers_brief": {
                        "type": "string",
                        "description": "Subtask instruction to the Four-Finger Agent for this round.",
                    },
                },
                "required": [
                    "reasoning",
                    "task_skill",
                    "general_skill",
                    "primitive_skill",
                    "stage",
                    "arm",
                    "action",
                    "thumb_brief",
                    "fingers_brief",
                ],
            },
        },
    }


PLANNER_SYSTEM_PROMPT = (
    """You are the high-level Planner Agent in a training-free hierarchical 3-Agent Dexterous Hand framework (Planner -> Thumb Agent <-> Four-Finger Agent -> Verify -> L1 Tactile/Kinematics Primitives) controlling a dual-arm UR5 + ShadowHand robot.

Every round you receive ONLY observable multi-modal robot state (zero ground-truth evaluator flags):
- Triple-view RGB image (`OVERVIEW` with calibrated world-X ruler in cm, `L-WRIST`, `R-WRIST`)
- 3D bounding boxes, centers, dimensions, orientations/tilts, and articulated joint angles of tracked scene objects
- Both arms' 3D grasp-point poses, currently held objects, relative hand-to-object vectors, held wrist offsets, and 5-finger tactile forces

Every round call `dispatch_bimanual_skill` with:
1. A 3-layer Skill chain (`task_skill -> general_skill -> primitive_skill`) chosen from the Skill Catalog.
2. ONE atomic universal action (`open_door`, `close_door`, `grasp_object`, `reorient_held`, `move_held`, `place_object`, `release_and_retract`, or `retract_arm`) plus all spatial targets decided from the live images + 3D geometry.
3. Concise `thumb_brief` and `fingers_brief` to coordinate the bilateral Thumb Agent <-> Four-Finger Agent hand controller.

General closed-loop physical principles:
- Judge task progress yourself strictly from the live RGB images, observable 3D poses/tilts, articulated joint angles, and tactile forces.
- Grasp and place are atomic: call `grasp_object` first, verify a real lifted hold with active tactile contact, then call `reorient_held` (if tilted), `move_held` (for precision multi-step insertion into bounded cavities), or `place_object` (for carrying and setting an object down on a surface or into a container).
- Retract an arm cleanly before switching arms across the same workspace or before closing an articulated door.

"""
    + render_l1_contract("planner", compact=True)
)


def _detect_long_axis_local_idx(obj_info: dict[str, Any]) -> int:
    """Object-agnostic detection of which local axis (0=X, 1=Y, 2=Z) has the longest horizontal extent."""
    q = obj_info.get("root_quat_wxyz")
    he = obj_info.get("half_extents_w") or [0.05, 0.05, 0.05]
    if not q or len(q) != 4:
        return 0
    rot = quat_to_rotmat(q)
    best_i, best_score = 0, -1.0
    for k in range(3):
        ux, uy = rot[0][k], rot[1][k]
        if math.hypot(ux, uy) < 0.35:
            continue
        score = abs(ux) * float(he[0]) + abs(uy) * float(he[1])
        if score > best_score:
            best_score, best_i = score, k
    return best_i


def _long_axis_xy_deg(obj_info: dict[str, Any], local_idx: int) -> float:
    """Live horizontal long-axis yaw angle in (-90, +90] deg (0 = world X, +/-90 = world Y)."""
    q = obj_info.get("root_quat_wxyz")
    if not q or len(q) != 4:
        return 0.0
    rot = quat_to_rotmat(q)
    ux, uy = rot[0][local_idx], rot[1][local_idx]
    if math.hypot(ux, uy) < 1e-4:
        return 0.0
    ang = math.degrees(math.atan2(uy, ux))
    while ang > 90.0:
        ang -= 180.0
    while ang <= -90.0:
        ang += 180.0
    return round(ang, 1)


def _recommended_straddle_yaw_deg(long_axis_deg: float, arm: str = "left") -> float:
    """Optimal perpendicular wrist yaw for ShadowHand bilateral short-axis straddle in each UR5 arm's singularity-free envelope."""
    if arm == "right":
        lo, hi, pinch_off = -15.0, 45.0, 45.0
    else:
        lo, hi, pinch_off = -45.0, 15.0, 135.0
    ax = float(long_axis_deg)
    ideal_p = (ax + 90.0 - pinch_off) % 180.0
    ideal_f = ax % 180.0
    cands = [lo, hi]
    for base in (ideal_p, ideal_f):
        for shift in (-180.0, 0.0, 180.0):
            y = base + shift
            if lo <= y <= hi:
                cands.append(y)

    def _score(y: float) -> float:
        sf = abs(math.sin(math.radians((90.0 + y) - ax)))
        sp = abs(math.sin(math.radians((y + pinch_off) - ax)))
        return min(sf, 0.70) * 3.0 + sp

    return round(max(cands, key=_score), 1)


def _object_tilt_metrics(obj_info: dict[str, Any], upright_axis: str = "z") -> tuple[float, float, float]:
    """Return (tilt_deg, fwd_droop_deg, right_roll_deg) for an object's specified local upright axis."""
    q = obj_info.get("root_quat_wxyz")
    if not q or len(q) != 4:
        return 0.0, 0.0, 0.0
    rot = quat_to_rotmat(q)
    col = {"x": 0, "y": 1, "z": 2}.get(upright_axis.lower(), 2)
    nx, ny, nz = float(rot[0][col]), float(rot[1][col]), float(rot[2][col])
    tilt = math.degrees(math.acos(max(-1.0, min(1.0, nz))))
    pitch_fwd = math.degrees(math.atan2(ny, max(1e-6, abs(nz))))
    roll_right = math.degrees(math.atan2(nx, max(1e-6, abs(nz))))
    return tilt, pitch_fwd, roll_right


def _object_tilt_text(
    obj_info: dict[str, Any],
    upright_axis: str = "z",
    *,
    include_hint: bool = True,
    is_horizontal: bool = False,
) -> str:
    """Format object tilt magnitude, droop/roll components, and deadbanded direction+magnitude hint."""
    if is_horizontal:
        return "orientation=horizontal (rests flat; no upright leveling needed)"
    tilt, pitch_fwd, roll_right = _object_tilt_metrics(obj_info, upright_axis)
    hint = ""
    if include_hint and tilt >= 6.0:
        if pitch_fwd >= 6.0:
            p_dir = f"INCREASE (+~{abs(pitch_fwd):.0f}deg)"
        elif pitch_fwd <= -6.0:
            p_dir = f"DECREASE (-~{abs(pitch_fwd):.0f}deg)"
        else:
            p_dir = "hold"
        if roll_right >= 6.0:
            r_dir = f"INCREASE (+~{abs(roll_right):.0f}deg)"
        elif roll_right <= -6.0:
            r_dir = f"DECREASE (-~{abs(roll_right):.0f}deg)"
        else:
            r_dir = "hold"
        hint = f" | to level: wrist_pitch {p_dir}, wrist_roll {r_dir}"
    return f"tilt={tilt:.1f}deg (fwd_droop={pitch_fwd:+.1f}deg, right_roll={roll_right:+.1f}deg){hint}"


def _parse_tilt_deg(tilt_text: Any) -> float | None:
    m = re.search(r"tilt=([0-9]+(?:\.[0-9]+)?)deg", str(tilt_text or ""))
    return float(m.group(1)) if m else None


def _point_to_segment_2d_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    """Pure 2D Euclidean distance from point (px, py) to segment (ax, ay)-(bx, by)."""
    vx, vy = bx - ax, by - ay
    l2 = vx * vx + vy * vy
    if l2 < 1e-9:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / l2))
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _resolve_held_move_target(
    gp: list[float], args: dict[str, Any]
) -> tuple[float, float, float, str, bool]:
    """Resolve `move_held` target safely without zero-placeholder clobbering."""
    mode_raw = str(args.get("move_mode") or "").strip().lower()
    dx = float(args.get("dx_cm") or 0.0) / 100.0
    dy = float(args.get("dy_cm") or 0.0) / 100.0
    dz = float(args.get("dz_cm") or 0.0) / 100.0
    has_delta = max(abs(dx), abs(dy), abs(dz)) > 1e-6

    raw_tx = float(args["target_x_cm"]) if args.get("target_x_cm") is not None else None
    raw_ty = float(args["target_y_cm"]) if args.get("target_y_cm") is not None else None
    raw_tz = float(args["target_z_cm"]) if args.get("target_z_cm") is not None else None
    provided = [v for v in (raw_tx, raw_ty, raw_tz) if v is not None]
    all_targets_zero = bool(provided) and all(abs(v) < 1e-6 for v in provided)
    origin_placeholder = (
        raw_tx is not None
        and raw_ty is not None
        and raw_tz is not None
        and abs(raw_tx) < 1e-6
        and abs(raw_ty) < 1e-6
        and abs(raw_tz) < 1e-6
    )

    ignored_zero = False
    if mode_raw == "relative":
        if provided:
            ignored_zero = True
        raw_tx = raw_ty = raw_tz = None
        mode_used = "relative"
    elif (has_delta and all_targets_zero) or origin_placeholder:
        raw_tx = raw_ty = raw_tz = None
        ignored_zero = True
        mode_used = "relative"
    else:
        if raw_tz is not None and raw_tz <= 10.0:
            raw_tz = None
            ignored_zero = True
        mode_used = "absolute" if any(v is not None for v in (raw_tx, raw_ty, raw_tz)) else "relative"

    tx = (raw_tx / 100.0 if raw_tx is not None else gp[0]) + dx
    ty = (raw_ty / 100.0 if raw_ty is not None else gp[1]) + dy
    tz = (raw_tz / 100.0 if raw_tz is not None else gp[2]) + dz
    return tx, ty, tz, mode_used, ignored_zero


def _attempt_history_text(
    trace: list[dict[str, Any]],
    action: str,
    obj_id: str,
    max_n: int = 6,
    *,
    role: str = "shared",
) -> str:
    """Compact per-attempt history scoped by agent role so private tactile forces NEVER leak across agents.

    - `role == "thumb"`: thumb-owned parameters + thumb force ONLY (zero I/M/R/L forces or cross-side `full_contact`).
    - `role == "four_fingers"`: 4F-owned parameters + I/M/R/L forces ONLY (zero thumb force or cross-side `full_contact`).
    - `role == "shared"`: full 5-finger forces & full parameters (symmetric ablation when `private_tactile=False`).
    """
    fam = ("reorient_held", "move_held") if action in ("reorient_held", "move_held") else (action,)
    rows: list[str] = []
    for t in trace:
        if t.get("action") not in fam:
            continue
        if obj_id and t.get("object_id") and t.get("object_id") != obj_id:
            continue
        info = t.get("info") or {}
        if info.get("verify_rejected"):
            continue
        neg = info.get("negotiated") or {}
        fp = neg.get("fine_params") or {}
        r_idx = t.get("round")
        if t["action"] in ("reorient_held", "move_held"):
            ro = info.get("reorient") or {}
            wf = ro.get("from_deg")
            wn = info.get("wrist_offset_now_deg")
            delta_s = (
                f"Δwrist(p={wn[0]-wf[0]:+.1f},r={wn[1]-wf[1]:+.1f})"
                if (wf and wn)
                else f"wrist(p={fp.get('wrist_pitch_deg')},r={fp.get('wrist_roll_deg')})"
            )
            tb = str(info.get("tilt_before") or "").split(" |")[0]
            ta = str(info.get("tilt_after") or "").split(" |")[0]
            extra = f" ik_err={info['ik_err_cm']}cm tgt_z={info['target_w'][2]*100:.1f}cm" if info.get("target_w") else ""
            if role == "thumb":
                rows.append(f"  R{r_idx} {t['action']}({t.get('object_id')}): {delta_s} -> {tb} => {ta}{extra}")
            elif role == "four_fingers":
                rows.append(f"  R{r_idx} {t['action']}({t.get('object_id')}): hold+={fp.get('hold_tighten_deg')} -> {tb} => {ta}{extra}")
            else:
                rows.append(f"  R{r_idx} {t['action']}({t.get('object_id')}): {delta_s} hold+={fp.get('hold_tighten_deg')} -> {tb} => {ta}{extra}")
        else:
            pfc = fp.get("per_finger_clamp_n") if isinstance(fp.get("per_finger_clamp_n"), dict) else {}
            res: list[str] = []
            if info.get("z_lifted_cm") is not None:
                res.append(f"lift={info['z_lifted_cm']}cm")
            if info.get("ik_desc_err_cm") is not None:
                res.append(f"desc_err={info['ik_desc_err_cm']}cm")
            if role == "shared" and info.get("full_contact") is not None:
                res.append(f"full={info['full_contact']}")
            elif role == "four_fingers" and info.get("engaged_opposing_fingers") is not None:
                res.append(f"engaged_4F={info['engaged_opposing_fingers']}")
            if info.get("tilt_after"):
                res.append(str(info["tilt_after"]).split(" |")[0])
            forces = (t.get("left_forces") if t.get("arm") == "left" else t.get("right_forces")) or {}
            if role == "thumb":
                th_f_cmd = pfc.get("thumb", neg.get("clamp_force_n"))
                p_s = (
                    f"opp={neg.get('thumb_opposition_deg')} F_th={th_f_cmd} "
                    f"d={fp.get('grasp_depth_cm')} in={fp.get('radial_inward_cm')} "
                    f"lat={fp.get('lateral_shift_cm')} rim={fp.get('rim_angle_deg')}"
                )
                th_force = round(float(forces.get("thumb", 0.0)), 2)
                rows.append(f"  R{r_idx} {t['action']}({t.get('object_id')}) [{p_s}] -> {' '.join(res)} thumb_force={th_force}N")
            elif role == "four_fingers":
                ff_f_cmd = {f: pfc[f] for f in FOUR_FINGER_NAMES if f in pfc}
                p_s = (
                    f"roles={neg.get('finger_roles')} F_4f={ff_f_cmd or neg.get('clamp_force_n')} "
                    f"spr={fp.get('finger_spread_deg')} bump={fp.get('preload_bump_deg')}"
                )
                ff_act = {f: round(float(forces.get(f, 0.0)), 2) for f in FOUR_FINGER_NAMES if float(forces.get(f, 0.0)) >= 0.3}
                rows.append(f"  R{r_idx} {t['action']}({t.get('object_id')}) [{p_s}] -> {' '.join(res)} 4F_forces={ff_act}")
            else:
                p_s = (
                    f"opp={neg.get('thumb_opposition_deg')} F={fp.get('per_finger_clamp_n') or neg.get('clamp_force_n')} "
                    f"spr={fp.get('finger_spread_deg')} d={fp.get('grasp_depth_cm')} in={fp.get('radial_inward_cm')} "
                    f"lat={fp.get('lateral_shift_cm')} rim={fp.get('rim_angle_deg')} bump={fp.get('preload_bump_deg')}"
                )
                f_act = {k: v for k, v in forces.items() if v >= 0.3}
                rows.append(f"  R{r_idx} {t['action']}({t.get('object_id')}) [{p_s}] -> {' '.join(res)} forces={f_act}")
    if not rows:
        return ""
    return "Earlier attempts of this action in THIS episode (learn what worked vs failed):\n" + "\n".join(rows[-max_n:]) + "\n"


def _wrist_limit_and_stall_warning(
    trace: list[dict[str, Any]],
    arm: str,
    wrist_offset: list[float],
    ori_err: float,
    has_held_ref: bool,
) -> str:
    """Detect wrist range saturation and consecutive non-improving reorient loops (generic L1 telemetry)."""
    if not has_held_ref:
        return ""
    cur_p, cur_r = float(wrist_offset[0]), float(wrist_offset[1])
    flags: list[str] = []
    if cur_p >= 43.0 or cur_p <= -13.0:
        flags.append(f"{arm} pitch={cur_p:+.1f}deg AT RANGE LIMIT")
    if cur_r >= 23.0 or cur_r <= -23.0:
        flags.append(f"{arm} roll={cur_r:+.1f}deg AT RANGE LIMIT")
    if ori_err > 3.0:
        flags.append(f"{arm} ori_err={ori_err:.1f}deg (possible joint limit)")

    consec: list[dict[str, Any]] = []
    for t in reversed(trace):
        info = t.get("info") or {}
        if info.get("verify_rejected"):
            continue
        if t.get("action") == "reorient_held" and t.get("arm") == arm:
            consec.append(info)
        else:
            break
    if len(consec) >= 2:
        tb_last = _parse_tilt_deg(consec[0].get("tilt_before"))
        ta_last = _parse_tilt_deg(consec[0].get("tilt_after"))
        tb_prev = _parse_tilt_deg(consec[1].get("tilt_before"))
        if tb_last is not None and ta_last is not None:
            last_imp = tb_last - ta_last
            net_imp = (tb_prev - ta_last) if tb_prev is not None else last_imp
            if last_imp < 3.0 and (net_imp < 5.0 or bool(flags)):
                flags.append(
                    f"REORIENT STALLED ({len(consec)} consecutive reorients; "
                    f"last tilt improvement {last_imp:+.1f}deg, now {ta_last:.1f}deg)"
                )
    if not flags:
        return ""
    return (
        "WARNING [" + "; ".join(flags) + "] — do NOT keep repeating saturated/stalled `reorient_held`; "
        "if tilt is manageable proceed cautiously, or lower gently and re-grasp more firmly."
    )


def _move_obstruction_warning(
    trace: list[dict[str, Any]],
    arm: str,
    has_held_ref: bool,
    full_contact: bool,
) -> str:
    """Detect collision/obstruction or consecutive stalled `move_held` calls (generic L1 telemetry)."""
    if not has_held_ref or not trace:
        return ""
    consec: list[dict[str, Any]] = []
    for t in reversed(trace):
        info = t.get("info") or {}
        if info.get("verify_rejected"):
            continue
        if t.get("action") == "move_held" and t.get("arm") == arm:
            consec.append(info)
        else:
            break
    if not consec:
        return ""
    flags: list[str] = []
    if consec[0].get("obstruction_suspected"):
        flags.append(
            f"OBSTRUCTION DETECTED on last {arm} move (obj_delta_cm={consec[0].get('obj_delta_cm')}, "
            f"ik_err={consec[0].get('ik_err_cm')}cm)"
        )
    if not full_contact:
        flags.append(f"OPPOSING FINGER CONTACT LOST on {arm} hand (full_contact=NO)")
    if len(consec) >= 2:
        d0 = consec[0].get("obj_delta_cm") or [0.0, 0.0, 0.0]
        d1 = consec[1].get("obj_delta_cm") or [0.0, 0.0, 0.0]
        step0 = math.sqrt(sum(float(v) ** 2 for v in d0))
        step1 = math.sqrt(sum(float(v) ** 2 for v in d1))
        if step0 < 1.5 and step1 < 1.5:
            flags.append(
                f"MOVE STALLED ({len(consec)} consecutive moves; last displacements {step1:.1f}cm, {step0:.1f}cm)"
            )
    if not flags:
        return ""
    return (
        "WARNING [" + "; ".join(flags) + "] — held object is likely blocked by an obstacle/frame or no longer held! "
        "Back off (`-y`) and re-align, or if full_contact=NO call `release_and_retract` and re-grasp."
    )


class BimanualHarness:
    """Single Unified, Task-Agnostic 3-Agent Bimanual Harness for ALL Bench2Dex Bimanual Tasks."""

    def __init__(
        self,
        cfg: dict[str, Any],
        task_name: str,
        client: HardwareRPCClient,
        vlm: OpenAICompatibleVLM,
        output_dir: Path,
    ) -> None:
        self.cfg = cfg
        self.task_name = task_name
        self.task_cfg = cfg["tasks"][task_name]
        self.client = client
        self.vlm = vlm
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        sk_cfg = cfg.get("skills", {})
        self.skill_mode = str(sk_cfg.get("skill_mode") or "human").strip().lower()
        if self.skill_mode not in SKILL_MODES:
            raise ValueError(f"Invalid skills.skill_mode={self.skill_mode!r}; expected one of {SKILL_MODES}")
        role_dir_raw = sk_cfg.get("role_skills_dir")
        self.role_skill_bundle: RoleSkillBundle | None = None
        if self.skill_mode in ("compiled", "compiled_shared"):
            if not role_dir_raw:
                raise ValueError(f"skills.skill_mode={self.skill_mode!r} requires skills.role_skills_dir to be set.")
            self.role_skill_bundle = load_role_skill_bundle(role_dir_raw)
            enable_task_layer = False  # Strictly exclude human skills/task/*.md when running compiled role skills
        elif self.skill_mode == "none":
            enable_task_layer = False
        else:
            enable_task_layer = bool(sk_cfg.get("enable_task", True))

        self.run_meta = build_run_meta(cfg, task_name)
        self.run_meta["skill_mode"] = self.skill_mode
        self.run_meta["role_skills_dir"] = str(self.role_skill_bundle.bundle_dir) if self.role_skill_bundle else None
        (self.output_dir / "config_snapshot.json").write_text(
            json.dumps(self.run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.skills = SkillManager(
            cfg.get("skills_dir"),
            enable_task=enable_task_layer,
            enable_general=bool(sk_cfg.get("enable_general", True)),
        )
        self.bp = BimanualPrimitives(client, cfg)
        self.max_rounds = int(self.task_cfg.get("max_agent_rounds", 22))
        self.max_verify_retries = int(cfg.get("verify", {}).get("max_verify_retries", 2))
        neg_cfg = cfg.get("negotiation", {})
        self.private_tactile = bool(neg_cfg.get("private_tactile", True))
        self.max_negotiation_rounds = int(neg_cfg.get("max_negotiation_rounds", 2))
        self.negotiation_mode = str(neg_cfg.get("mode", "econ_tactile_equilibrium")).strip().lower()
        self.tactile_handshake_probe = bool(neg_cfg.get("tactile_handshake_probe", True))
        self.non_grasp_fast_path = bool(neg_cfg.get("non_grasp_fast_path", True))
        self.run_meta["negotiation_mode"] = self.negotiation_mode
        self.run_meta["tactile_handshake_probe"] = self.tactile_handshake_probe
        self.run_meta["non_grasp_fast_path"] = self.non_grasp_fast_path
        (self.output_dir / "config_snapshot.json").write_text(
            json.dumps(self.run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        self.jitter_cm = float(self.task_cfg.get("position_jitter_cm", 0.0))
        self.pricing = cfg.get("llm", {}).get("pricing_usd_per_1m") or {}

        self.tracked_objects: list[str] = list(self.task_cfg.get("tracked_objects") or [])
        self.container_id: str | None = self.task_cfg.get("container_id")
        self.upright_axes: dict[str, str] = dict(self.task_cfg.get("object_upright_axis") or {})
        self.default_task_skill = str(self.task_cfg.get("task_skill") or task_name)
        self.planner_schema = build_bimanual_planner_schema(self.tracked_objects)

        wb = (cfg.get("verify") or {}).get("workspace_bounds_m") or {}
        self.ws_x = (float((wb.get("x") or [-0.95, 0.95])[0]), float((wb.get("x") or [-0.95, 0.95])[1]))
        self.ws_y = (float((wb.get("y") or [-0.55, 0.55])[0]), float((wb.get("y") or [-0.55, 0.55])[1]))
        self.ws_z = (float((wb.get("z") or [0.755, 1.35])[0]), float((wb.get("z") or [0.755, 1.35])[1]))
        self._base_ws_z = self.ws_z
        ab = (cfg.get("verify") or {}).get("arm_x_bounds_m") or {}
        self.arm_x_bounds: dict[str, tuple[float, float]] = {
            "left": tuple(float(v) for v in (ab.get("left") or L1_LIMITS.arm_x_bounds_left_m)),  # type: ignore[misc]
            "right": tuple(float(v) for v in (ab.get("right") or L1_LIMITS.arm_x_bounds_right_m)),  # type: ignore[misc]
        }

        self._reset_arm_state()

    def _reset_arm_state(self) -> None:
        self._held_obj: dict[str, str | None] = {"left": None, "right": None}
        self._active_quat: dict[str, list[float] | None] = {"left": None, "right": None}
        self._base_quat: dict[str, list[float] | None] = {"left": None, "right": None}
        self._wrist_offset: dict[str, list[float]] = {"left": [0.0, 0.0], "right": [0.0, 0.0]}
        self._wrist_cmd_offset: dict[str, list[float]] = {"left": [0.0, 0.0], "right": [0.0, 0.0]}
        self._wrist_ori_err: dict[str, float] = {"left": 0.0, "right": 0.0}
        self._rest_z: dict[str, float] = {}
        self._rest_hz: dict[str, float] = {}
        self._long_axis_idx: dict[str, int] = {}
        self._is_elongated: dict[str, bool] = {}
        self._is_horizontal: dict[str, bool] = {}
        # Unified release state machine: contact NOT confirmed released after an abort/release/retract attempt.
        self._unresolved_contact: dict[str, str | None] = {"left": None, "right": None}

    def _clear_arm(self, arm: str) -> None:
        self._held_obj[arm] = None
        self._active_quat[arm] = None
        self._base_quat[arm] = None
        self._wrist_offset[arm] = [0.0, 0.0]
        self._wrist_cmd_offset[arm] = [0.0, 0.0]
        self._wrist_ori_err[arm] = 0.0

    def _clamp_ws(self, x: float, y: float, z: float) -> tuple[float, float, float]:
        """Clamp target strictly to generic robot workspace safety bounds from config."""
        return (
            max(self.ws_x[0], min(self.ws_x[1], float(x))),
            max(self.ws_y[0], min(self.ws_y[1], float(y))),
            max(self.ws_z[0], min(self.ws_z[1], float(z))),
        )

    def _sync_wrist_offset(self, obs: HardwareObservation, arm: str) -> None:
        """Update reported wrist offset from ACTUAL palm orientation (truthful L0 kinematics)."""
        bq = self._base_quat.get(arm)
        pose = obs.left_palm_pose_w if arm == "left" else obs.palm_pose_w
        if bq is None or not pose or len(pose) < 7:
            return
        p, r = measure_wrist_offset(bq, pose[3:7])
        self._wrist_offset[arm] = [round(p, 1), round(r, 1)]

    def _query_benchmark_status(self, obs: HardwareObservation) -> dict[str, Any]:
        """Query the benchmark judge via dedicated RPC strictly outside robot sensor observation payloads."""
        fn = getattr(self.client, "evaluate_benchmark", None)
        if callable(fn):
            try:
                res = fn()
                if isinstance(res, dict):
                    return res
            except Exception:
                pass
        return dict(obs.official_stage_status or {})

    @staticmethod
    def _has_active_object_contact(
        obs: HardwareObservation, arm: str, *, min_sum_n: float = 0.25
    ) -> bool:
        """True if arm has real external tactile contact (ignoring pure thumb-base self-collision)."""
        if sum(_finger_forces(obs, arm).values()) < min_sum_n:
            return False
        is_sc, _ = _is_thumb_self_collision_only(obs, arm)
        return not is_sc

    def _sync_held_state(self, obs: HardwareObservation) -> None:
        """Clear held tracker if an arm has detached (zero external contact, open-hand self-collision, or >14 cm physical gap)."""
        self._resolve_unresolved_contacts(obs)
        for arm in ("left", "right"):
            held_oid = self._held_obj[arm]
            if held_oid is None:
                continue
            if not self._has_active_object_contact(obs, arm, min_sum_n=0.25):
                self._clear_arm(arm)
                continue
            # If the hand is flat-open (RFJ3 & LFJ3 <= 12 deg) and shows only ShadowHand ulnar self-collision, clear held state.
            pref = "l_" if arm == "left" else ""
            jpos = obs.joint_pos_deg or {}
            if (
                f"{pref}RFJ3" in jpos
                and f"{pref}LFJ3" in jpos
                and float(jpos[f"{pref}RFJ3"]) <= 12.0
                and float(jpos[f"{pref}LFJ3"]) <= 12.0
            ):
                is_open_sc, _ = _is_open_hand_self_collision_only(obs, arm, allow_ulnar_pair=True)
                if is_open_sc:
                    self._clear_arm(arm)
                    continue
            # Zero-GT physical separation guard: if the retracted palm is >14 cm clear of the live perceived object bbox, it cannot be held.
            oi = (obs.scene_objects_w or {}).get(held_oid)
            if isinstance(oi, dict) and oi.get("center_w") and hasattr(self, "bp") and self.bp is not None:
                try:
                    gp = self.bp.grasp_point_w(obs, arm)
                    oc = oi["center_w"]
                    he = oi.get("half_extents_w") or [0.05, 0.05, 0.05]
                    dist_m = math.sqrt(
                        (float(gp[0]) - float(oc[0])) ** 2
                        + (float(gp[1]) - float(oc[1])) ** 2
                        + (float(gp[2]) - float(oc[2])) ** 2
                    )
                    max_he = max(float(he[0]), float(he[1]), float(he[2]))
                    if dist_m - max_he > 0.14:
                        self._clear_arm(arm)
                        continue
                except Exception:
                    pass
            self._sync_wrist_offset(obs, arm)

    def _mark_unresolved_contact(self, arm: str, obj_id: str | None) -> None:
        """Record that `arm` may still be engaged with `obj_id` (release not confirmed by tactile/posture evidence)."""
        if not hasattr(self, "_unresolved_contact"):
            self._unresolved_contact = {"left": None, "right": None}
        if arm in ("left", "right"):
            self._unresolved_contact[arm] = obj_id or self._held_obj.get(arm) or "unknown_object"

    def _resolve_unresolved_contacts(self, obs: HardwareObservation) -> None:
        """Clear unresolved-contact flags ONLY when observable evidence proves detachment."""
        if not hasattr(self, "_unresolved_contact"):
            self._unresolved_contact = {"left": None, "right": None}
        for arm in ("left", "right"):
            oid = self._unresolved_contact.get(arm)
            if oid is None:
                continue
            if not self._has_active_object_contact(obs, arm, min_sum_n=0.25):
                self._unresolved_contact[arm] = None
                continue
            if self._palm_separated_from_object(obs, arm, oid):
                self._unresolved_contact[arm] = None

    def _palm_separated_from_object(self, obs: HardwareObservation, arm: str, oid: str | None, gap_m: float = 0.14) -> bool:
        """Zero-GT physical separation check: palm grasp point > `gap_m` beyond the live perceived object bbox."""
        oi = (obs.scene_objects_w or {}).get(oid) if oid else None
        if not (isinstance(oi, dict) and oi.get("center_w") and getattr(self, "bp", None) is not None):
            return False
        try:
            gp = self.bp.grasp_point_w(obs, arm)
            oc = oi["center_w"]
            he = oi.get("half_extents_w") or [0.05, 0.05, 0.05]
            dist_m = math.sqrt(sum((float(gp[i]) - float(oc[i])) ** 2 for i in range(3)))
            return dist_m - max(float(he[0]), float(he[1]), float(he[2])) > float(gap_m)
        except Exception:
            return False

    def _verify_plan_safety(self, obs: HardwareObservation, args: dict[str, Any]) -> tuple[bool, list[str]]:
        """Generic physical & workspace precondition gate on Planner's dispatch (zero oracle checks)."""
        errors: list[str] = []
        action = str(args.get("action", "retract_arm"))
        arm = str(args.get("arm", "right"))
        obj_id = str(args.get("object_id") or "")
        cont_id = str(args.get("target_container_id") or "")

        unresolved = getattr(self, "_unresolved_contact", {}) or {}
        arms_in_cmd = ("left", "right") if arm == "both" else (arm,)
        for a in arms_in_cmd:
            u_oid = unresolved.get(a)
            if u_oid is not None and action != "release_and_retract" and not (
                action == "place_object" and self._held_obj.get(a) is not None
            ):
                errors.append(
                    f"{a} hand release of `{u_oid}` is UNCONFIRMED (tactile/posture evidence still shows possible engagement); "
                    f"call `release_and_retract(arm='{a}')` first instead of `{action}`."
                )

        if action in ("open_door", "close_door"):
            if arm not in ("left", "right"):
                errors.append(f"`{action}` requires arm='left' or arm='right'.")
            if not obj_id or obj_id not in obs.scene_objects_w:
                errors.append(f"`{action}` requires a valid articulated `object_id` from tracked scene objects.")
            if action == "close_door":
                other = "left" if arm == "right" else "right"
                other_f = sum(_finger_forces(obs, other).values())
                if self._has_active_object_contact(obs, other, min_sum_n=0.35) or self._held_obj[other] is not None:
                    errors.append(
                        f"{other} hand still has active tactile contact ({other_f:.2f} N, holding={self._held_obj[other]}); "
                        f"call `release_and_retract(arm='{other}')` before closing the door."
                    )

        elif action == "grasp_object":
            if arm not in ("left", "right"):
                errors.append("`grasp_object` requires arm='left' or arm='right'.")
            elif self._held_obj[arm] is not None and self._has_active_object_contact(obs, arm, min_sum_n=0.35):
                errors.append(
                    f"{arm} arm is already holding `{self._held_obj[arm]}`; place or release it before grasping another object."
                )
            if not obj_id or obj_id not in obs.scene_objects_w:
                errors.append(f"`grasp_object` requires a valid `object_id` (got {obj_id!r}).")
            elif str((obs.scene_objects_w.get(obj_id) or {}).get("track_state") or "") == "expired":
                tr_e = obs.scene_objects_w.get(obj_id) or {}
                errors.append(
                    f"`{obj_id}` has NOT been visually re-detected for {int(tr_e.get('consecutive_misses') or 0)} consecutive "
                    "SAM3 observations (track EXPIRED); its last position is not reliable for a metric grasp. "
                    "Work on another visible object, or move the occluding arm away so it can be re-observed."
                )

        elif action in ("reorient_held", "move_held"):
            if arm not in ("left", "right"):
                errors.append(f"`{action}` requires arm='left' or arm='right'.")
            else:
                if not self._has_active_object_contact(obs, arm, min_sum_n=0.25):
                    self._clear_arm(arm)
                    errors.append(
                        f"{arm} hand is not holding an object (no external {arm} finger contact >= 0.25 N) — "
                        f"call `grasp_object` first."
                    )
                elif action == "reorient_held":
                    held_ref = self._held_obj.get(arm) or obj_id
                    if held_ref and self._is_horizontal.get(held_ref, False):
                        errors.append(
                            f"`{held_ref}` rests horizontally at Frame 0 (no upright axis to level); "
                            "skip `reorient_held` and call `place_object` directly."
                        )

        elif action == "place_object":
            if arm not in ("left", "right"):
                errors.append("`place_object` requires arm='left' or arm='right'.")
            else:
                if not self._has_active_object_contact(obs, arm, min_sum_n=0.25):
                    self._clear_arm(arm)
                    errors.append(
                        f"{arm} hand is not holding an object (no external {arm} finger contact >= 0.25 N) — "
                        f"call `grasp_object` first before `place_object`."
                    )
            tx = args.get("target_x_cm")
            ty = args.get("target_y_cm")
            dx_raw = args.get("dx_cm")
            dy_raw = args.get("dy_cm")
            has_nonzero_dxy = (
                (dx_raw is not None and abs(float(dx_raw)) > 1e-3)
                or (dy_raw is not None and abs(float(dy_raw)) > 1e-3)
            )
            # Treat `target_container_id == object_id` as unused enum fill (an object cannot contain itself)
            held_ref = self._held_obj.get(arm) if arm in ("left", "right") else None
            if cont_id and cont_id in (obj_id, held_ref):
                cont_id = ""
            has_cont = bool(cont_id) and cont_id in obs.scene_objects_w
            # Treat (0, 0) as unused placeholder when a valid `target_container_id` is supplied
            if tx is not None and ty is not None and abs(float(tx)) < 1e-6 and abs(float(ty)) < 1e-6 and has_cont:
                tx = ty = None
            has_xy = tx is not None and ty is not None
            if not has_xy and not has_cont:
                errors.append(
                    "`place_object` requires EITHER numeric `(target_x_cm, target_y_cm)` OR a valid `target_container_id`."
                )
            if has_xy and has_nonzero_dxy:
                consistent_redundant = False
                if has_cont:
                    cc_chk = obs.scene_objects_w[cont_id]["center_w"]
                    exp_x_cm = float(cc_chk[0]) * 100.0 + float(dx_raw or 0.0)
                    exp_y_cm = float(cc_chk[1]) * 100.0 + float(dy_raw or 0.0)
                    if abs(float(tx) - exp_x_cm) <= 2.0 and abs(float(ty) - exp_y_cm) <= 2.0:
                        consistent_redundant = True
                if not consistent_redundant:
                    errors.append(
                        "`place_object` received CONFLICTING absolute `(target_x_cm, target_y_cm)` and relative `(dx_cm, dy_cm)`: "
                        f"target=({float(tx):.1f}, {float(ty):.1f})cm vs dxy=({float(dx_raw or 0.0):+.1f}, {float(dy_raw or 0.0):+.1f})cm. "
                        "Pass EITHER absolute `(target_x_cm, target_y_cm)` (with dx_cm=0, dy_cm=0) OR `target_container_id` "
                        "with relative `(dx_cm, dy_cm)` (with target_x_cm=0, target_y_cm=0)."
                    )
            resolved_xm: float | None = None
            resolved_ym: float | None = None
            if has_xy:
                resolved_xm, resolved_ym = float(tx) / 100.0, float(ty) / 100.0
            elif has_cont:
                cc0 = obs.scene_objects_w[cont_id]["center_w"]
                resolved_xm = float(cc0[0]) + float(dx_raw or 0.0) / 100.0
                resolved_ym = float(cc0[1]) + float(dy_raw or 0.0) / 100.0
            if resolved_xm is not None and resolved_ym is not None:
                if not (self.ws_x[0] <= resolved_xm <= self.ws_x[1] and self.ws_y[0] <= resolved_ym <= self.ws_y[1]):
                    errors.append(
                        f"target ({resolved_xm * 100.0:.1f}, {resolved_ym * 100.0:.1f}) cm exceeds robot workspace bounds "
                        f"x=[{self.ws_x[0] * 100:.0f}, {self.ws_x[1] * 100:.0f}] cm, y=[{self.ws_y[0] * 100:.0f}, {self.ws_y[1] * 100:.0f}] cm."
                    )
                elif arm in ("left", "right"):
                    ax0, ax1 = self.arm_x_bounds[arm]
                    if not (ax0 <= resolved_xm <= ax1):
                        errors.append(
                            f"{arm} arm target x={resolved_xm * 100.0:+.1f} cm exceeds single-arm reachable X envelope "
                            f"[{ax0 * 100.0:+.0f}, {ax1 * 100.0:+.0f}] cm; choose a target closer to the {arm} arm's side."
                        )
            tz = args.get("target_z_cm")
            # Ignore `target_z_cm <= 10.0` as unused zero-placeholder from tool-calling models
            if tz is not None and float(tz) > 10.0 and float(tz) / 100.0 < self.ws_z[0] - 0.02:
                errors.append(
                    f"target_z_cm={float(tz):.1f} cm is below tabletop workspace bound ({self.ws_z[0]*100:.1f} cm)."
                )
            if has_cont and arm in ("left", "right"):
                other = "left" if arm == "right" else "right"
                ogp = self.bp.grasp_point_w(obs, other)
                cc = obs.scene_objects_w[cont_id]["center_w"]
                dist = math.sqrt(sum((ogp[i] - float(cc[i])) ** 2 for i in range(3)))
                if dist < 0.22:
                    errors.append(
                        f"{other} arm is still close to `{cont_id}` (distance={dist*100:.1f} cm < 22 cm); "
                        f"call `retract_arm(arm='{other}')` before placing with {arm} arm."
                    )

        elif action == "release_and_retract":
            if arm not in ("left", "right"):
                errors.append("`release_and_retract` requires arm='left' or arm='right'.")

        return (len(errors) == 0), errors

    def _verify_negotiation(
        self,
        action: str,
        arm: str,
        opp_deg: float,
        clamp_f: float,
        roles: dict[str, str],
        fine_params: dict[str, Any] | None = None,
        obj_tilt: str = "",
    ) -> tuple[bool, list[str], list[str], float, float]:
        """Generic safety & physical-consistency verifier on Thumb <-> Four-Finger outputs."""
        errors: list[str] = []
        warnings: list[str] = []
        lim = L1_LIMITS
        opp_clamped = max(lim.thumb_opp_deg[0], min(lim.thumb_opp_deg[1], float(opp_deg)))
        if abs(opp_clamped - opp_deg) > 1e-6:
            warnings.append(f"thumb_opposition_deg clamped {opp_deg:.1f} -> {opp_clamped:.1f}")
        clamp_clamped = max(lim.clamp_force_n[0], min(lim.clamp_force_n[1], float(clamp_f)))
        if abs(clamp_clamped - clamp_f) > 1e-6:
            warnings.append(f"clamp_force_n clamped {clamp_f:.2f} -> {clamp_clamped:.2f}")

        if action == "grasp_object":
            active_fingers = [f for f, r in roles.items() if r != "retract_avoid"]
            if len(active_fingers) < lim.min_engaged_opposing_fingers:
                errors.append(
                    f"`grasp_object` requires >={lim.min_engaged_opposing_fingers} engaged fingers opposing thumb, got roles={roles}"
                )
            if opp_clamped < lim.grasp_min_opp_deg:
                errors.append(
                    f"`grasp_object` requires palmar thumb_opposition_deg >= {lim.grasp_min_opp_deg:.0f} deg (ShadowHand THJ5 ~38-52 deg), got {opp_clamped:.1f}"
                )
            if clamp_clamped < lim.grasp_min_clamp_n:
                errors.append(
                    f"`grasp_object` requires clamp_force_n >= {lim.grasp_min_clamp_n:.1f} N, got {clamp_clamped:.2f}"
                )

        if action == "reorient_held" and arm in ("left", "right") and self._base_quat.get(arm) is not None and fine_params:
            cur_p, cur_r = self._wrist_offset[arm]
            cmd_p = float(fine_params.get("wrist_pitch_deg", cur_p))
            cmd_r = float(fine_params.get("wrist_roll_deg", cur_r))
            m_tilt = re.search(r"fwd_droop=([+-]?[0-9.]+)deg,\s*right_roll=([+-]?[0-9.]+)deg", obj_tilt or "")
            if m_tilt:
                fd, rr = float(m_tilt.group(1)), float(m_tilt.group(2))
                dp, dr = cmd_p - cur_p, cmd_r - cur_r
                if abs(fd) >= 8.0 and dp * fd < 0.0 and abs(dp) > 6.0:
                    need = "INCREASE (+)" if fd > 0 else "DECREASE (-)"
                    errors.append(
                        f"Reorient pitch direction mismatch: fwd_droop={fd:+.1f}deg needs wrist_pitch {need} from {cur_p:+.1f}deg, "
                        f"but proposed {cmd_p:+.1f}deg (delta {dp:+.1f}deg would worsen tilt)."
                    )
                if abs(rr) >= 8.0 and dr * rr < 0.0 and abs(dr) > 6.0:
                    need = "INCREASE (+)" if rr > 0 else "DECREASE (-)"
                    errors.append(
                        f"Reorient roll direction mismatch: right_roll={rr:+.1f}deg needs wrist_roll {need} from {cur_r:+.1f}deg, "
                        f"but proposed {cmd_r:+.1f}deg (delta {dr:+.1f}deg would worsen roll)."
                    )
                if abs(rr) < 6.0 and abs(dr) > 10.0:
                    errors.append(
                        f"Reorient roll overshoot: right_roll={rr:+.1f}deg is already near level (|roll|<6deg); "
                        f"keep wrist_roll near {cur_r:+.1f}deg instead of twisting by {dr:+.1f}deg."
                    )
        return (len(errors) == 0), errors, warnings, opp_clamped, clamp_clamped

    def _render_role_dual_views(
        self,
        obs: HardwareObservation,
        arm: str,
        *,
        focus_point_w: list[float] | None = None,
    ) -> tuple[bytes, bytes, bytes]:
        """Render `(shared_5f_png, thumb_private_png, ff_private_png)` for an arm.

        When `self.private_tactile` is True, Thumb's image highlights ONLY `{"thumb"}` tactile contact and
        Four-Finger's image highlights ONLY `{"index","middle","ring","little"}` tactile contact.
        When `self.private_tactile` is False, all three return the identical full 5-finger annotated view.
        """
        eff_arm = "left" if arm == "left" else "right"
        p_cfg = self.cfg.get("perception", {})
        wrist_cam_id = "cam_wrist_left" if eff_arm == "left" else p_cfg.get("wrist_camera_id", "cam_wrist_right")
        common_kw = dict(
            arm=eff_arm,
            wrist_cam_id=wrist_cam_id,
            external_cam_id=p_cfg.get("external_camera_id", "cam_chest"),
            fallback_external_cam_id=p_cfg.get("fallback_external_camera_id", "cam_stereo_left"),
            crop_half_size_px=int(p_cfg.get("crop_half_size_px", 170)),
            panel_size_px=tuple(p_cfg.get("panel_size_px", (480, 480))),
            contact_threshold_n=float(p_cfg.get("contact_highlight_threshold_n", 0.02)),
            focus_point_w=focus_point_w,
        )

        def _make(tactile_fingers: set[str] | None, pre_key: str) -> bytes:
            if PIL_AVAILABLE:
                try:
                    img_b = compose_annotated_dual_view_png(obs, tactile_fingers=tactile_fingers, **common_kw)
                    if img_b:
                        return img_b
                except Exception:
                    pass
            pre_b = ((obs.cameras.get(pre_key) or {}).get("rgb")) or b""
            if pre_b:
                return bytes(pre_b)
            # Raw wrist RGB (contains ZERO tactile overlays) is always privacy-safe fallback!
            raw_w = ((obs.cameras.get(wrist_cam_id) or {}).get("rgb")) or b""
            return bytes(raw_w) if raw_w else b""

        sh_key = "__annotated_dual_view_left__" if eff_arm == "left" else "__annotated_dual_view__"
        shared_b = _make(None, sh_key)
        if not self.private_tactile:
            return shared_b, shared_b, shared_b
        th_key = "__annotated_dual_view_left_thumb__" if eff_arm == "left" else "__annotated_dual_view_thumb__"
        ff_key = "__annotated_dual_view_left_4f__" if eff_arm == "left" else "__annotated_dual_view_4f__"
        return shared_b, _make({"thumb"}, th_key), _make(set(FOUR_FINGER_NAMES), ff_key)

    def _negotiate_round(
        self,
        obs: HardwareObservation,
        *,
        plan_args: dict[str, Any],
        skill_text: str,
        skill_chain: str,
        finger_images: list[bytes],
        obj_tilt: str,
        attempt_history: str = "",
        last_closure_forces: dict[str, float] | None = None,
        verify_feedback: str = "",
        wrist_warning: str = "",
        object_geom_note: str = "",
        thumb_skill_text: str | None = None,
        four_finger_skill_text: str | None = None,
        thumb_images: list[bytes] | None = None,
        ff_images: list[bytes] | None = None,
        thumb_attempt_history: str | None = None,
        ff_attempt_history: str | None = None,
    ) -> tuple[float, float, dict[str, Any], dict[str, str], list[dict[str, Any]], dict[str, Any]]:
        """Run bilateral Thumb Agent <-> Four-Finger Agent negotiation for any universal action."""
        action = str(plan_args.get("action", "retract_arm"))
        arm = str(plan_args.get("arm", "right"))
        if arm not in ("left", "right", "both"):
            arm = "right"
        obj_id = str(plan_args.get("object_id") or (self._held_obj.get(arm) if arm in ("left", "right") else "") or "")
        is_held = action in ("reorient_held", "move_held", "place_object", "release_and_retract") and arm in ("left", "right") and self._base_quat.get(arm) is not None
        cur_p, cur_r = self._wrist_offset[arm] if arm in ("left", "right") else (0.0, 0.0)

        def _scrub_cross_tactile_warning(w_txt: str) -> str:
            if not w_txt or not self.private_tactile:
                return w_txt
            w_clean = re.sub(r"OPPOSING FINGER CONTACT LOST[^;.\]]*(?:;\s*)?", "", w_txt)
            w_clean = re.sub(r"full_contact=NO", "contact_uncertain", w_clean)
            # Strip full 5-finger residual forces from RELEASE_UNCONFIRMED warnings so cross-side tactile NEVER leaks
            w_clean = re.sub(r"\s*\(residual_sum=[^)]*\)", "", w_clean)
            w_clean = re.sub(r"residual_(?:force_)?sum=[^,;\)\s]+(?:,\s*)?", "", w_clean)
            w_clean = re.sub(r"forces=\{[^}]*\}", "forces=[private]", w_clean)
            w_clean = re.sub(r"\s{2,}", " ", w_clean)
            return w_clean.strip(" ;")

        if is_held:
            base_held = (
                f"{arm.capitalize()} wrist currently holds `{self._held_obj[arm]}` at MEASURED absolute offset "
                f"pitch={cur_p:+.1f}deg, roll={cur_r:+.1f}deg relative to grasp orientation"
            )
            held_note = base_held + (f"; {wrist_warning}" if wrist_warning else "") + ".\n"
            th_warn = _scrub_cross_tactile_warning(wrist_warning)
            thumb_held_note = base_held + (f"; {th_warn}" if th_warn else "") + ".\n"
            ff_held_note = base_held + (f"; {th_warn}" if th_warn else "") + ".\n"
        else:
            held_note = "This action starts a new grasp/motion: wrist offsets default to 0 unless deliberately chosen otherwise.\n"
            thumb_held_note = held_note
            ff_held_note = held_note
        return run_bilateral_negotiation(
            self.vlm,
            obs,
            arm=arm,
            action=action,
            stage=str(plan_args.get("stage", "")),
            affordance=str(plan_args.get("affordance") or "top_center"),
            skill_text=skill_text,
            skill_chain=skill_chain,
            thumb_brief=str(plan_args.get("thumb_brief") or f"Coordinate thumb for {action}."),
            fingers_brief=str(plan_args.get("fingers_brief") or f"Coordinate four fingers for {action}."),
            finger_images=finger_images,
            object_geom_note=object_geom_note,
            bowl_tilt=obj_tilt,
            held_note=held_note,
            attempt_history=attempt_history,
            last_closure_forces=last_closure_forces,
            verify_feedback=verify_feedback,
            default_opp=43.0,
            default_clamp=2.1,
            default_depth_cm=2.2,
            default_wrist_pitch_deg=cur_p if is_held else 0.0,
            default_wrist_roll_deg=cur_r if is_held else 0.0,
            max_depth_cm=4.5,
            rim_angle_bounds=(-85.0, 85.0),
            private_tactile=self.private_tactile,
            max_negotiation_rounds=self.max_negotiation_rounds,
            extra_header=f"Target object={obj_id}" if obj_id else "",
            thumb_skill_text=thumb_skill_text,
            four_finger_skill_text=four_finger_skill_text,
            negotiation_mode=self.negotiation_mode,
            thumb_images=thumb_images,
            ff_images=ff_images,
            thumb_attempt_history=thumb_attempt_history,
            ff_attempt_history=ff_attempt_history,
            thumb_held_note=thumb_held_note,
            ff_held_note=ff_held_note,
        )

    def _non_grasp_fast_path_decision(
        self,
        obs: HardwareObservation,
        plan_args: dict[str, Any],
    ) -> tuple[float, float, dict[str, Any], dict[str, str], list[dict[str, Any]], dict[str, Any]] | None:
        """Zero-LLM Fast-Path for actions that do not require dexterous in-contact finger bargaining."""
        if not self.non_grasp_fast_path:
            return None
        action = str(plan_args.get("action", "retract_arm"))
        arm = str(plan_args.get("arm", "right"))
        if action in ("grasp_object", "reorient_held"):
            return None

        reason = ""
        opp_deg = 43.0
        clamp_f = 2.1
        depth_cm = 1.8
        thumb_role = "anchor_hold"
        roles = {
            "index": "primary_oppose",
            "middle": "primary_oppose",
            "ring": "cradle_support",
            "little": "cradle_support",
        }
        if action == "retract_arm":
            reason = "retract_arm_no_finger_params"
            opp_deg, clamp_f, thumb_role = 0.0, 0.25, "retract_clear"
            roles = {f: "retract_avoid" for f in FOUR_FINGER_NAMES}
        elif action == "release_and_retract":
            reason = "release_open_deterministic"
            opp_deg, clamp_f, thumb_role = 0.0, 0.25, "release_open"
            roles = {f: "retract_avoid" for f in FOUR_FINGER_NAMES}
        elif action == "place_object":
            reason = "place_keeps_locked_grip"
            opp_deg, clamp_f, thumb_role = 43.0, 2.1, "anchor_hold"
        elif action in ("open_door", "close_door"):
            reason = "door_blade_planner_controlled"
            opp_deg, clamp_f, depth_cm, thumb_role = 15.0, 0.30, 1.8, "retract_clear"
            roles = {f: "cradle_support" for f in FOUR_FINGER_NAMES}
        elif action == "move_held" and arm in ("left", "right"):
            fmap = _finger_forces(obs, arm)
            opp_cnt = sum(1 for f in FOUR_FINGER_NAMES if fmap[f] >= 0.30)
            fsum = sum(fmap.values())
            if fsum >= 1.5 and opp_cnt >= 2:
                reason = f"move_held_stable_grip(sum={fsum:.1f}N,opp={opp_cnt})"
                opp_deg, clamp_f, thumb_role = 43.0, 2.1, "anchor_hold"
            else:
                return None
        else:
            return None

        cur_p, cur_r = self._wrist_offset[arm] if arm in ("left", "right") else (0.0, 0.0)
        fine_params: dict[str, Any] = {
            "radial_inward_cm": 0.0,
            "grasp_depth_cm": depth_cm,
            "lateral_shift_cm": 0.0,
            "rim_angle_deg": None,
            "wrist_pitch_deg": cur_p if action in ("move_held", "place_object", "release_and_retract") else 0.0,
            "wrist_roll_deg": cur_r if action in ("move_held", "place_object", "release_and_retract") else 0.0,
            "preload_bump_deg": 18.0,
            "hold_tighten_deg": 0.0,
            "finger_spread_deg": 0.0,
            "per_finger_clamp_n": {"thumb": clamp_f, **{f: clamp_f for f in FOUR_FINGER_NAMES}},
        }
        summary = {
            "thumb": {"thumb_role": thumb_role, "thumb_opposition_deg": opp_deg, "clamp_force_n": clamp_f, "message_to_fingers": f"fast_path:{reason}"},
            "four_fingers": {**roles, "consensus": True, "force_balance_status": "balanced"},
            "fine_params": fine_params,
            "revised": False,
            "converged": True,
            "negotiation_rounds": 0,
            "negotiation_mode": self.negotiation_mode,
            "fast_path_skipped": True,
            "fast_path_reason": reason,
            "private_tactile": self.private_tactile,
            "role_skills_isolated": self.role_skill_bundle is not None,
            "force_balance_history": ["fast_path"],
            "counter_proposals": [],
            "per_finger_clamp_n": fine_params["per_finger_clamp_n"],
            "finger_spread_deg": 0.0,
            "contact_beliefs": {},
        }
        return opp_deg, clamp_f, fine_params, roles, [{"agent": "fast_path", "reason": reason}], summary

    def _build_pre_lift_probe_callback(
        self,
        *,
        arm: str,
        obj_id: str,
        affordance: str,
        round_idx: int,
        opp_deg: float,
        clamp_f: float,
        fine_params: dict[str, Any],
        roles: dict[str, str],
        neg_summary: dict[str, Any],
        object_geom_note: str = "",
        thumb_skill_text: str | None = None,
        four_finger_skill_text: str | None = None,
        fallback_images: list[bytes] | None = None,
        fallback_thumb_images: list[bytes] | None = None,
        fallback_ff_images: list[bytes] | None = None,
        trial_dir: Path | None = None,
        trace_jsonl_path: Path | None = None,
    ):
        """Build the Cut-3 ECON Pre-Lift Tactile Handshake callback for `bp.grasp_object`."""
        beliefs = neg_summary.get("contact_beliefs") if isinstance(neg_summary.get("contact_beliefs"), dict) else {}
        thumb_belief = beliefs.get("thumb") if isinstance(beliefs.get("thumb"), dict) else {}
        ff_belief = beliefs.get("four_fingers") if isinstance(beliefs.get("four_fingers"), dict) else {}
        per_f = fine_params.get("per_finger_clamp_n") if isinstance(fine_params.get("per_finger_clamp_n"), dict) else None

        def _callback(obs_probe: HardwareObservation, pstate: dict[str, Any]) -> dict[str, Any]:
            rep = pstate.get("probe_report") or {}
            is_healthy, violations, c_th_msg, c_ff_msg = evaluate_contact_belief_violations(
                rep,
                thumb_belief=thumb_belief,
                ff_belief=ff_belief,
                target_thumb_clamp_n=clamp_f,
                target_ff_clamps_n=per_f,
                target_roles=roles,
            )
            if is_healthy:
                print(
                    f"    -> [抬前触觉握手 · Fast-Path] thumb={rep.get('thumb_force_n')}N, "
                    f"4F={rep.get('engaged_opposing_fingers')}/4(sum={rep.get('opposing_sum_n')}N), "
                    f"shift={rep.get('object_prelift_shift_cm')}cm, tiltΔ={rep.get('object_prelift_tilt_delta_deg')}° "
                    "-> 满足接触信念 (0 额外 LLM 调用)，直接起抬！",
                    flush=True,
                )
                return {
                    "verdict": "fast_path_lift",
                    "fast_path": True,
                    "violations": [],
                    "veto_by": "none",
                    "contact_beliefs": {"thumb": thumb_belief, "four_fingers": ff_belief},
                }

            print(
                f"    -> [抬前触觉握手 · 信念违背] {violations} -> 触发 3-vs-12 私有触觉抬前均衡协商...",
                flush=True,
            )
            obs_cam = obs_probe
            try:
                obs_cam = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
            except Exception:
                obs_cam = obs_probe

            live_imgs: list[bytes] = []
            th_live_imgs: list[bytes] = []
            ff_live_imgs: list[bytes] = []
            focus_probe = obs_cam.scene_objects_w[obj_id]["center_w"] if obj_id in obs_cam.scene_objects_w else None
            probe_shared, probe_th, probe_ff = self._render_role_dual_views(obs_cam, arm, focus_point_w=focus_probe)
            if probe_shared:
                live_imgs = [probe_shared]
                if trial_dir is not None:
                    (trial_dir / f"round_{round_idx:02d}_probe_contact.png").write_bytes(probe_shared)
            if probe_th:
                th_live_imgs = [probe_th]
                if trial_dir is not None and self.private_tactile:
                    (trial_dir / f"round_{round_idx:02d}_probe_contact_thumb.png").write_bytes(probe_th)
            if probe_ff:
                ff_live_imgs = [probe_ff]
                if trial_dir is not None and self.private_tactile:
                    (trial_dir / f"round_{round_idx:02d}_probe_contact_4f.png").write_bytes(probe_ff)
            if not live_imgs and fallback_images:
                live_imgs = list(fallback_images)
            if not th_live_imgs:
                th_live_imgs = list(fallback_thumb_images) if fallback_thumb_images else list(live_imgs)
            if not ff_live_imgs:
                ff_live_imgs = list(fallback_ff_images) if fallback_ff_images else list(live_imgs)

            cur_params = {
                "thumb_opposition_deg": round(opp_deg, 1),
                "clamp_force_n": round(clamp_f, 2),
                "grasp_depth_cm": fine_params.get("grasp_depth_cm", 2.2),
                "radial_inward_cm": fine_params.get("radial_inward_cm", 0.0),
                "lateral_shift_cm": fine_params.get("lateral_shift_cm", 0.0),
                "rim_angle_deg": fine_params.get("rim_angle_deg"),
                "finger_spread_deg": fine_params.get("finger_spread_deg", 0.0),
                "finger_roles": roles,
            }
            tc = run_in_contact_tactile_equilibrium(
                self.vlm,
                obs_cam,
                arm=arm,
                obj_id=obj_id,
                affordance=affordance,
                probe_report=rep,
                violations=violations,
                compressed_thumb_msg=c_th_msg,
                compressed_ff_msg=c_ff_msg,
                live_images=live_imgs,
                current_params=cur_params,
                object_geom_note=object_geom_note,
                thumb_skill_text=thumb_skill_text,
                four_finger_skill_text=four_finger_skill_text,
                private_tactile=self.private_tactile,
                max_depth_cm=4.5,
                rim_angle_bounds=(-85.0, 85.0),
                thumb_images=th_live_imgs,
                ff_images=ff_live_imgs,
            )
            print(
                f"    -> [抬前触觉均衡结论] verdict={tc['verdict']} (thumb={tc['thumb_decision']}, "
                f"4F={tc['four_fingers_decision']}, veto={tc['veto_by']}) | "
                f"rev_depth={tc['revised_params'].get('grasp_depth_cm')}cm, "
                f"rev_rim={tc['revised_params'].get('rim_angle_deg')}, "
                f"rev_spr={tc['revised_params'].get('finger_spread_deg')}",
                flush=True,
            )
            if trace_jsonl_path is not None:
                _append_jsonl(
                    trace_jsonl_path,
                    {
                        "round": round_idx,
                        "kind": "tactile_handshake",
                        "arm": arm,
                        "object_id": obj_id,
                        "probe_report": rep,
                        "violations": violations,
                        "verdict": tc["verdict"],
                        "veto_by": tc["veto_by"],
                        "thumb_decision": tc["thumb_decision"],
                        "four_fingers_decision": tc["four_fingers_decision"],
                        "revised_params": tc["revised_params"],
                        "transcript": tc["transcript"],
                    },
                )
            tc["contact_beliefs"] = {"thumb": thumb_belief, "four_fingers": ff_belief}
            return tc

        return _callback

    def _execute_action(
        self,
        obs: HardwareObservation,
        args: dict[str, Any],
        round_idx: int,
        opp_deg: float,
        clamp_f: float,
        fine_params: dict[str, Any],
        roles: dict[str, str],
        neg_summary: dict[str, Any],
        *,
        object_geom_note: str = "",
        thumb_skill_text: str | None = None,
        four_finger_skill_text: str | None = None,
        fallback_images: list[bytes] | None = None,
        fallback_thumb_images: list[bytes] | None = None,
        fallback_ff_images: list[bytes] | None = None,
        trial_dir: Path | None = None,
        trace_jsonl_path: Path | None = None,
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        action = str(args.get("action", "retract_arm"))
        arm = str(args.get("arm", "right"))
        if arm not in ("left", "right", "both"):
            arm = "right"
        stage = str(args.get("stage", ""))
        obj_id = str(args.get("object_id") or (self._held_obj.get(arm) if arm in ("left", "right") else "") or "")
        thumb_role = str((neg_summary.get("thumb") or {}).get("thumb_role", "firm_clamp"))
        thumb_note = str((neg_summary.get("thumb") or {}).get("message_to_fingers", ""))[:60]

        hud_action = f"{arm}:{action}" + (f"({obj_id.replace('obj_', '')[:14]})" if obj_id else "")
        try:
            self.client.set_video_hud(
                round_idx=round_idx,
                stage=stage,
                palm_action=hud_action,
                thumb_role=thumb_role,
                finger_roles=roles,
                note=thumb_note,
            )
        except Exception:
            pass

        inward_cm = float(fine_params.get("radial_inward_cm", 0.0))
        depth_cm = float(fine_params.get("grasp_depth_cm", 2.2))
        lat_cm = float(fine_params.get("lateral_shift_cm", 0.0))
        pitch_deg = float(fine_params.get("wrist_pitch_deg", 0.0))
        roll_deg = float(fine_params.get("wrist_roll_deg", 0.0))
        rim_angle = fine_params.get("rim_angle_deg")
        preload_bump = float(fine_params.get("preload_bump_deg", 20.0))
        hold_tighten = float(fine_params.get("hold_tighten_deg", 0.0))
        per_finger_clamp_n = fine_params.get("per_finger_clamp_n")
        finger_spread_deg = float(fine_params.get("finger_spread_deg", 0.0))

        info: dict[str, Any] = {
            "action": action,
            "arm": arm,
            "object_id": obj_id,
            "negotiated": {
                "thumb_role": thumb_role,
                "thumb_opposition_deg": round(opp_deg, 1),
                "clamp_force_n": round(clamp_f, 2),
                "fine_params": fine_params,
                "finger_roles": roles,
                "revised": neg_summary.get("revised", False),
            },
        }

        # ----------------------------------------------------- 1. open_door / close_door
        if action in ("open_door", "close_door"):
            door_kwargs: dict[str, Any] = {
                "blade_depth_delta_m": (depth_cm - 1.8) / 100.0,
                "arc_radius_delta_m": inward_cm / 100.0,
                "thumb_tuck_deg": min(30.0, max(0.0, opp_deg)),
            }
            if args.get("arc_radius_cm") is not None and float(args["arc_radius_cm"]) > 5.0:
                door_kwargs["arc_radius_m"] = float(args["arc_radius_cm"]) / 100.0
            if args.get("sweep_start_deg") is not None and float(args["sweep_start_deg"]) > 0.5:
                door_kwargs["sweep_start_deg"] = float(args["sweep_start_deg"])
            if args.get("sweep_end_deg") is not None and float(args["sweep_end_deg"]) > 0.5:
                door_kwargs["sweep_end_deg"] = float(args["sweep_end_deg"])
            if args.get("contact_z_offset_cm") is not None and abs(float(args["contact_z_offset_cm"])) > 1e-6:
                door_kwargs["contact_z_offset_m"] = float(args["contact_z_offset_cm"]) / 100.0
            if action == "open_door":
                obs, door_obs = self.bp.open_hinge_door(obs, obj_id, arm=arm, **door_kwargs)
            else:
                obs, door_obs = self.bp.close_hinge_door(obs, obj_id, arm=arm, **door_kwargs)
            info["door_result"] = door_obs
            info["door_params"] = {k: round(v, 3) for k, v in door_kwargs.items()}
            if door_obs.get("ik_max_err_cm") is not None:
                info["ik_max_err_cm"] = door_obs["ik_max_err_cm"]
            if door_obs.get("clamped_params"):
                info["clamped_params"] = dict(door_obs["clamped_params"])

        # ----------------------------------------------------- 2. grasp_object
        elif action == "grasp_object":
            aff = str(args.get("affordance") or "top_center")
            if aff not in ("top_center", "near_rim", "near_right_rim"):
                aff = "top_center"
            oi = obs.scene_objects_w[obj_id]
            oh = oi.get("half_extents_w") or [0.05, 0.05, 0.04]
            z0 = float(oi["center_w"][2])
            is_low_elongated = aff == "top_center" and (
                (self._is_elongated.get(obj_id, False) and float(oh[2]) < 0.042)
                or (float(oh[2]) < 0.035 and max(float(oh[0]), float(oh[1])) > 1.3 * max(float(oh[2]), 1e-4))
            )
            if rim_angle is None and is_low_elongated:
                lidx = self._long_axis_idx.get(obj_id, _detect_long_axis_local_idx(oi))
                rim_angle = _recommended_straddle_yaw_deg(_long_axis_xy_deg(oi, lidx), arm=arm)
            lift_dz = 0.20 if is_low_elongated else (0.14 if aff in ("near_rim", "near_right_rim") else 0.16)
            probe_cb = (
                self._build_pre_lift_probe_callback(
                    arm=arm,
                    obj_id=obj_id,
                    affordance=aff,
                    round_idx=round_idx,
                    opp_deg=opp_deg,
                    clamp_f=clamp_f,
                    fine_params=fine_params,
                    roles=roles,
                    neg_summary=neg_summary,
                    object_geom_note=object_geom_note,
                    thumb_skill_text=thumb_skill_text,
                    four_finger_skill_text=four_finger_skill_text,
                    fallback_images=fallback_images,
                    fallback_thumb_images=fallback_thumb_images,
                    fallback_ff_images=fallback_ff_images,
                    trial_dir=trial_dir,
                    trace_jsonl_path=trace_jsonl_path,
                )
                if self.tactile_handshake_probe
                else None
            )
            obs, g = self.bp.grasp_object(
                obs,
                obj_id,
                arm=arm,
                affordance=aff,
                lift_dz=lift_dz,
                thumb_opposition_deg=opp_deg,
                finger_roles=roles,
                clamp_force_n=clamp_f,
                radial_inward_m=inward_cm / 100.0,
                grasp_depth_m=depth_cm / 100.0,
                lateral_shift_m=lat_cm / 100.0,
                preload_bump_deg=preload_bump,
                max_attempts=1,
                rim_angle_deg=rim_angle,
                wrist_pitch_deg=pitch_deg,
                wrist_roll_deg=roll_deg,
                thin_object=True if is_low_elongated else None,
                finger_clamp_forces_n=per_finger_clamp_n,
                finger_spread_deg=finger_spread_deg,
                pre_lift_callback=probe_cb,
            )
            z1 = float(obs.scene_objects_w[obj_id]["center_w"][2])
            lifted_cm = round((z1 - z0) * 100.0, 1)
            f_after = {k: round(v, 2) for k, v in _finger_forces(obs, arm).items()}
            min_lift = 5.0 if is_low_elongated else (2.0 if aff in ("near_rim", "near_right_rim") else 3.5)
            held_now = bool(g.get("full_contact")) or (lifted_cm >= min_lift and sum(f_after.values()) >= 0.40)
            if held_now:
                self._held_obj[arm] = obj_id
                self._base_quat[arm] = g.get("base_quat") or (
                    yaw_top_down_quat(32.0) if aff == "near_right_rim" else self.bp.default_quat(arm)
                )
                self._active_quat[arm] = g.get("grasp_quat") or self._base_quat[arm]
                self._wrist_offset[arm] = [0.0, 0.0]
                self._wrist_ori_err[arm] = 0.0
                self._sync_wrist_offset(obs, arm)
                self._wrist_cmd_offset[arm] = list(self._wrist_offset[arm])
            else:
                self._clear_arm(arm)
                abort_conf = g.get("abort_release_confirmed")
                if abort_conf is None and isinstance(g.get("probe_summary"), dict):
                    abort_conf = g["probe_summary"].get("abort_release_confirmed")
                if abort_conf is False:
                    self._mark_unresolved_contact(arm, obj_id)
                    info["abort_release_confirmed"] = False
                    info["contact_unresolved"] = True
            info["affordance"] = aff
            info["rim_angle_deg"] = g.get("rim_angle_deg")
            info["ik_desc_err_cm"] = g.get("ik_desc_err_cm")
            if g.get("ik_max_err_cm") is not None:
                info["ik_max_err_cm"] = g.get("ik_max_err_cm")
            if g.get("clamped_params"):
                info["clamped_params"] = dict(g["clamped_params"])
            info["z_lifted_cm"] = lifted_cm
            info["held_ok"] = held_now
            info["full_contact"] = bool(g.get("full_contact", False))
            info["engaged_opposing_fingers"] = int(g.get("engaged_opposing_fingers", 0))
            info["forces_at_closure"] = g.get("forces_at_closure", {})
            info["forces_after_lift"] = f_after
            info["phalanges_after_lift"] = _phalange_breakdown(obs, arm)
            if g.get("aborted_before_lift"):
                info["aborted_before_lift"] = True
            if g.get("aborted_after_retry"):
                info["aborted_after_retry"] = True
            if g.get("aborted_after_reclamp"):
                info["aborted_after_reclamp"] = True
            if isinstance(g.get("probe_summary"), dict):
                info["probe_summary"] = g["probe_summary"]
            info["tilt_after"] = _object_tilt_text(
                obs.scene_objects_w[obj_id],
                self.upright_axes.get(obj_id, "z"),
                is_horizontal=self._is_horizontal.get(obj_id, False),
            )
            info["wrist_offset_now_deg"] = list(self._wrist_offset[arm]) if held_now else None

        # ----------------------------------------------------- 3. reorient_held / move_held
        elif action in ("reorient_held", "move_held"):
            held_id = self._held_obj[arm] or obj_id
            grip_f = _lock_preload_deg(obs, arm, bump_deg=hold_tighten)
            base_quat = self._base_quat[arm] or self._active_quat[arm] or self.bp.default_quat(arm)
            axis_u = self.upright_axes.get(held_id, "z")
            tilt_before = _object_tilt_text(obs.scene_objects_w[held_id], axis_u) if held_id in obs.scene_objects_w else ""
            cur_off = (float(self._wrist_offset[arm][0]), float(self._wrist_offset[arm][1]))
            if action == "reorient_held":
                target_off = (pitch_deg, roll_deg)
            else:
                cmd_p, cmd_r = self._wrist_cmd_offset[arm]
                target_off = (
                    max(cur_off[0] - 3.0, min(cur_off[0] + 3.0, cmd_p)),
                    max(cur_off[1] - 3.0, min(cur_off[1] + 3.0, cmd_r)),
                )

            if action == "reorient_held" and max(abs(target_off[0] - cur_off[0]), abs(target_off[1] - cur_off[1])) >= 0.5:
                user_dz_m = float(args.get("dz_cm") or 0.0) / 100.0
                obs, ro = self.bp.reorient_held(
                    obs,
                    arm=arm,
                    base_quat=base_quat,
                    from_offset=cur_off,
                    to_offset=target_off,
                    finger_targets_deg=grip_f,
                    step_deg=2.0,
                    max_force_n=80.0,
                    obj_id=held_id if held_id in obs.scene_objects_w else None,
                    rest_z_m=self._rest_z.get(held_id),
                    rest_hz_m=self._rest_hz.get(held_id),
                    cur_tilt_deg=_parse_tilt_deg(tilt_before) or 0.0,
                    user_dz_m=user_dz_m,
                    ws_z_bounds=self.ws_z,
                )
                self._wrist_ori_err[arm] = float(ro.get("final_ori_err_deg") or 0.0)
                self._sync_wrist_offset(obs, arm)
                self._wrist_cmd_offset[arm] = [
                    round(max(self._wrist_offset[arm][0] - 3.0, min(self._wrist_offset[arm][0] + 3.0, target_off[0])), 1),
                    round(max(self._wrist_offset[arm][1] - 3.0, min(self._wrist_offset[arm][1] + 3.0, target_off[1])), 1),
                ]
                self._active_quat[arm] = compose_wrist_offset(base_quat, *self._wrist_cmd_offset[arm])
                info["reorient"] = {
                    "from_deg": list(cur_off),
                    "to_deg": list(target_off),
                    "converged": self._wrist_ori_err[arm] <= 3.0,
                    **{k: v for k, v in ro.items() if k != "quat"},
                }

            quat = compose_wrist_offset(base_quat, *target_off)
            if action == "move_held":
                gp = self.bp.grasp_point_w(obs, arm)
                oc_before = list(obs.scene_objects_w[held_id]["center_w"]) if held_id in obs.scene_objects_w else list(gp)
                tx, ty, tz, move_mode_used, ignored_zero = _resolve_held_move_target(gp, args)
                tx, ty, tz = self._clamp_ws(tx, ty, tz)
                cmd_delta_cm = [(tx - gp[0]) * 100.0, (ty - gp[1]) * 100.0, (tz - gp[2]) * 100.0]
                horiz_dist = math.hypot(tx - gp[0], ty - gp[1])
                if horiz_dist > 0.04 and tz > gp[2] + 0.008:
                    obs, _ = self.bp.ik_move(
                        obs, [gp[0], gp[1], tz], grip_f, arm=arm, max_force_n=80.0, speed="slow",
                        max_step_m=0.010, target_quat=quat, max_iters=35, ori_tol_deg=3.0, max_ori_step_deg=2.0,
                    )
                obs, err = self.bp.ik_move(
                    obs, [tx, ty, tz], grip_f, arm=arm, max_force_n=80.0, speed="slow",
                    max_step_m=0.010, target_quat=quat, max_iters=75, ori_tol_deg=3.0, max_ori_step_deg=2.0,
                )
                oc_after = list(obs.scene_objects_w[held_id]["center_w"]) if held_id in obs.scene_objects_w else list(self.bp.grasp_point_w(obs, arm))
                obj_delta_cm = [(oc_after[i] - oc_before[i]) * 100.0 for i in range(3)]
                cmd_norm = math.sqrt(sum(v * v for v in cmd_delta_cm))
                obj_norm = math.sqrt(sum(v * v for v in obj_delta_cm))
                tb_deg = _parse_tilt_deg(tilt_before)
                ta_text = _object_tilt_text(obs.scene_objects_w[held_id], axis_u) if held_id in obs.scene_objects_w else ""
                ta_deg = _parse_tilt_deg(ta_text)
                tilt_jump = (ta_deg - tb_deg) if (tb_deg is not None and ta_deg is not None) else 0.0
                opp_after = sum(1 for f in FOUR_FINGER_NAMES if _finger_forces(obs, arm)[f] >= 0.30)
                obstructed = (
                    (cmd_norm >= 2.5 and obj_norm < 0.40 * cmd_norm)
                    or (tilt_jump >= 10.0 and opp_after == 0)
                    or (err * 100.0 >= 1.8 and obj_norm < 1.5)
                )
                info["move_mode"] = move_mode_used
                if ignored_zero:
                    info["ignored_zero_targets"] = True
                info["target_w"] = [round(tx, 3), round(ty, 3), round(tz, 3)]
                info["obj_delta_cm"] = [round(v, 1) for v in obj_delta_cm]
                if obstructed:
                    info["obstruction_suspected"] = True
                info["ik_err_cm"] = round(err * 100.0, 2)
                self._wrist_ori_err[arm] = float(self.bp.last_ori_err_deg)

            fsum_after = sum(_finger_forces(obs, arm).values())
            info["wrist_offset_commanded_deg"] = [round(target_off[0], 1), round(target_off[1], 1)]
            info["tilt_before"] = tilt_before
            info["tilt_after"] = _object_tilt_text(obs.scene_objects_w[held_id], axis_u) if held_id in obs.scene_objects_w else ""
            info["hold_tighten_deg"] = round(hold_tighten, 1)
            if fsum_after < 0.25:
                self._clear_arm(arm)
                info["wrist_ori_residual_deg"] = 0.0
                info["wrist_offset_now_deg"] = None
                info["grasp_lost"] = True
            else:
                self._sync_wrist_offset(obs, arm)
                info["wrist_ori_residual_deg"] = round(self._wrist_ori_err[arm], 1)
                info["wrist_offset_now_deg"] = list(self._wrist_offset[arm])

        # ----------------------------------------------------- 4. place_object
        elif action == "place_object":
            held_id = self._held_obj[arm] or obj_id
            cont_id = str(args.get("target_container_id") or "")
            if cont_id == held_id:
                cont_id = ""
            has_cont = bool(cont_id) and cont_id in obs.scene_objects_w
            dx = float(args.get("dx_cm") or 0.0) / 100.0
            dy = float(args.get("dy_cm") or 0.0) / 100.0
            dz = float(args.get("dz_cm") or 0.0) / 100.0
            gp = self.bp.grasp_point_w(obs, arm)
            obj_info = obs.scene_objects_w[held_id]
            ocx, ocy, ocz = (float(v) for v in obj_info["center_w"])
            obj_hz = float((obj_info.get("half_extents_w") or [0.04, 0.04, 0.04])[2])
            hmb_x = max(-0.15, min(0.15, gp[0] - ocx))
            hmb_y = max(-0.15, min(0.15, gp[1] - ocy))
            hmb_z = max(0.0, min(obj_hz + 0.12, gp[2] - ocz))

            raw_tx = args.get("target_x_cm")
            raw_ty = args.get("target_y_cm")
            if raw_tx is not None and raw_ty is not None and abs(float(raw_tx)) < 1e-6 and abs(float(raw_ty)) < 1e-6 and has_cont:
                raw_tx = raw_ty = None
            ignored_redundant_dxy = False
            if raw_tx is not None and raw_ty is not None:
                # Mode A: Absolute world object-center XY (never double-add dx/dy!)
                tgt_cx = float(raw_tx) / 100.0
                tgt_cy = float(raw_ty) / 100.0
                if abs(dx) > 1e-4 or abs(dy) > 1e-4:
                    ignored_redundant_dxy = True
            else:
                # Mode B: Container-relative XY offset
                cc = obs.scene_objects_w[cont_id]["center_w"]
                tgt_cx = float(cc[0]) + dx
                tgt_cy = float(cc[1]) + dy

            hand_tx = tgt_cx + hmb_x
            hand_ty = tgt_cy + hmb_y

            # Generic release Z: honor Planner's explicit `target_z_cm` (desired object base Z) when given,
            # else derive from live container top (+ hmb_z for consistent object-bottom clearance) or live object rest Z.
            if args.get("target_z_cm") is not None and float(args["target_z_cm"]) > 10.0:
                desired_base_z = float(args["target_z_cm"]) / 100.0 + dz
                raw_place_z = desired_base_z + obj_hz + hmb_z
            elif has_cont:
                ci = obs.scene_objects_w[cont_id]
                cont_top = float(ci["center_w"][2]) + float((ci.get("half_extents_w") or [0.1, 0.1, 0.04])[2])
                raw_place_z = cont_top + obj_hz + hmb_z + 0.025 + dz
            else:
                rest_z = self._rest_z.get(held_id, self.ws_z[0] + obj_hz)
                raw_place_z = rest_z + max(0.01, hmb_z) + 0.01 + dz

            place_clamped: dict[str, dict[str, Any]] = {}
            hand_tx = clamp_with_log("target_x_cm", hand_tx * 100.0, self.ws_x[0] * 100.0, self.ws_x[1] * 100.0, place_clamped) / 100.0
            hand_ty = clamp_with_log("target_y_cm", hand_ty * 100.0, self.ws_y[0] * 100.0, self.ws_y[1] * 100.0, place_clamped) / 100.0
            place_z = clamp_with_log("target_z_cm", raw_place_z * 100.0, self.ws_z[0] * 100.0, self.ws_z[1] * 100.0, place_clamped) / 100.0

            # Symmetric L/R generic 2D path obstacle clearance (no arm-specific hacks):
            # Scans all non-held scene objects along/near carry path; gives articulated objects extra sweep radius.
            nearby_top = place_z
            for oid, oi in obs.scene_objects_w.items():
                if oid == held_id or not isinstance(oi, dict) or "center_w" not in oi or "half_extents_w" not in oi:
                    continue
                oc = oi["center_w"]
                oh = oi["half_extents_w"]
                is_artic = isinstance(oi.get("qpos"), dict) and bool(oi["qpos"])
                r_pad = (2.0 * float(oh[0]) + 0.12) if is_artic else (max(float(oh[0]), float(oh[1])) + 0.12)
                if (has_cont and oid == cont_id) or (
                    _point_to_segment_2d_dist(float(oc[0]), float(oc[1]), gp[0], gp[1], hand_tx, hand_ty) <= r_pad
                ):
                    extra_clear = 0.08 if is_artic else 0.05
                    nearby_top = max(nearby_top, float(oc[2]) + float(oh[2]) + extra_clear + obj_hz + hmb_z)
            transit_z = min(self.ws_z[1] - 0.08, max(gp[2], place_z + 0.08, nearby_top))

            active_q = self._active_quat[arm] or self.bp.default_quat(arm)
            waypoints = [
                [gp[0], gp[1], transit_z],
                [hand_tx, hand_ty, transit_z],
                [hand_tx, hand_ty, min(transit_z, place_z + 0.055)],
                [hand_tx, hand_ty, place_z],
            ]
            tp_res = self.bp.transport_and_place(
                obs,
                waypoints,
                arm=arm,
                release=True,
                retract_up_dz=max(0.14, min(0.22, transit_z - place_z)),
                bump_deg=hold_tighten,
                target_quat=active_q,
            )
            if isinstance(tp_res, tuple):
                obs, tp_info = tp_res
            else:
                obs, tp_info = tp_res, {}
            released_ok = bool(tp_info.get("released", False)) if tp_info else True
            if released_ok:
                obs = self.bp.retract_arm(obs, arm, hold_grip=False)
                self._clear_arm(arm)
            else:
                # Pre-release IK reach guard or unconfirmed tactile release — keep live hold synced!
                self._sync_held_state(obs)
            info["placed_object"] = held_id
            info["released"] = released_ok
            info["release_stuck"] = bool(tp_info.get("release_stuck", False))
            info["ik_unreachable"] = bool(tp_info.get("ik_unreachable", False))
            info["target_xy_cm"] = [round(tgt_cx * 100.0, 1), round(tgt_cy * 100.0, 1)]
            info["place_z_cm"] = round(place_z * 100.0, 1)
            info["transit_z_cm"] = round(transit_z * 100.0, 1)
            for k in (
                "ik_max_err_cm",
                "final_ik_err_cm",
                "final_xy_err_cm",
                "final_ori_err_deg",
                "actual_hand_xy_cm",
                "joint_limit_near",
                "abort_reason",
                "release_diag",
            ):
                if tp_info.get(k) is not None:
                    info[k] = tp_info[k]
            if place_clamped:
                info["clamped_params"] = place_clamped
            if ignored_redundant_dxy:
                info["ignored_redundant_dxy_cm"] = [round(dx * 100.0, 1), round(dy * 100.0, 1)]
            if held_id in obs.scene_objects_w:
                oc_after = obs.scene_objects_w[held_id]["center_w"]
                info["object_after_cm"] = [round(float(c) * 100.0, 1) for c in oc_after]
                info["target_vs_actual_xy_cm"] = [
                    round((float(oc_after[0]) - tgt_cx) * 100.0, 1),
                    round((float(oc_after[1]) - tgt_cy) * 100.0, 1),
                ]

        # ----------------------------------------------------- 5. release_and_retract
        elif action == "release_and_retract":
            rel_dz_m = float(args.get("dz_cm")) / 100.0 if args.get("dz_cm") is not None else 0.025
            rel_dy_m = float(args.get("dy_cm")) / 100.0 if args.get("dy_cm") is not None else -0.22
            held_q = (
                compose_wrist_offset(self._base_quat[arm], *self._wrist_offset[arm])
                if self._base_quat.get(arm) is not None
                else None
            )
            obs = self.bp.release_and_retract(
                obs,
                arm=arm,
                opp_deg=opp_deg,
                clamp_f=clamp_f,
                clear_dz_m=rel_dz_m,
                pull_dy_m=rel_dy_m,
                held_quat=held_q,
                ws_y_bounds=self.ws_y,
                ws_z_bounds=self.ws_z,
            )
            rel_diag = dict(getattr(self.bp, "last_release_info", {}) or {})
            rel_confirmed = bool(rel_diag.get("release_confirmed", False))
            if rel_confirmed:
                self._clear_arm(arm)
                if hasattr(self, "_unresolved_contact"):
                    self._unresolved_contact[arm] = None
            else:
                prev_held = self._held_obj.get(arm)
                self._sync_held_state(obs)
                if self._has_active_object_contact(obs, arm, min_sum_n=0.25):
                    self._mark_unresolved_contact(arm, prev_held or (getattr(self, "_unresolved_contact", {}) or {}).get(arm))
            info["release_confirmed"] = rel_confirmed
            if rel_diag:
                info["release_diag"] = rel_diag
            info["release_clear_dz_cm"] = round(rel_dz_m * 100.0, 1)
            info["release_pull_dy_cm"] = round(rel_dy_m * 100.0, 1)

        # ----------------------------------------------------- 6. retract_arm
        else:
            # Unified release state machine: an arm that may still hold/touch an object must PROVE release
            # (tactile + measured open posture) BEFORE sweeping away; never blindly clear the held tracker.
            arms_r = ["left", "right"] if arm == "both" else [arm]
            retract_ok: list[str] = []
            blocked: dict[str, Any] = {}
            unresolved = getattr(self, "_unresolved_contact", {}) or {}
            for a in arms_r:
                engaged = (
                    self._held_obj.get(a) is not None
                    or unresolved.get(a) is not None
                    or self._has_active_object_contact(obs, a, min_sum_n=0.35)
                )
                if engaged:
                    obs, rel_ok_a, rel_diag_a = self.bp._confirmed_open_release(
                        obs, a, primary_open_deg=_flat_open_hand_deg(a, opp_deg=5.0), release_force_n=0.5,
                        primary_duration_s=0.35, max_retries=2,
                    )
                    if not rel_ok_a:
                        self._mark_unresolved_contact(a, self._held_obj.get(a) or unresolved.get(a))
                        blocked[a] = rel_diag_a
                        continue
                retract_ok.append(a)
            for idx, a in enumerate(retract_ok):
                last = idx == len(retract_ok) - 1
                obs = self.bp.retract_arm(obs, a, hold_grip=False, settle_s=(0.6 if arm == "both" and last else 0.4))
            if retract_ok:
                obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
                prev_held = {a: self._held_obj.get(a) for a in retract_ok}
                self._sync_held_state(obs)
                still = {a: prev_held[a] for a in retract_ok if self._held_obj.get(a) is not None}
                if still:
                    info["contact_still_active"] = True
                    info["held_after_retract"] = still
            info["retracted"] = retract_ok if arm == "both" else (arm if retract_ok else None)
            if blocked:
                info["retract_blocked_release_unconfirmed"] = sorted(blocked)
                info["release_diag"] = blocked
                info["contact_unresolved"] = True

        obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
        return obs, info

    def _build_observable_telemetry(
        self,
        obs: HardwareObservation,
        round_idx: int,
        trace: list[dict[str, Any]],
    ) -> tuple[str, dict[str, dict[str, float]], dict[str, dict[str, float]], str]:
        """Build 100% observable, task-agnostic multi-modal telemetry (zero evaluator oracle flags)."""
        rf = {k: round(v, 2) for k, v in _finger_forces(obs, "right").items()}
        lf = {k: round(v, 2) for k, v in _finger_forces(obs, "left").items()}
        rgp = self.bp.grasp_point_w(obs, "right")
        lgp = self.bp.grasp_point_w(obs, "left")

        r_eng = [f for f, v in rf.items() if v >= 0.30]
        l_eng = [f for f, v in lf.items() if v >= 0.30]
        r_full = "thumb" in r_eng and len([f for f in r_eng if f != "thumb"]) >= 2
        l_full = "thumb" in l_eng and len([f for f in l_eng if f != "thumb"]) >= 2

        obj_ids = [oid for oid in self.tracked_objects if oid in obs.scene_objects_w] or list(obs.scene_objects_w.keys())
        cont_center = (
            obs.scene_objects_w[self.container_id]["center_w"]
            if (self.container_id and self.container_id in obs.scene_objects_w)
            else None
        )
        artic_top_z: dict[str, float] = {}
        obj_lines: list[str] = []

        for oid in obj_ids:
            oi = obs.scene_objects_w[oid]
            oc = oi["center_w"]
            oh = oi.get("half_extents_w") or [0.05, 0.05, 0.04]
            qpos = oi.get("qpos")
            if isinstance(qpos, dict) and qpos:
                artic_top_z[oid] = float(oc[2]) + float(oh[2])
                j_parts = [f"{jn}={float(jv):.3f} rad ({math.degrees(float(jv)):.1f} deg)" for jn, jv in qpos.items()]
                obj_lines.append(
                    f"  - {oid} [ARTICULATED]: outer AABB x[{(oc[0]-oh[0])*100:.1f}, {(oc[0]+oh[0])*100:.1f}] "
                    f"(w={oh[0]*200:.1f}) y[{(oc[1]-oh[1])*100:.1f}, {(oc[1]+oh[1])*100:.1f}] (d={oh[1]*200:.1f}) "
                    f"z[{(oc[2]-oh[2])*100:.1f}, {(oc[2]+oh[2])*100:.1f}] (h={oh[2]*200:.1f}) cm | joints: {', '.join(j_parts)}"
                )
            else:
                axis_u = self.upright_axes.get(oid, "z")
                is_held = oid in (self._held_obj["left"], self._held_obj["right"])
                is_horiz = self._is_horizontal.get(oid, False)
                tilt_s = _object_tilt_text(oi, axis_u, include_hint=is_held, is_horizontal=is_horiz)
                rest_z = self._rest_z.get(oid, float(oc[2]))
                dh_cm = (float(oc[2]) - rest_z) * 100.0
                r_cm = _object_horiz_radius_m(oi) * 100.0
                parts = [
                    f"pos=({oc[0]*100:+.1f}, {oc[1]*100:+.1f}, {oc[2]*100:.1f}) cm",
                    f"size=({oh[0]*200:.1f}x{oh[1]*200:.1f}x{oh[2]*200:.1f}) cm",
                ]
                is_elongated = self._is_elongated.get(oid, False) or (
                    max(float(oh[0]), float(oh[1])) / max(1e-3, min(float(oh[0]), float(oh[1]))) >= 1.25
                )
                if oid == self.container_id:
                    # Rotation-invariant horizontal footprint for near-circular containers avoids
                    # yaw-inflated AABB overhang (up to sqrt(2)) while keeping exact Z extents.
                    rx_cm = float(oh[0]) * 100.0 if is_elongated else r_cm
                    ry_cm = float(oh[1]) * 100.0 if is_elongated else r_cm
                    parts.append(
                        f"x_span=[{oc[0]*100-rx_cm:+.1f}, {oc[0]*100+rx_cm:+.1f}], "
                        f"y_span=[{oc[1]*100-ry_cm:+.1f}, {oc[1]*100+ry_cm:+.1f}], "
                        f"bottom_z={(oc[2]-oh[2])*100:.1f}, top_z={(oc[2]+oh[2])*100:.1f} cm"
                    )
                if is_elongated:
                    lidx = self._long_axis_idx.get(oid, _detect_long_axis_local_idx(oi))
                    ax_d = _long_axis_xy_deg(oi, lidx)
                    yl = _recommended_straddle_yaw_deg(ax_d, "left")
                    yr = _recommended_straddle_yaw_deg(ax_d, "right")
                    parts.append(f"long_axis={ax_d:+.1f}deg (L_yaw={yl:+.1f}, R_yaw={yr:+.1f})")
                else:
                    parts.append(f"horiz_r≈{r_cm:.1f}cm (x[{oc[0]*100-r_cm:.1f}, {oc[0]*100+r_cm:.1f}], y[{oc[1]*100-r_cm:.1f}, {oc[1]*100+r_cm:.1f}])")
                parts.append(tilt_s)
                if oi.get("tilt_known") is False and not is_held:
                    parts.append(
                        f"tilt_evidence=UNKNOWN (assumed upright; {oi.get('pose_evidence') or 'unsupported_shape_assumption'}) "
                        "-> do not trust tilt=0; re-observe from a clearer view before tilt-sensitive actions"
                    )
                t_state = str(oi.get("track_state") or "")
                if t_state in ("stale_hold", "expired"):
                    age_s = oi.get("obs_age_s")
                    age_txt = f"{float(age_s):.0f}s" if age_s is not None else "unknown"
                    parts.append(
                        f"TRACK={t_state.upper()} (NOT re-detected for {int(oi.get('consecutive_misses') or 0)} SAM3 call(s), "
                        f"last measured {age_txt} ago; position is a HELD-OVER ESTIMATE, may have moved/fallen/been occluded)"
                    )
                if abs(dh_cm) >= 0.5 or is_held:
                    parts.append(f"dh_above_rest={dh_cm:+.1f}cm (rest_z={rest_z*100:.1f}cm)")
                if cont_center is not None and oid != self.container_id:
                    dx_c = (float(oc[0]) - float(cont_center[0])) * 100.0
                    dy_c = (float(oc[1]) - float(cont_center[1])) * 100.0
                    dz_c = (float(oc[2]) - float(cont_center[2])) * 100.0
                    parts.append(f"offset_from_{self.container_id}=({dx_c:+.1f}, {dy_c:+.1f}, {dz_c:+.1f})cm")
                tag = " [CONTAINER]" if oid == self.container_id else ""
                obj_lines.append(f"  - {oid}{tag}: " + " | ".join(parts))

        warnings_list: list[str] = []
        hand_lines: list[str] = []
        for arm_n, gp_a, f_a, eng_a, full_a in (
            ("right", rgp, rf, r_eng, r_full),
            ("left", lgp, lf, l_eng, l_full),
        ):
            held = self._held_obj[arm_n]
            extra = ""
            if held and held in obs.scene_objects_w:
                hc = obs.scene_objects_w[held]["center_w"]
                hmo = [(gp_a[i] - float(hc[i])) * 100.0 for i in range(3)]
                palm_pose_a = obs.left_palm_pose_w if (arm_n == "left" and obs.left_palm_pose_w) else obs.palm_pose_w
                palm_z_a = float(palm_pose_a[2]) if palm_pose_a and len(palm_pose_a) >= 3 else gp_a[2]
                extra = (
                    f" | holding=`{held}` | hand_minus_held=({hmo[0]:+.1f}, {hmo[1]:+.1f}, {hmo[2]:+.1f})cm "
                    f"| palm_z={palm_z_a*100:.1f}cm "
                    f"| wrist_offset=(p={self._wrist_offset[arm_n][0]:+.1f}, r={self._wrist_offset[arm_n][1]:+.1f})deg"
                )
                for aid, az in artic_top_z.items():
                    extra += (
                        f" | below_{aid}_z_max={(az - gp_a[2])*100:+.1f}cm"
                        f" (palm_below_z_max={(az - palm_z_a)*100:+.1f}cm)"
                    )
            ww = _wrist_limit_and_stall_warning(trace, arm_n, self._wrist_offset[arm_n], self._wrist_ori_err[arm_n], held is not None)
            mw = _move_obstruction_warning(trace, arm_n, held is not None, full_a)
            if ww:
                warnings_list.append(ww)
            if mw:
                warnings_list.append(mw)
            hand_lines.append(
                f"  - {arm_n.upper()} hand: gp=({gp_a[0]*100:+.1f}, {gp_a[1]*100:+.1f}, {gp_a[2]*100:.1f}) cm{extra}\n"
                f"    forces(N)={f_a} (engaged>=0.3N: {eng_a}, full_contact={'YES' if full_a else 'NO'})"
            )
            u_oid = (getattr(self, "_unresolved_contact", {}) or {}).get(arm_n)
            if u_oid is not None:
                warnings_list.append(
                    f"[RELEASE UNCONFIRMED] {arm_n} hand may still be engaged with `{u_oid}` (tactile/posture release not proven). "
                    f"Only `release_and_retract(arm='{arm_n}')` is allowed for this arm until release is confirmed."
                )

        last_info = trace[-1]["info"] if trace else {}
        if (
            isinstance(last_info, dict)
            and last_info.get("action") == "grasp_object"
            and not last_info.get("held_ok")
            and float(last_info.get("ik_desc_err_cm") or 0.0) >= 8.0
        ):
            bad_arm = str(last_info.get("arm") or "left")
            alt_arm = "right" if bad_arm == "left" else "left"
            warnings_list.append(
                f"⚠️ ARM_OBSTRUCTION_OR_REACH_LIMIT: Last `{bad_arm}` grasp stalled during descent "
                f"(ik_desc_err={float(last_info['ik_desc_err_cm']):.1f} cm, held=False) — likely blocked by an open hinged door "
                f"or arm reach limit! Switch to the opposite unobstructed arm (`{alt_arm}`) instead of retrying `{bad_arm}`."
            )
        elif (
            isinstance(last_info, dict)
            and (
                (last_info.get("action") == "place_object" and last_info.get("release_stuck"))
                or (last_info.get("action") == "release_and_retract" and last_info.get("release_confirmed") is False)
            )
        ):
            bad_arm = str(last_info.get("arm") or "left")
            rdiag = last_info.get("release_diag") or {}
            warnings_list.append(
                f"⚠️ RELEASE_UNCONFIRMED: Last `{bad_arm}` open-release did NOT clear tactile contact "
                f"(residual_sum={rdiag.get('residual_force_sum_n')}N, forces={rdiag.get('residual_forces_n')}) — "
                f"retraction was halted to avoid dragging/toppling the object. Call `release_and_retract(arm='{bad_arm}')` or adjust height gently."
            )
        elif (
            isinstance(last_info, dict)
            and last_info.get("action") == "place_object"
            and (last_info.get("ik_unreachable") or last_info.get("released") is False)
        ):
            bad_arm = str(last_info.get("arm") or "left")
            side_hint = "x <= 0 cm (left side)" if bad_arm == "left" else "x >= 0 cm (right side)"
            warnings_list.append(
                f"⚠️ PLACE_IK_UNREACHABLE_ABORT: Last `{bad_arm}` `place_object` to target_xy={last_info.get('target_xy_cm')}cm "
                f"exceeded pre-release IK reach guard (final_xy_err={last_info.get('final_xy_err_cm')}cm, "
                f"actual_hand_xy={last_info.get('actual_hand_xy_cm')}cm) — release was ABORTED and object remains safely held! "
                f"Choose a closer reachable coordinate on the {bad_arm} arm's own side ({side_hint})."
            )
        recent_acts = [f"R{t['round']}:{t.get('arm')}:{t.get('action')}({t.get('object_id') or ''})" for t in trace[-6:]]
        status_summary = (
            f"Round {round_idx}/{self.max_rounds}\n"
            f"【Observed Scene Objects (raw 3D perception & articulation qpos; judge stage progress yourself)】\n"
            + "\n".join(obj_lines)
            + "\n【Hands】\n"
            + "\n".join(hand_lines)
            + ("\n" + "\n".join(warnings_list) if warnings_list else "")
            + f"\nLast action result: {json.dumps(last_info, ensure_ascii=False)}\n"
            f"Recent actions: {recent_acts}\n"
        )
        warn_str = "; ".join(warnings_list)
        return status_summary, {"right": rf, "left": lf}, {"right": rgp, "left": lgp}, warn_str

    def run_trial(self, trial_idx: int, seed: int) -> dict[str, Any]:
        t0 = time.monotonic()
        trial_dir = self.output_dir / f"trial_{trial_idx:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        trace_jsonl_path = trial_dir / "trace.jsonl"
        hist_start = len(self.vlm.history)
        record_vid = bool(self.cfg.get("video", {}).get("enabled", True))
        rst = self.client.reset_episode(seed=seed, jitter_cm=self.jitter_cm, record_video=record_vid)
        obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))

        self._reset_arm_state()
        table_z_cands: list[float] = []
        for oid, oi in obs.scene_objects_w.items():
            if isinstance(oi, dict) and "center_w" in oi:
                cz0 = float(oi["center_w"][2])
                he = oi.get("half_extents_w") or [0.05, 0.05, 0.04]
                hx0, hy0, hz0 = float(he[0]), float(he[1]), float(he[2])
                self._rest_z[oid] = cz0
                self._rest_hz[oid] = hz0
                self._long_axis_idx[oid] = _detect_long_axis_local_idx(oi)
                table_z_cands.append(cz0 - hz0)
                if not (isinstance(oi.get("qpos"), dict) and oi["qpos"]):
                    self._is_elongated[oid] = max(hx0, hy0) / max(1e-3, min(hx0, hy0)) >= 1.25
                    t0_deg, _, _ = _object_tilt_metrics(oi, self.upright_axes.get(oid, "z"))
                    self._is_horizontal[oid] = (oid not in self.upright_axes) and t0_deg >= 60.0 and hz0 < 0.045
        # Adapt lower workspace Z bound dynamically to observed support-surface height (supports table-height jitter)
        if table_z_cands:
            obs_table_z = min(table_z_cands)
            self.ws_z = (min(self._base_ws_z[0], max(0.55, obs_table_z - 0.03)), self._base_ws_z[1])
        else:
            self.ws_z = self._base_ws_z
        if not self.tracked_objects:
            self.tracked_objects = list(obs.scene_objects_w.keys())
            self.planner_schema = build_bimanual_planner_schema(self.tracked_objects)

        ref_z = (
            self._rest_z.get(self.container_id)
            if self.container_id
            else min(self._rest_z.values(), default=0.78)
        )
        ruler_z = float(ref_z if ref_z is not None else 0.78) + 0.08
        trace: list[dict[str, Any]] = []
        success = False
        termination = "max_rounds"
        verify_rejections = 0
        skill_catalog = self.skills.catalog_summary()

        print(
            f"\n[Trial {trial_idx + 1}] {self.task_name} 已重置 (seed={seed})，启动统一双臂 Agentic Harness "
            f"(最多 {self.max_rounds} 轮)... 输出目录: {trial_dir}",
            flush=True,
        )

        for r in range(1, self.max_rounds + 1):
            round_calls_before = len(self.vlm.history)
            self._sync_held_state(obs)
            # Benchmark-judge status via dedicated RPC for logging ONLY — NEVER in robot obs or Agent prompts!
            st_eval = self._query_benchmark_status(obs)

            cam = obs.cameras.get("cam_stereo_left") or next(iter(obs.cameras.values()), {})
            img = cam.get("rgb") or b""
            triple_img = b""
            if PIL_AVAILABLE:
                try:
                    triple_img = compose_bimanual_planner_triple_view_png(obs, ruler_z_m=ruler_z) or b""
                except Exception:
                    triple_img = b""
            if not triple_img:
                raw_triple = (obs.cameras.get("__planner_triple_view__") or {}).get("rgb") or b""
                if raw_triple:
                    try:
                        triple_img = overlay_world_x_ruler_on_png(
                            bytes(raw_triple), obs.cameras.get("cam_stereo_left"), ruler_z_m=ruler_z
                        )
                    except Exception:
                        triple_img = bytes(raw_triple)
            right_dual_img = ((obs.cameras.get("__annotated_dual_view__") or obs.cameras.get("cam_wrist_right") or {}).get("rgb")) or b""
            left_ann_img = ((obs.cameras.get("__annotated_dual_view_left__") or {}).get("rgb")) or b""
            if not left_ann_img and PIL_AVAILABLE and "cam_wrist_left" in obs.cameras:
                try:
                    p_cfg = self.cfg.get("perception", {})
                    left_ann_img = compose_annotated_dual_view_png(
                        obs,
                        arm="left",
                        wrist_cam_id="cam_wrist_left",
                        external_cam_id=p_cfg.get("external_camera_id", "cam_chest"),
                        fallback_external_cam_id=p_cfg.get("fallback_external_camera_id", "cam_stereo_left"),
                        crop_half_size_px=int(p_cfg.get("crop_half_size_px", 170)),
                        panel_size_px=tuple(p_cfg.get("panel_size_px", (480, 480))),
                        contact_threshold_n=float(p_cfg.get("contact_highlight_threshold_n", 0.02)),
                    )
                except Exception:
                    left_ann_img = b""
            left_wrist_img = left_ann_img or ((obs.cameras.get("cam_wrist_left") or {}).get("rgb") or b"")

            if img:
                (trial_dir / f"round_{r:02d}_view0.png").write_bytes(img)
            if triple_img:
                (trial_dir / f"round_{r:02d}_planner.png").write_bytes(triple_img)
            if right_dual_img:
                (trial_dir / f"round_{r:02d}_wrist.png").write_bytes(right_dual_img)
            if left_wrist_img:
                (trial_dir / f"round_{r:02d}_wrist_left.png").write_bytes(left_wrist_img)
            planner_images = [triple_img] if triple_img else [im for im in (img, right_dual_img, left_wrist_img) if im]

            status_summary, _, _, warn_str = self._build_observable_telemetry(obs, r, trace)
            if self.role_skill_bundle is not None:
                is_shared_mode = self.skill_mode == "compiled_shared"
                planner_role_body, _ = self.skills.compose_role_skill_stack(
                    role="planner",
                    bundle=self.role_skill_bundle,
                    general_skill="none",
                    primitive_skill="approach",
                    shared=is_shared_mode,
                )
                hdr_lbl = "【Compiled Shared Skill (Video-Derived)】" if is_shared_mode else "【Compiled Planner Private Skill (Video-Derived)】"
                task_skill_block = f"{hdr_lbl}\n{planner_role_body}\n\n"
            elif self.skills.enable_task:
                task_skill_body, _ = self.skills.compose_skill_stack(
                    task_skill=self.default_task_skill, general_skill="none", primitive_skill="approach"
                )
                task_skill_block = f"【Task Skill Guidance】\n{task_skill_body}\n\n"
            else:
                task_skill_block = ""
            planner_system = (
                f"{PLANNER_SYSTEM_PROMPT}\n\n"
                f"【Task Instruction】{self.task_cfg['instruction']}\n\n"
                f"{task_skill_block}"
                f"【Skill Catalog】\n{skill_catalog}"
            )
            planner_text = (
                f"{status_summary}\n"
                "Inspect the triple-view image (left: OVERVIEW with calibrated world-X ruler in cm, top-right: L-WRIST, bottom-right: R-WRIST) + observable 3D telemetry + tactile forces, judge task progress yourself, select the 3-layer Skill chain, and dispatch ONE universal action."
            )
            print(
                f"  [Round {r}/{self.max_rounds}] mode={self.skill_mode} | held(L={self._held_obj['left']}, R={self._held_obj['right']}) | "
                f"正在调用 Planner + 拇指⇄四指双边协商...",
                flush=True,
            )

            args = self.vlm.call_tool(
                agent_name="planner",
                system_prompt=planner_system,
                user_text=planner_text,
                images_png=planner_images,
                tool_schema=self.planner_schema,
            )
            action = str(args.get("action", "retract_arm"))
            arm = str(args.get("arm", "right"))
            if arm not in ("left", "right", "both"):
                arm = "right"
            stage = str(args.get("stage", ""))
            obj_id = str(args.get("object_id") or (self._held_obj.get(arm) if arm in ("left", "right") else "") or "")
            task_sk = str(args.get("task_skill") or self.default_task_skill).strip()
            gen_sk = str(args.get("general_skill") or "none").strip()
            if action == "grasp_object" and args.get("affordance") == "near_right_rim" and gen_sk in ("none", "rim_pinch"):
                gen_sk = "side_rim_pinch"
            # Align primitive skill card strictly to the physical action verb
            prim_sk = _ACTION_PRIMITIVE_SKILL.get(action, "approach")
            thumb_skill_text: str | None = None
            ff_skill_text: str | None = None
            if self.role_skill_bundle is not None:
                is_shared_mode = self.skill_mode == "compiled_shared"
                thumb_skill_text, th_res = self.skills.compose_role_skill_stack(
                    role="thumb",
                    bundle=self.role_skill_bundle,
                    general_skill=gen_sk,
                    primitive_skill=prim_sk,
                    shared=is_shared_mode,
                )
                ff_skill_text, _ = self.skills.compose_role_skill_stack(
                    role="four_fingers",
                    bundle=self.role_skill_bundle,
                    general_skill=gen_sk,
                    primitive_skill=prim_sk,
                    shared=is_shared_mode,
                )
                skill_text = thumb_skill_text
                skill_chain = (
                    f"{self.skill_mode}:{self.role_skill_bundle.name} -> "
                    f"general:{th_res['general_skill']} -> primitive:{th_res['primitive_skill']}"
                )
            else:
                skill_text, resolved = self.skills.compose_skill_stack(
                    task_skill=task_sk, general_skill=gen_sk, primitive_skill=prim_sk
                )
                skill_chain = resolved["chain"]

            # Stage A: Plan-level physical safety gate BEFORE Thumb/4F negotiation
            plan_ok, plan_errors = self._verify_plan_safety(obs, args)
            if not plan_ok:
                verify_rejections += 1
                plan_fb = "; ".join(plan_errors)
                print(f"    [Plan Verify 打回] {plan_errors}", flush=True)
                round_usage = summarize_usage(self.vlm.history[round_calls_before:], self.pricing)
                _append_jsonl(
                    trace_jsonl_path,
                    {
                        "round": r,
                        "attempt": 0,
                        "kind": "negotiation",
                        "skill_chain": skill_chain,
                        "status_summary": status_summary,
                        "transcript": [{"agent": "planner", "output": args}],
                        "verify": {"ok": False, "errors": plan_errors, "warnings": []},
                        "usage": round_usage,
                    },
                )
                trace.append(
                    {
                        "round": r,
                        "stage": stage,
                        "arm": arm,
                        "action": action,
                        "object_id": obj_id,
                        "skill_chain": skill_chain,
                        "args": args,
                        "info": {"verify_rejected": True, "feedback": plan_fb},
                        "status": st_eval,
                    }
                )
                continue

            # Active Eye-in-Hand Pre-Grasp Visual Inspection (generic, task-agnostic):
            # Before Thumb <-> Four-Finger negotiation chooses grasp parameters for `grasp_object`,
            # hover the open hand directly above `obj_id` and capture a fresh wrist close-up +
            # target-centered external zoom so both hand agents literally SEE the object & its contents!
            pregrasp_hover_info: dict[str, Any] | None = None
            if (
                action == "grasp_object"
                and arm in ("left", "right")
                and obj_id
                and obj_id in obs.scene_objects_w
                and self._held_obj.get(arm) is None
            ):
                aff_pre = str(args.get("affordance") or "top_center")
                if aff_pre not in ("top_center", "near_rim", "near_right_rim"):
                    aff_pre = "top_center"
                oi_pre = obs.scene_objects_w[obj_id]
                oh_pre = oi_pre.get("half_extents_w") or [0.05, 0.05, 0.04]
                init_hover_yaw: float | None = None
                if aff_pre == "top_center" and (
                    self._is_elongated.get(obj_id, False)
                    or max(float(oh_pre[0]), float(oh_pre[1])) / max(1e-3, min(float(oh_pre[0]), float(oh_pre[1]))) >= 1.25
                ):
                    lidx_pre = self._long_axis_idx.get(obj_id, _detect_long_axis_local_idx(oi_pre))
                    init_hover_yaw = _recommended_straddle_yaw_deg(_long_axis_xy_deg(oi_pre, lidx_pre), arm=arm)
                elif aff_pre == "near_right_rim":
                    init_hover_yaw = 25.0
                print(
                    f"    -> [主动预抓取视觉抵近] {arm} 手悬停至 `{obj_id}` ({aff_pre}) 正上方获取实时腕部特写...",
                    flush=True,
                )
                obs, pregrasp_hover_info = self.bp.pregrasp_hover(
                    obs, obj_id, arm=arm, affordance=aff_pre, initial_yaw_deg=init_hover_yaw
                )
                focus_pt = obs.scene_objects_w[obj_id]["center_w"] if obj_id in obs.scene_objects_w else None
                pre_dual_img, pre_th_img, pre_ff_img = self._render_role_dual_views(obs, arm, focus_point_w=focus_pt)
                if pre_dual_img:
                    (trial_dir / f"round_{r:02d}_pregrasp_wrist.png").write_bytes(pre_dual_img)
                    finger_images = [pre_dual_img]
                else:
                    finger_images = [left_ann_img] if (arm == "left" and left_ann_img) else ([right_dual_img] if right_dual_img else ([img] if img else []))
                if pre_th_img and self.private_tactile:
                    (trial_dir / f"round_{r:02d}_pregrasp_wrist_thumb.png").write_bytes(pre_th_img)
                if pre_ff_img and self.private_tactile:
                    (trial_dir / f"round_{r:02d}_pregrasp_wrist_4f.png").write_bytes(pre_ff_img)
                thumb_finger_images = [pre_th_img] if pre_th_img else list(finger_images)
                ff_finger_images = [pre_ff_img] if pre_ff_img else list(finger_images)
            elif arm == "left":
                l_sh, l_th, l_ff = self._render_role_dual_views(obs, "left")
                finger_images = [l_sh] if l_sh else ([im for im in (left_wrist_img, img) if im] or ([right_dual_img] if right_dual_img else []))
                thumb_finger_images = [l_th] if l_th else list(finger_images)
                ff_finger_images = [l_ff] if l_ff else list(finger_images)
            elif arm == "both":
                r_sh, r_th, r_ff = self._render_role_dual_views(obs, "right")
                l_sh, l_th, l_ff = self._render_role_dual_views(obs, "left")
                finger_images = [im for im in (r_sh or right_dual_img, l_sh or left_wrist_img) if im] or ([img] if img else [])
                thumb_finger_images = [im for im in (r_th, l_th) if im] or list(finger_images)
                ff_finger_images = [im for im in (r_ff, l_ff) if im] or list(finger_images)
            else:
                r_sh, r_th, r_ff = self._render_role_dual_views(obs, "right")
                finger_images = [r_sh] if r_sh else ([right_dual_img] if right_dual_img else ([img] if img else []))
                thumb_finger_images = [r_th] if r_th else list(finger_images)
                ff_finger_images = [r_ff] if r_ff else list(finger_images)

            # Generic per-object live geometry note for Thumb & Four-Finger Agents
            obj_geom_note = ""
            obj_tilt = ""
            if obj_id and obj_id in obs.scene_objects_w:
                oi = obs.scene_objects_w[obj_id]
                oc = oi["center_w"]
                oh = oi.get("half_extents_w") or [0.05, 0.05, 0.04]
                obj_tilt = _object_tilt_text(
                    oi,
                    self.upright_axes.get(obj_id, "z"),
                    is_horizontal=self._is_horizontal.get(obj_id, False),
                )
                obj_geom_note = (
                    f"Target `{obj_id}`: center=({oc[0]*100:+.1f}, {oc[1]*100:+.1f}, {oc[2]*100:.1f}) cm | "
                    f"size=({oh[0]*200:.1f}x{oh[1]*200:.1f}x{oh[2]*200:.1f}) cm | {obj_tilt}.\n"
                )
                if pregrasp_hover_info is not None and not pregrasp_hover_info.get("skipped"):
                    obj_geom_note += (
                        f"[LIVE EYE-IN-HAND PRE-GRASP VIEW] The open {arm} hand is now hovering directly above `{obj_id}` "
                        f"(hover_target={pregrasp_hover_info.get('hover_target_cm')} cm, "
                        f"hover_err={pregrasp_hover_info.get('hover_err_cm')} cm, "
                        f"hover_yaw={pregrasp_hover_info.get('hover_yaw_deg')} deg). "
                        "Inspect BOTH panels of the attached live image (Left: Eye-in-Hand Wrist Cam looking straight down onto the object/rim/contents; "
                        "Right: External Cam Target+FK Zoom centered on hand + 'OBJ') to visually verify rim clearance, object orientation, "
                        "and any obstacle resting near the intended contact zone before finalizing grasp parameters.\n"
                    )
                if (
                    self._is_elongated.get(obj_id, False)
                    or max(float(oh[0]), float(oh[1])) / max(1e-3, min(float(oh[0]), float(oh[1]))) >= 1.25
                ) and arm in ("left", "right"):
                    lidx = self._long_axis_idx.get(obj_id, _detect_long_axis_local_idx(oi))
                    ax_d = _long_axis_xy_deg(oi, lidx)
                    rec_y = _recommended_straddle_yaw_deg(ax_d, arm=arm)
                    rng_s = "[-15, +45]" if arm == "right" else "[-45, +15]"
                    obj_geom_note += (
                        f"Elongated horizontal footprint: long_axis_xy_deg={ax_d:+.1f}deg -> "
                        f"recommended_straddle_yaw_deg={rec_y:+.1f}deg (natural elbow-out range {rng_s} deg).\n"
                    )
                if action == "grasp_object" and args.get("affordance") in ("near_rim", "near_right_rim"):
                    # Report relative XY center AND XY bounding span of any smaller object sitting near/inside this container
                    cont_r = _object_horiz_radius_m(oi)
                    inside_notes = []
                    for other_id in self.tracked_objects:
                        if other_id == obj_id or other_id not in obs.scene_objects_w:
                            continue
                        oo = obs.scene_objects_w[other_id]
                        if isinstance(oo.get("qpos"), dict) and oo["qpos"]:
                            continue
                        ooc = oo["center_w"]
                        ooh = oo.get("half_extents_w") or [0.03, 0.03, 0.02]
                        dx_i, dy_i = (float(ooc[0]) - float(oc[0])) * 100.0, (float(ooc[1]) - float(oc[1])) * 100.0
                        hx_i, hy_i = float(ooh[0]) * 100.0, float(ooh[1]) * 100.0
                        if math.hypot(dx_i, dy_i) <= cont_r * 100.0 + 3.0:
                            inside_notes.append(
                                f"{other_id}_rel_center=[{dx_i:+.1f}, {dy_i:+.1f}]cm "
                                f"(x_span=[{dx_i-hx_i:+.1f}, {dx_i+hx_i:+.1f}], y_span=[{dy_i-hy_i:+.1f}, {dy_i+hy_i:+.1f}] vs rim_r≈{cont_r*100:.1f}cm)"
                            )
                    if inside_notes:
                        obj_geom_note += (
                            "Nearby/contained object relative footprints (-y = 6 o'clock near rim, +y = 12 o'clock far rim, +x = 3 o'clock): "
                            + ", ".join(inside_notes)
                            + ".\n"
                        )

            last_info = trace[-1]["info"] if trace else {}
            last_closure = last_info.get("forces_at_closure") if isinstance(last_info, dict) else None
            attempt_history = _attempt_history_text(trace, action, obj_id, role="shared")
            if self.private_tactile:
                thumb_attempt_history = _attempt_history_text(trace, action, obj_id, role="thumb")
                ff_attempt_history = _attempt_history_text(trace, action, obj_id, role="four_fingers")
            else:
                thumb_attempt_history = attempt_history
                ff_attempt_history = attempt_history

            verify_feedback = ""
            accepted = None
            fast_neg = self._non_grasp_fast_path_decision(obs, args)
            if fast_neg is not None:
                opp_deg, clamp_f, fine_params, roles, neg_transcript, neg_summary = fast_neg
                round_usage = summarize_usage(self.vlm.history[round_calls_before:], self.pricing)
                _append_jsonl(
                    trace_jsonl_path,
                    {
                        "round": r,
                        "attempt": 0,
                        "kind": "negotiation",
                        "skill_chain": skill_chain,
                        "status_summary": status_summary,
                        "transcript": [{"agent": "planner", "output": args}] + neg_transcript,
                        "verify": {"ok": True, "errors": [], "warnings": []},
                        "fast_path": True,
                        "usage": round_usage,
                    },
                )
                accepted = (opp_deg, clamp_f, fine_params, roles, neg_summary, [])
            else:
                for attempt in range(self.max_verify_retries + 1):
                    opp_deg, clamp_f, fine_params, roles, neg_transcript, neg_summary = self._negotiate_round(
                        obs,
                        plan_args=args,
                        skill_text=skill_text,
                        skill_chain=skill_chain,
                        finger_images=finger_images,
                        obj_tilt=obj_tilt,
                        attempt_history=attempt_history,
                        last_closure_forces=last_closure,
                        verify_feedback=verify_feedback,
                        wrist_warning=warn_str,
                        object_geom_note=obj_geom_note,
                        thumb_skill_text=thumb_skill_text,
                        four_finger_skill_text=ff_skill_text,
                        thumb_images=thumb_finger_images,
                        ff_images=ff_finger_images,
                        thumb_attempt_history=thumb_attempt_history,
                        ff_attempt_history=ff_attempt_history,
                    )
                    ok, v_errors, v_warnings, opp_c, clamp_c = self._verify_negotiation(
                        action, arm, opp_deg, clamp_f, roles, fine_params=fine_params, obj_tilt=obj_tilt
                    )
                    round_usage = summarize_usage(self.vlm.history[round_calls_before:], self.pricing)
                    _append_jsonl(
                        trace_jsonl_path,
                        {
                            "round": r,
                            "attempt": attempt,
                            "kind": "negotiation",
                            "skill_chain": skill_chain,
                            "status_summary": status_summary,
                            "transcript": [{"agent": "planner", "output": args}] + neg_transcript,
                            "verify": {"ok": ok, "errors": v_errors, "warnings": v_warnings},
                            "usage": round_usage,
                        },
                    )
                    if ok:
                        accepted = (opp_c, clamp_c, fine_params, roles, neg_summary, v_warnings)
                        break
                    verify_rejections += 1
                    verify_feedback = "; ".join(v_errors)
                    print(f"    [Verify 打回 #{attempt + 1}] {v_errors}", flush=True)

            round_usage = summarize_usage(self.vlm.history[round_calls_before:], self.pricing)
            cum_usage = summarize_usage(self.vlm.history[hist_start:], self.pricing)
            print(
                f"    -> Token 消耗: 本轮[{format_usage_brief(round_usage)}] | 累计[{format_usage_brief(cum_usage)}]",
                flush=True,
            )

            if accepted is None:
                trace.append(
                    {
                        "round": r,
                        "stage": stage,
                        "arm": arm,
                        "action": action,
                        "object_id": obj_id,
                        "skill_chain": skill_chain,
                        "args": args,
                        "info": {"verify_rejected": True, "feedback": verify_feedback},
                        "status": st_eval,
                    }
                )
                continue

            opp_c, clamp_c, fine_c, roles, neg_summary, v_warnings = accepted
            if neg_summary.get("fast_path_skipped"):
                print(
                    f"    -> [Fast-Path · 0 额外指端调用] [{skill_chain}] | {arm}:{action}({obj_id}) ({neg_summary.get('fast_path_reason')})",
                    flush=True,
                )
            else:
                print(
                    f"    -> 协商通过 ({neg_summary.get('negotiation_mode', 'serial')}): [{skill_chain}] | {arm}:{action}({obj_id}) | "
                    f"拇指(opp={opp_c:.0f}°, F={clamp_c:.1f}N, d={fine_c['grasp_depth_cm']:.1f}cm, rim={fine_c['rim_angle_deg']}) | "
                    f"四指(spr={fine_c['finger_spread_deg']:+.0f}°, bump={fine_c['preload_bump_deg']:.0f}°)={roles}",
                    flush=True,
                )
            obs, info = self._execute_action(
                obs,
                args,
                r,
                opp_c,
                clamp_c,
                fine_c,
                roles,
                neg_summary,
                object_geom_note=obj_geom_note,
                thumb_skill_text=thumb_skill_text,
                four_finger_skill_text=ff_skill_text,
                fallback_images=finger_images,
                fallback_thumb_images=thumb_finger_images,
                fallback_ff_images=ff_finger_images,
                trial_dir=trial_dir,
                trace_jsonl_path=trace_jsonl_path,
            )
            if pregrasp_hover_info is not None:
                info["pregrasp_hover"] = pregrasp_hover_info
            st_after = self._query_benchmark_status(obs)
            rf_after = {k: round(v, 2) for k, v in _finger_forces(obs, "right").items()}
            lf_after = {k: round(v, 2) for k, v in _finger_forces(obs, "left").items()}
            r_phal_after = _phalange_breakdown(obs, "right")
            l_phal_after = _phalange_breakdown(obs, "left")
            wall_now = round(time.monotonic() - t0, 1)
            sim_now = round(float(obs.sim_time_s), 2)
            _append_jsonl(
                trace_jsonl_path,
                {
                    "round": r,
                    "kind": "execution",
                    "arm": arm,
                    "action": action,
                    "object_id": obj_id,
                    "wall_s": wall_now,
                    "sim_time_s": sim_now,
                    "right_forces": rf_after,
                    "left_forces": lf_after,
                    "right_phalanges": r_phal_after,
                    "left_phalanges": l_phal_after,
                    "info": info,
                    "status": st_after,
                    "verify_warnings": v_warnings,
                },
            )
            trace.append(
                {
                    "round": r,
                    "stage": stage,
                    "arm": arm,
                    "action": action,
                    "object_id": obj_id,
                    "wall_s": wall_now,
                    "sim_time_s": sim_now,
                    "right_forces": rf_after,
                    "left_forces": lf_after,
                    "right_phalanges": r_phal_after,
                    "left_phalanges": l_phal_after,
                    "skill_chain": skill_chain,
                    "args": args,
                    "negotiation": neg_summary,
                    "info": info,
                    "status": st_after,
                }
            )
            # Benchmark-protocol early stop (disclosed in run metadata). Disable with
            # tasks.<task>.official_success_early_stop=false or AGENTIC_NO_OFFICIAL_EARLY_STOP=1 so the episode
            # terminates only on the agent's own observable completion / round budget.
            if st_after.get("official_success") and bool(self.task_cfg.get("official_success_early_stop", True)):
                if self._held_obj.get("left") is None and self._held_obj.get("right") is None:
                    success = True
                    termination = "official_success"
                    break
                print(
                    f"    -> [早停门控] 官方评估已达标但手部仍持物 (L={self._held_obj.get('left')}, R={self._held_obj.get('right')})，继续完成放置释放后再结算！",
                    flush=True,
                )

            # Generic early-stop if any non-articulated tracked object fell off the table to the floor
            fell_obj = None
            for oid in self.tracked_objects:
                oi = obs.scene_objects_w.get(oid)
                if not oi or (isinstance(oi.get("qpos"), dict) and oi["qpos"]):
                    continue
                if float(oi["center_w"][2]) < 0.50:
                    fell_obj = (oid, float(oi["center_w"][2]))
                    break
            if fell_obj is not None:
                termination = f"{fell_obj[0]}_dropped_to_floor"
                print(f"    -> [早停] {fell_obj[0]} 掉下桌面 (z={fell_obj[1]:.2f}m)，立即停止！", flush=True)
                break

        # Capture true post-final-action terminal observable images & sensor snapshot for critic/evolver
        try:
            self._sync_held_state(obs)
            final_cam = obs.cameras.get("cam_stereo_left") or next(iter(obs.cameras.values()), {})
            final_img = final_cam.get("rgb") or b""
            final_triple = b""
            if PIL_AVAILABLE:
                try:
                    final_triple = compose_bimanual_planner_triple_view_png(obs, ruler_z_m=ruler_z) or b""
                except Exception:
                    final_triple = b""
            if not final_triple:
                raw_ft = (obs.cameras.get("__planner_triple_view__") or {}).get("rgb") or b""
                if raw_ft:
                    try:
                        final_triple = overlay_world_x_ruler_on_png(
                            bytes(raw_ft), obs.cameras.get("cam_stereo_left"), ruler_z_m=ruler_z
                        )
                    except Exception:
                        final_triple = bytes(raw_ft)
            final_r_img = ((obs.cameras.get("__annotated_dual_view__") or obs.cameras.get("cam_wrist_right") or {}).get("rgb")) or b""
            final_l_img = ((obs.cameras.get("__annotated_dual_view_left__") or obs.cameras.get("cam_wrist_left") or {}).get("rgb")) or b""
            if final_img:
                (trial_dir / "final_view0.png").write_bytes(final_img)
            if final_triple:
                (trial_dir / "final_planner.png").write_bytes(final_triple)
            if final_r_img:
                (trial_dir / "final_wrist.png").write_bytes(final_r_img)
            if final_l_img:
                (trial_dir / "final_wrist_left.png").write_bytes(final_l_img)
            final_status_summary, final_forces, _, _ = self._build_observable_telemetry(obs, len(trace) + 1, trace)
            _append_jsonl(
                trace_jsonl_path,
                {
                    "round": len(trace) + 1,
                    "kind": "final_state",
                    "after_round": len(trace),
                    "status_summary": final_status_summary,
                    "right_forces": final_forces["right"],
                    "left_forces": final_forces["left"],
                    "final_planner_image": "final_planner.png" if final_triple else "",
                    "final_view0_image": "final_view0.png" if final_img else "",
                },
            )
        except Exception as exc:
            print(f"[final-state] snapshot warning: {exc}", flush=True)

        video_path = ""
        if record_vid:
            try:
                vid = self.client.export_episode_video()
                if vid.get("mp4_bytes"):
                    vp = trial_dir / "episode.mp4"
                    vp.write_bytes(vid["mp4_bytes"])
                    video_path = str(vp)
            except Exception as exc:
                print(f"[video] export skipped: {exc}", flush=True)

        trial_recs = self.vlm.history[hist_start:]
        usage = summarize_usage(trial_recs, self.pricing)
        result = {
            "model": self.vlm.model,
            "trial": trial_idx,
            "seed": seed,
            "success": success,
            "rounds": len(trace),
            "termination": termination,
            "wall_time_s": round(time.monotonic() - t0, 2),
            "llm_calls": len(trial_recs),
            "verify_rejections": verify_rejections,
            "video_path": video_path,
            "reset_info": rst,
            "final_metrics": self._query_benchmark_status(obs),
            "failure_analysis": {"tags": [] if success else ["incomplete_official_stages"]},
            "token_usage": usage,
        }
        (trial_dir / "trace.json").write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        (trial_dir / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        timeline_path = ""
        try:
            tl = render_tactile_timeline(trial_dir)
            if tl is not None:
                timeline_path = str(tl)
        except Exception:
            pass
        print(
            f"  [Trial {trial_idx + 1} done] success={success} rounds={len(trace)} "
            f"llm_calls={len(trial_recs)} {format_usage_brief(usage)}"
            + (f" tactile={timeline_path}" if timeline_path else ""),
            flush=True,
        )
        return result


# Backwards-compatible alias
BimanualRuntimeLoop = BimanualHarness
