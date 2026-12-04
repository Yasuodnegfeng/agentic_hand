"""Bilateral Intra-Hand Negotiation Engine: Thumb Agent <-> Four-Finger Agent.

Implements the three core multi-agent interaction mechanisms inside one 20-DOF ShadowHand:
  1. Disjoint Bilateral Control Spaces:
     - Thumb Agent owns thumb opposition (THJ5), thumb normal clamp force, and hand fulcrum geometry.
     - Four-Finger Agent independently owns per-finger roles, per-finger clamp forces (I/M/R/L),
       finger abduction spread (FFJ4/MFJ4/RFJ4/LFJ4), and preload/hold stiffness.
  2. Hybrid Shared-Macro + Private Fine-Grained Tactile Views (ablation-toggleable):
     - Both agents share macro task context, dual-view wrist image, and object geometry/tilt.
     - Thumb Agent sees ONLY thumb's private 3-phalange forces + thumb joint angles.
     - Four-Finger Agent sees ONLY the four fingers' private 12-phalange force matrix,
       left-right load skew, and J4 abduction state.
  3. Structured Multi-Round Force-Closure Contract Bargaining (up to `max_negotiation_rounds`):
     - Thumb issues a fulcrum contract; Four-Finger evaluates force-closure balance against its
       private 12-phalange tactile state and returns either consensus or a structured numeric
       counter-proposal. Early-exits on round 1 when both agree (zero extra cost on easy steps).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Any

from .l1_contract import L1_LIMITS, render_l1_contract
from .sdk_spec import (
    CONTACT_PHALANGES,
    FOUR_FINGER_JOINTS,
    FOUR_FINGER_NAMES,
    HardwareObservation,
    LEFT_CONTACT_PHALANGES,
    LEFT_FOUR_FINGER_JOINTS,
    LEFT_THUMB_JOINTS,
    THUMB_JOINTS,
)


def _finger_totals_from_obs(obs: HardwareObservation, arm: str) -> dict[str, float]:
    fmap = obs.left_phalange_forces_n if arm == "left" else obs.phalange_forces_n
    return {f: round(sum(links.values()), 2) for f, links in fmap.items()}


def _phalange_map(obs: HardwareObservation, arm: str) -> dict[str, dict[str, float]]:
    return obs.left_phalange_forces_n if arm == "left" else obs.phalange_forces_n


def _format_thumb_block(
    obs: HardwareObservation,
    arm: str,
    *,
    last_closure_forces: dict[str, float] | None = None,
    header: str | None = None,
    include_privacy_note: bool = True,
) -> str:
    fmap = _phalange_map(obs, arm)
    cmap = LEFT_CONTACT_PHALANGES if arm == "left" else CONTACT_PHALANGES
    tj = LEFT_THUMB_JOINTS if arm == "left" else THUMB_JOINTS
    t_links = fmap.get("thumb", {})
    distal_k, mid_k, prox_k = cmap["thumb"]
    d_f = round(float(t_links.get(distal_k, 0.0)), 2)
    m_f = round(float(t_links.get(mid_k, 0.0)), 2)
    p_f = round(float(t_links.get(prox_k, 0.0)), 2)
    t_sum = round(d_f + m_f + p_f, 2)
    t_joints = {j: round(float(obs.joint_pos_deg.get(j, 0.0)), 1) for j in tj}

    alerts: list[str] = []
    if t_sum >= 35.0:
        alerts.append(f"HIGH_LOAD(thumb={t_sum:.1f}N >= 35N: normal heavy load or tight pinch; avoid adding extra hold_tighten_deg)")
    elif t_sum >= 0.35:
        alerts.append("ENGAGED(stable thumb contact)")
    else:
        alerts.append("FREE(no thumb contact)")

    lines = [
        header or f"【Thumb Private Tactile ({arm} arm — 3 phalanges only)】",
        f"  thumb_total={t_sum:.2f}N (distal/tip={d_f:.2f}N, middle={m_f:.2f}N, proximal={p_f:.2f}N) | status={', '.join(alerts)}",
        f"  thumb_joints(deg)={t_joints}",
    ]
    if last_closure_forces and "thumb" in last_closure_forces:
        lines.append(f"  previous_grasp_closure_thumb={float(last_closure_forces['thumb']):.2f}N")
    if include_privacy_note:
        lines.append(
            "  (Note: the four fingers' 12-phalange tactile readings are PRIVATE to the Four-Finger Agent; "
            "rely on its structured counter-proposal to learn about opposing-side obstructions or load skew.)"
        )
    return "\n".join(lines) + "\n"


def _format_four_fingers_block(
    obs: HardwareObservation,
    arm: str,
    *,
    last_closure_forces: dict[str, float] | None = None,
    header: str | None = None,
    include_privacy_note: bool = True,
) -> str:
    fmap = _phalange_map(obs, arm)
    cmap = LEFT_CONTACT_PHALANGES if arm == "left" else CONTACT_PHALANGES
    fj = LEFT_FOUR_FINGER_JOINTS if arm == "left" else FOUR_FINGER_JOINTS

    per_f_lines: list[str] = []
    totals: dict[str, float] = {}
    j4_deg: dict[str, float] = {}
    for f in FOUR_FINGER_NAMES:
        links = fmap.get(f, {})
        dk, mk, pk = cmap[f]
        df = round(float(links.get(dk, 0.0)), 2)
        mf = round(float(links.get(mk, 0.0)), 2)
        pf = round(float(links.get(pk, 0.0)), 2)
        tot = round(df + mf + pf, 2)
        totals[f] = tot
        j4_deg[f] = round(float(obs.joint_pos_deg.get(fj[f][0], 0.0)), 1)
        per_f_lines.append(f"  {f:6s}: total={tot:5.2f}N (tip={df:.2f}, mid={mf:.2f}, prox={pf:.2f}) | J4={j4_deg[f]:+.1f}deg")

    rad_sum = totals["index"] + totals["middle"]
    uln_sum = totals["ring"] + totals["little"]
    total_4f = rad_sum + uln_sum
    engaged = [f for f, v in totals.items() if v >= 0.30]
    hot = [f for f, v in totals.items() if v >= 35.0]
    if total_4f < 0.30:
        balance_diag = "FREE(no four-finger contact)"
    else:
        skew = (rad_sum - uln_sum) / max(total_4f, 1e-3)
        if abs(skew) <= 0.35:
            skew_s = "balanced_across_I+M_and_R+L"
        elif skew > 0.35:
            skew_s = f"radial_heavy(I+M={rad_sum:.1f}N >> R+L={uln_sum:.1f}N)"
        else:
            skew_s = f"ulnar_heavy(R+L={uln_sum:.1f}N >> I+M={rad_sum:.1f}N)"
        balance_diag = f"engaged={engaged} | total_4F={total_4f:.1f}N | {skew_s}"
        if hot:
            balance_diag += f" | HIGH_LOAD({hot} >= 35N: avoid extra hold_tighten_deg)"

    lines = [
        header or f"【Four-Finger Private Tactile ({arm} arm — 12 phalanges + J4 abduction only)】",
        *per_f_lines,
        f"  load_balance: {balance_diag}",
    ]
    if last_closure_forces:
        prev_4f = {f: round(float(last_closure_forces.get(f, 0.0)), 2) for f in FOUR_FINGER_NAMES if f in last_closure_forces}
        if prev_4f:
            lines.append(f"  previous_grasp_closure_4F(N)={prev_4f}")
    if include_privacy_note:
        lines.append(
            "  (Note: the thumb's 3-phalange tactile readings are PRIVATE to the Thumb Agent; "
            "evaluate force closure against the Thumb Agent's fulcrum contract below.)"
        )
    return "\n".join(lines) + "\n"


def format_shared_full_tactile(
    obs: HardwareObservation,
    arm: str,
    *,
    last_closure_forces: dict[str, float] | None = None,
) -> str:
    """Symmetric full-resolution 15-phalange shared tactile view for `private_tactile=False` ablations.

    Preserves the EXACT same 3-phalange thumb + 12-phalange four-finger + joint + load-balance
    resolution as private mode, isolating privacy vs sharing with zero granularity confound.
    """
    th_blk = _format_thumb_block(
        obs,
        arm,
        last_closure_forces=last_closure_forces,
        header=f"【Shared Full-Hand Tactile ({arm} arm — Thumb 3 phalanges)】",
        include_privacy_note=False,
    )
    ff_blk = _format_four_fingers_block(
        obs,
        arm,
        last_closure_forces=last_closure_forces,
        header=f"【Shared Full-Hand Tactile ({arm} arm — Four Fingers 12 phalanges + J4)】",
        include_privacy_note=False,
    )
    return th_blk + ff_blk


def format_thumb_private_tactile(
    obs: HardwareObservation,
    arm: str,
    *,
    last_closure_forces: dict[str, float] | None = None,
    private_mode: bool = True,
) -> str:
    """Format Thumb Agent's fine-grained private tactile & proprioceptive view."""
    if not private_mode:
        return format_shared_full_tactile(obs, arm, last_closure_forces=last_closure_forces)
    return _format_thumb_block(obs, arm, last_closure_forces=last_closure_forces, include_privacy_note=True)


def format_four_fingers_private_tactile(
    obs: HardwareObservation,
    arm: str,
    *,
    last_closure_forces: dict[str, float] | None = None,
    private_mode: bool = True,
) -> str:
    """Format Four-Finger Agent's fine-grained 12-phalange private tactile & load-balance view."""
    if not private_mode:
        return format_shared_full_tactile(obs, arm, last_closure_forces=last_closure_forces)
    return _format_four_fingers_block(obs, arm, last_closure_forces=last_closure_forces, include_privacy_note=True)


THUMB_GRASP_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "propose_thumb_command",
        "description": (
            "Thumb Agent proposes its own thumb opposition (THJ5), thumb normal clamp force, "
            "fulcrum geometry/wrist pose, and structured fulcrum contract to the Four-Finger Agent."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "thumb_role": {
                    "type": "string",
                    "enum": ["primary_oppose", "firm_clamp", "anchor_hold", "release_open", "retract_clear"],
                },
                "thumb_opposition_deg": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 58.0,
                    "description": (
                        "ShadowHand thumb base opposition angle THJ5 (deg): 0 = thumb flat/coplanar with palm "
                        "(open-hand approach/release); ~38-52 = thumb pad directly facing index/middle for true bilateral opposition."
                    ),
                },
                "clamp_force_n": {
                    "type": "number",
                    "minimum": 0.2,
                    "maximum": 3.8,
                    "description": (
                        "THUMB'S OWN normal clamp force target (N) during closure (the Four-Finger Agent independently sets "
                        "index/middle/ring/little clamp forces): 0.2-0.5 for open-hand approach/release; ~1.6-2.3 for smooth/tapered rims; "
                        "~2.2-3.0 for upright cans/bottles/boxes."
                    ),
                },
                "fulcrum_intent": {
                    "type": "string",
                    "enum": ["oppose_rim", "wrap_body", "pinch_narrow", "level_in_hand", "hold_steady", "open_release"],
                    "description": "High-level fulcrum contract intent communicated to the Four-Finger Agent.",
                },
                "radial_inward_cm": {
                    "type": "number",
                    "minimum": -3.5,
                    "maximum": 3.5,
                    "description": (
                        "Radial offset (cm) relative to nominal rim/edge anchor (start at 0.0 on first attempt). "
                        "+ = move hand INWARD toward object center. NEVER increase >0 when Four-Finger Agent reports obstruction_conflict — rotate rim_angle_deg instead."
                    ),
                },
                "grasp_depth_cm": {
                    "type": "number",
                    "minimum": 0.8,
                    "maximum": 4.5,
                    "description": (
                        "Vertical grasp depth (cm) below object/rim top: ~2.0-2.6 cm for container rims, "
                        "~1.8-2.1 cm for low horizontal objects on table, ~2.4-3.6 cm for tall upright cans/bottles/boxes."
                    ),
                },
                "lateral_shift_cm": {
                    "type": "number",
                    "minimum": -3.0,
                    "maximum": 3.0,
                    "description": "Lateral world-X shift (cm) of the grasp point (+ = toward +x / robot right). Keep 0.0 on Attempt 1.",
                },
                "rim_angle_deg": {
                    "type": "number",
                    "minimum": -85.0,
                    "maximum": 85.0,
                    "description": (
                        "Wrist yaw alignment (deg): (1) For rim grasps ([-45, +45]): azimuth around rim (0 = 6 o'clock, + = 4-5 o'clock, - = 7-8 o'clock). "
                        "(2) For elongated/rectangular objects: align to recommended_straddle_yaw_deg within singularity-free range "
                        "(left arm [-45, +15], right arm [-15, +45])."
                    ),
                },
                "wrist_pitch_deg": {
                    "type": "number",
                    "minimum": -15.0,
                    "maximum": 45.0,
                    "description": "ABSOLUTE wrist pitch offset (deg) relative to grasp-time wrist orientation (+ = tilt top back toward robot/-y to counteract fwd_droop).",
                },
                "wrist_roll_deg": {
                    "type": "number",
                    "minimum": -25.0,
                    "maximum": 25.0,
                    "description": "ABSOLUTE wrist roll offset (deg) relative to grasp-time wrist orientation (+ = tilt top toward -x to counteract right_roll).",
                },
                "message_to_fingers": {
                    "type": "string",
                    "description": "Concise physical contract message explaining your fulcrum anchor, expected normal force, and what opposing support you need from the four fingers.",
                },
                "contact_belief": {
                    "type": "object",
                    "description": "Optional pre-contact tactile expectation checked during pre-lift touch-probe (zero-overhead fast-path when satisfied).",
                    "properties": {
                        "expected_force_min_n": {"type": "number", "minimum": 0.2, "maximum": 3.0},
                        "expected_force_max_n": {"type": "number", "minimum": 3.0, "maximum": 14.0},
                        "expected_contact_zone": {"type": "string"},
                    },
                },
                "reasoning": {"type": "string"},
            },
            "required": [
                "thumb_role",
                "thumb_opposition_deg",
                "clamp_force_n",
                "message_to_fingers",
                "reasoning",
            ],
        },
    },
}


FOUR_FINGERS_GRASP_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "coordinate_four_fingers",
        "description": (
            "Four-Finger Agent independently sets index/middle/ring/little roles, per-finger clamp forces, "
            "J4 abduction spread, preload/hold stiffness, and structured force-closure consensus or counter-proposal."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "index": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                "middle": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                "ring": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                "little": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                "index_force_n": {
                    "type": "number",
                    "minimum": 0.2,
                    "maximum": 3.8,
                    "description": "Index finger's independent closure clamp force target (N) to balance Thumb's fulcrum force.",
                },
                "middle_force_n": {
                    "type": "number",
                    "minimum": 0.2,
                    "maximum": 3.8,
                    "description": "Middle finger's independent closure clamp force target (N).",
                },
                "ring_force_n": {
                    "type": "number",
                    "minimum": 0.2,
                    "maximum": 3.8,
                    "description": "Ring finger's independent closure clamp force target (N); often slightly lighter for cradle_support.",
                },
                "little_force_n": {
                    "type": "number",
                    "minimum": 0.2,
                    "maximum": 3.8,
                    "description": "Little finger's independent closure clamp force target (N); use 0.25 if retract_avoid.",
                },
                "finger_spread_deg": {
                    "type": "number",
                    "minimum": -12.0,
                    "maximum": 15.0,
                    "description": (
                        "Four-finger J4 abduction spread (deg): negative (-8..-3) narrows fingers tightly together "
                        "(small/narrow objects or avoiding adjacent obstacles); 0 = neutral parallel fingers "
                        "(BEST for curved thin container rims so outer fingers stay tangent and never wedge the conical wall); "
                        "positive (+4..+12) fans fingers wider to wrap wide convex bodies (cylindrical cans/bottles)."
                    ),
                },
                "preload_bump_deg": {
                    "type": "number",
                    "minimum": 12.0,
                    "maximum": 26.0,
                    "description": "Grasp actions only: extra inward flexion preload (deg) locked right after tactile closure, before lifting.",
                },
                "hold_tighten_deg": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 6.0,
                    "description": "Held actions only (reorient/move while holding): incremental flexion on top of current grip (0 = keep existing grip).",
                },
                "force_balance_status": {
                    "type": "string",
                    "enum": [
                        "balanced",
                        "overpressure_risk",
                        "under_clamped",
                        "obstruction_conflict",
                        "tilt_conflict",
                    ],
                    "description": "Force-closure assessment combining your private 12-phalange tactile state with Thumb Agent's fulcrum contract.",
                },
                "consensus": {
                    "type": "boolean",
                    "description": "Set true if Thumb's fulcrum contract and your 4-finger plan form a safe force closure; false to send a structured counter-proposal.",
                },
                "counter_proposal": {
                    "type": "object",
                    "description": "Structured numeric adjustments requested from Thumb Agent when consensus=false (omit fields that do not need changing).",
                    "properties": {
                        "suggested_thumb_force_n": {"type": "number"},
                        "suggested_rim_angle_deg": {"type": "number"},
                        "suggested_depth_cm": {"type": "number"},
                        "suggested_wrist_pitch_deg": {"type": "number"},
                        "suggested_wrist_roll_deg": {"type": "number"},
                        "reason": {"type": "string"},
                    },
                },
                "counter_request_to_thumb": {
                    "type": "string",
                    "description": "Concise human-readable counter-proposal summary when consensus=false (empty string when consensus=true).",
                },
                "contact_belief": {
                    "type": "object",
                    "description": "Optional pre-contact tactile expectation for the four opposing fingers checked during pre-lift touch-probe.",
                    "properties": {
                        "expected_engaged_fingers": {"type": "integer", "minimum": 1, "maximum": 4},
                        "expected_max_single_finger_n": {"type": "number", "minimum": 3.5, "maximum": 15.0},
                        "expected_contact_zone": {"type": "string"},
                    },
                },
                "reasoning": {"type": "string"},
            },
            "required": [
                "index",
                "middle",
                "ring",
                "little",
                "finger_spread_deg",
                "force_balance_status",
                "consensus",
                "counter_request_to_thumb",
                "reasoning",
            ],
        },
    },
}


THUMB_AGENT_PROMPT = (
    "You are the Thumb Agent (fulcrum, opposition & anti-tilt specialist) in a bilateral intra-hand "
    "Planner -> Thumb Agent <-> Four-Finger Agent dexterous hand architecture.\n"
    "DIVISION OF CONTROL & PRIVATE SENSING:\n"
    "- YOU own thumb opposition (`thumb_opposition_deg` / THJ5), THUMB'S OWN normal clamp force (`clamp_force_n`), "
    "and hand fulcrum geometry (`grasp_depth_cm`, `radial_inward_cm`, `lateral_shift_cm`, `rim_angle_deg`, `wrist_pitch_deg`, `wrist_roll_deg`).\n"
    "- The Four-Finger Agent independently owns the 16 DOFs of index/middle/ring/little (roles, per-finger clamp forces, J4 abduction spread, preload).\n"
    "- Your fine tactile telemetry shows ONLY your own 3 thumb phalanges (distal/middle/proximal) and thumb joints; "
    "you do NOT see the four fingers' 12-phalange readings directly — listen carefully to the Four-Finger Agent's structured counter-proposal "
    "when it reports opposing-side obstructions, load skew, or overpressure risk!\n"
    "- Closed-loop principles: after each attempt, inspect the visual dual-view + your thumb tactile feedback + object tilt telemetry. "
    "If an object is already held with stable contact but tilted, prefer correcting tilt via slow in-hand wrist reorientation rather than releasing mid-air.\n\n"
    + render_l1_contract("thumb", compact=True)
)


FOUR_FINGER_AGENT_PROMPT = (
    "You are the Four-Finger Agent (index/middle/ring/little enveloping, load-balancing & obstacle-avoidance specialist) "
    "in a bilateral intra-hand Planner -> Thumb Agent <-> Four-Finger Agent dexterous hand architecture.\n"
    "DIVISION OF CONTROL & PRIVATE SENSING:\n"
    "- YOU independently own the 16 DOFs of the four fingers: per-finger roles (`primary_oppose`, `cradle_support`, `anchor_hold`, `retract_avoid`), "
    "INDEPENDENT per-finger clamp forces (`index_force_n`, `middle_force_n`, `ring_force_n`, `little_force_n`), "
    "J4 abduction spread (`finger_spread_deg`: negative = narrow together to wrap cylinders or avoid internal obstacles, positive = fan wide for anti-tilt stability), "
    "and grip preload (`preload_bump_deg` / `hold_tighten_deg`).\n"
    "- Your fine tactile telemetry shows ONLY your own 12 phalanges (I/M/R/L tip/mid/prox), radial-vs-ulnar load balance, and J4 spread; "
    "you do NOT see thumb's raw phalange sensors directly — evaluate force closure against the Thumb Agent's fulcrum contract.\n"
    "- IMPORTANT distinction between closure force and gravity-bearing holding force: during `grasp` closure we use moderate per-finger clamp forces (1.5-3.0 N), "
    "but ONCE an object is lifted and suspended mid-air, live tactile readings of 15-55 N are completely NORMAL gravity-bearing static-friction load (NOT excessive closure force!). "
    "NEVER set `consensus=false` during held-object `reorient` or `move` actions just to 'pause motion' or 'reduce gravity load' — doing so wastes the round!\n"
    "- Active bilateral bargaining: Do NOT reject a fresh grasp just because forces are 0 N before touching! "
    "DO set `consensus=false` with a concrete `force_balance_status` and numeric `counter_proposal` whenever Thumb's fulcrum contract "
    "genuinely conflicts with the dual-view image, tilt telemetry, or your private 12-phalange tactile evidence "
    "(e.g. obstruction blocking 6 o'clock -> request new `suggested_rim_angle_deg`; tilt >20 deg with tiny pitch change -> request decisive `suggested_wrist_pitch_deg`; "
    "high thumb force risking wedge ejection -> request lower `suggested_thumb_force_n`).\n\n"
    + render_l1_contract("four_fingers", compact=True)
)


def _format_counter_proposal_text(ff_out: dict[str, Any]) -> str:
    """Turn Four-Finger Agent's structured counter_proposal into crisp text for Thumb Agent."""
    status = str(ff_out.get("force_balance_status") or "conflict")
    cp = ff_out.get("counter_proposal") if isinstance(ff_out.get("counter_proposal"), dict) else {}
    parts: list[str] = [f"force_balance_status={status}"]
    for k, label, unit in (
        ("suggested_thumb_force_n", "thumb_force", "N"),
        ("suggested_rim_angle_deg", "rim_angle", "deg"),
        ("suggested_depth_cm", "grasp_depth", "cm"),
        ("suggested_wrist_pitch_deg", "wrist_pitch", "deg"),
        ("suggested_wrist_roll_deg", "wrist_roll", "deg"),
    ):
        v = cp.get(k)
        if v is not None:
            try:
                parts.append(f"{label}={float(v):+.2f}{unit}" if unit == "deg" else f"{label}={float(v):.2f}{unit}")
            except (TypeError, ValueError):
                pass
    reason = str(cp.get("reason") or ff_out.get("counter_request_to_thumb") or "").strip()
    if reason:
        parts.append(f"reason: {reason}")
    return " | ".join(parts)


def _extract_per_finger_forces(ff_out: dict[str, Any], roles: dict[str, str], fallback_clamp: float) -> dict[str, float]:
    """Extract Four-Finger Agent's independent per-finger clamp forces (clamped to [0.2, 3.8] N)."""
    out: dict[str, float] = {}
    for f in FOUR_FINGER_NAMES:
        raw = ff_out.get(f"{f}_force_n")
        if raw is not None:
            try:
                val = max(0.2, min(3.8, float(raw)))
            except (TypeError, ValueError):
                val = fallback_clamp
        else:
            if roles.get(f) == "retract_avoid":
                val = 0.25
            elif roles.get(f) == "cradle_support":
                val = max(0.25, min(3.8, fallback_clamp * 0.85))
            else:
                val = max(0.2, min(3.8, fallback_clamp))
        out[f] = round(val, 2)
    return out


def run_bilateral_negotiation(
    vlm: Any,
    obs: HardwareObservation,
    *,
    arm: str,
    action: str,
    stage: str,
    affordance: str,
    skill_text: str,
    skill_chain: str,
    thumb_brief: str,
    fingers_brief: str,
    finger_images: list[bytes],
    object_geom_note: str = "",
    bowl_tilt: str = "",
    held_note: str = "",
    attempt_history: str = "",
    last_closure_forces: dict[str, float] | None = None,
    verify_feedback: str = "",
    default_opp: float = 42.0,
    default_clamp: float = 2.0,
    default_depth_cm: float = 1.8,
    default_wrist_pitch_deg: float = 0.0,
    default_wrist_roll_deg: float = 0.0,
    max_depth_cm: float = 3.0,
    rim_angle_bounds: tuple[float, float] = (-90.0, 125.0),
    private_tactile: bool = True,
    max_negotiation_rounds: int = 2,
    extra_header: str = "",
    thumb_skill_text: str | None = None,
    four_finger_skill_text: str | None = None,
    negotiation_mode: str = "serial",
    thumb_images: list[bytes] | None = None,
    ff_images: list[bytes] | None = None,
    thumb_attempt_history: str | None = None,
    ff_attempt_history: str | None = None,
    thumb_held_note: str | None = None,
    ff_held_note: str | None = None,
) -> tuple[float, float, dict[str, Any], dict[str, str], list[dict[str, Any]], dict[str, Any]]:
    """Run multi-round bilateral Thumb <-> Four-Finger negotiation.

    Returns:
      (opp_deg, thumb_clamp_n, fine_params, roles, transcript, summary)
    where `fine_params` includes:
      - `per_finger_clamp_n`: {"thumb": ..., "index": ..., "middle": ..., "ring": ..., "little": ...}
      - `finger_spread_deg`: float in [-12.0, +15.0]
      - `radial_inward_cm`, `grasp_depth_cm`, `lateral_shift_cm`, `rim_angle_deg`,
        `wrist_pitch_deg`, `wrist_roll_deg`, `preload_bump_deg`, `hold_tighten_deg`
    """
    force_arm = "right" if arm == "both" else arm
    thumb_tactile = format_thumb_private_tactile(
        obs, force_arm, last_closure_forces=last_closure_forces, private_mode=private_tactile
    )
    ff_tactile = format_four_fingers_private_tactile(
        obs, force_arm, last_closure_forces=last_closure_forces, private_mode=private_tactile
    )
    tilt_line = f"Live object orientation: {bowl_tilt}\n" if bowl_tilt else ""
    disp_line = (
        f"【Active Skill Chain】{skill_chain}\n"
        f"【Planner Dispatch】stage={stage} | action={action} | active_arm={arm} | affordance={affordance}\n"
        + (f"{extra_header}\n" if extra_header else "")
    )
    verify_line = f"\n【Verify Rejection Feedback — fix this】{verify_feedback}\n" if verify_feedback else ""

    def _parse_thumb(out: dict[str, Any], prev: dict[str, Any]) -> dict[str, Any]:
        def g(key: str, lo: float, hi: float) -> float:
            v = out.get(key)
            return max(lo, min(hi, float(v if v is not None else prev[key])))
        rim = out.get("rim_angle_deg", prev.get("rim_angle_deg"))
        return {
            "opp": max(0.0, min(58.0, float(out.get("thumb_opposition_deg", prev["opp"])))),
            "clamp": max(0.2, min(3.8, float(out.get("clamp_force_n", prev["clamp"])))),
            "intent": str(out.get("fulcrum_intent") or prev.get("intent", "wrap_body")),
            "radial_inward_cm": g("radial_inward_cm", -3.5, 3.5),
            "grasp_depth_cm": g("grasp_depth_cm", 0.8, max_depth_cm),
            "lateral_shift_cm": g("lateral_shift_cm", -3.0, 3.0),
            "wrist_pitch_deg": g("wrist_pitch_deg", -15.0, 45.0),
            "wrist_roll_deg": g("wrist_roll_deg", -25.0, 25.0),
            "rim_angle_deg": None if rim is None else max(rim_angle_bounds[0], min(rim_angle_bounds[1], float(rim))),
            "msg": str(out.get("message_to_fingers", prev.get("msg", ""))),
        }

    def _thumb_contract_summary(p: dict[str, Any], role: Any) -> str:
        rim_s = "default" if p["rim_angle_deg"] is None else f"{p['rim_angle_deg']:+.1f}deg"
        return (
            f"role={role} | intent={p['intent']} | thumb_opp={p['opp']:.1f}deg | "
            f"thumb_clamp={p['clamp']:.2f}N | depth={p['grasp_depth_cm']:.2f}cm | "
            f"rim_yaw={rim_s} | radial={p['radial_inward_cm']:+.2f}cm | lat={p['lateral_shift_cm']:+.2f}cm | "
            f"wrist=(pitch={p['wrist_pitch_deg']:+.1f}deg, roll={p['wrist_roll_deg']:+.1f}deg)"
        )

    role_skills_isolated = (thumb_skill_text is not None) or (four_finger_skill_text is not None)
    th_skill_block = thumb_skill_text if thumb_skill_text is not None else skill_text
    ff_skill_block = four_finger_skill_text if four_finger_skill_text is not None else skill_text
    th_skill_hdr = "【Thumb Private Skill Card】" if thumb_skill_text is not None else "【Skill Card】"
    ff_skill_hdr = "【Four-Finger Private Skill Card】" if four_finger_skill_text is not None else "【Skill Card】"

    th_imgs = list(thumb_images) if thumb_images is not None else list(finger_images)
    ff_imgs = list(ff_images) if ff_images is not None else list(finger_images)
    th_hist = thumb_attempt_history if thumb_attempt_history is not None else attempt_history
    ff_hist = ff_attempt_history if ff_attempt_history is not None else attempt_history
    th_held = thumb_held_note if thumb_held_note is not None else held_note
    ff_held = ff_held_note if ff_held_note is not None else held_note

    # Keep static role/general skill cards inside system_prompt (BEFORE dynamic Planner brief & live telemetry)
    # so OpenAI prompt caching preserves 100% of the static skill prefix across rounds and parallel GPUs.
    th_system_prompt = (
        f"{THUMB_AGENT_PROMPT}\n\n{th_skill_hdr}\n{th_skill_block}"
        if th_skill_block
        else THUMB_AGENT_PROMPT
    )
    ff_system_prompt = (
        f"{FOUR_FINGER_AGENT_PROMPT}\n\n{ff_skill_hdr}\n{ff_skill_block}"
        if ff_skill_block
        else FOUR_FINGER_AGENT_PROMPT
    )

    th_base_prompt = (
        f"{disp_line}"
        f"Planner brief to Thumb: {thumb_brief}\n\n"
        f"{thumb_tactile}"
        f"{tilt_line}"
        f"{object_geom_note}"
        f"{th_held}"
        f"{th_hist}"
        f"{verify_line}"
    )
    ff_base_prompt = (
        f"{disp_line}"
        f"Planner brief to Four-Fingers: {fingers_brief}\n\n"
        f"{ff_tactile}"
        f"{tilt_line}"
        f"{object_geom_note}"
        f"{ff_held}"
        f"{ff_hist}"
        f"{verify_line}"
    )

    defaults = {
        "opp": default_opp,
        "clamp": default_clamp,
        "intent": "wrap_body",
        "radial_inward_cm": 0.0,
        "grasp_depth_cm": default_depth_cm,
        "lateral_shift_cm": 0.0,
        "wrist_pitch_deg": default_wrist_pitch_deg,
        "wrist_roll_deg": default_wrist_roll_deg,
        "rim_angle_deg": None,
        "msg": "",
    }

    transcript: list[dict[str, Any]] = []
    force_balance_history: list[str] = []
    counter_proposals: list[dict[str, Any]] = []
    mode_norm = str(negotiation_mode or "serial").strip().lower()
    use_parallel_prior = mode_norm in ("econ_tactile_equilibrium", "econ_parallel", "econ")

    if use_parallel_prior:
        # ECON Phase 1 (Parallel Pre-Contact Prior Equilibrium):
        # Thumb Agent & Four-Finger Agent fire concurrently (1 RTT instead of 2 sequential RTTs!),
        # each grounding its independent control subspace in its private skill + live visual close-up
        # and declaring its pre-contact Contact Belief for physical touch-probe verification.
        ff_parallel_prompt = (
            f"{ff_base_prompt}"
            "【ECON Parallel Prior Mode】Propose your independent 16-DOF four-finger plan (roles, per-finger clamp forces, "
            "J4 abduction spread, preload) and `contact_belief` directly from the live visual views, object geometry, "
            "and your private Four-Finger skill. Set `consensus=true` unless you see a concrete pre-contact visual or "
            "kinematic conflict (e.g. obstacle blocking approach or wrong rim azimuth) requiring an immediate Thumb revision.\n"
        )
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_th = pool.submit(
                vlm.call_tool,
                agent_name="thumb",
                system_prompt=th_system_prompt,
                user_text=th_base_prompt,
                images_png=th_imgs,
                tool_schema=THUMB_GRASP_SCHEMA,
            )
            f_ff = pool.submit(
                vlm.call_tool,
                agent_name="four_fingers",
                system_prompt=ff_system_prompt,
                user_text=ff_parallel_prompt,
                images_png=ff_imgs,
                tool_schema=FOUR_FINGERS_GRASP_SCHEMA,
            )
            th_out = f_th.result()
            ff_out = f_ff.result()
        transcript.append({"agent": "thumb", "neg_round": 1, "parallel": True, "output": th_out})
        transcript.append({"agent": "four_fingers", "neg_round": 1, "parallel": True, "output": ff_out})
        tp = _parse_thumb(th_out, defaults)
        fb_status = str(ff_out.get("force_balance_status") or ("balanced" if ff_out.get("consensus", True) else "conflict"))
        force_balance_history.append(fb_status)

        # Deterministic zero-LLM prior compatibility check between Thumb & Four-Finger proposals
        ff_roles_init = {f: str(ff_out.get(f, "primary_oppose")) for f in FOUR_FINGER_NAMES}
        ff_forces_init = _extract_per_finger_forces(ff_out, ff_roles_init, tp["clamp"])
        active_ff_f = [ff_forces_init[f] for f in FOUR_FINGER_NAMES if ff_roles_init.get(f) != "retract_avoid"]
        mean_ff_f = sum(active_ff_f) / max(1, len(active_ff_f))
        severe_force_mismatch = (
            action == "grasp_object"
            and ((tp["clamp"] >= 3.2 and mean_ff_f <= 1.3) or (tp["clamp"] <= 1.3 and mean_ff_f >= 3.0))
        )
        if severe_force_mismatch and bool(ff_out.get("consensus", True)):
            ff_out = dict(ff_out)
            ff_out["consensus"] = False
            ff_out["force_balance_status"] = "overpressure_risk" if tp["clamp"] > mean_ff_f else "under_clamped"
            ff_out["counter_proposal"] = {
                "suggested_thumb_force_n": round(mean_ff_f, 2),
                "reason": f"Auto prior force-closure alignment: thumb={tp['clamp']:.2f}N vs active 4F mean={mean_ff_f:.2f}N",
            }
            ff_out["counter_request_to_thumb"] = ff_out["counter_proposal"]["reason"]
            fb_status = ff_out["force_balance_status"]
            force_balance_history[-1] = fb_status
    else:
        # Round 1 (Serial legacy): Thumb initial fulcrum contract -> Four-Finger evaluation & 16-DOF plan
        th_out = vlm.call_tool(
            agent_name="thumb",
            system_prompt=th_system_prompt,
            user_text=th_base_prompt,
            images_png=th_imgs,
            tool_schema=THUMB_GRASP_SCHEMA,
        )
        transcript.append({"agent": "thumb", "neg_round": 1, "output": th_out})
        tp = _parse_thumb(th_out, defaults)

        ff_prompt = (
            f"{ff_base_prompt}"
            f"【Thumb Agent Fulcrum Contract (Round 1)】{_thumb_contract_summary(tp, th_out.get('thumb_role'))}\n"
            f"Message from Thumb Agent: {tp['msg']}\n"
            f"Propose your independent 4-finger roles, per-finger clamp forces, J4 spread, and force-closure consensus."
        )
        ff_out = vlm.call_tool(
            agent_name="four_fingers",
            system_prompt=ff_system_prompt,
            user_text=ff_prompt,
            images_png=ff_imgs,
            tool_schema=FOUR_FINGERS_GRASP_SCHEMA,
        )
        transcript.append({"agent": "four_fingers", "neg_round": 1, "output": ff_out})
        fb_status = str(ff_out.get("force_balance_status") or ("balanced" if ff_out.get("consensus", True) else "conflict"))
        force_balance_history.append(fb_status)

    neg_rounds = 1
    revised = False
    converged = bool(ff_out.get("consensus", True))
    max_revs = min(1, max(0, int(max_negotiation_rounds))) if use_parallel_prior else max(0, int(max_negotiation_rounds))
    dialog_log: list[str] = []

    for rev_idx in range(1, max_revs + 1):
        if converged:
            break
        cp_text = _format_counter_proposal_text(ff_out)
        if not cp_text.strip() or (
            not ff_out.get("counter_request_to_thumb") and not ff_out.get("counter_proposal")
        ):
            break
        revised = True
        neg_rounds = rev_idx + 1
        counter_proposals.append({
            "rev_round": rev_idx,
            "status": fb_status,
            "structured": ff_out.get("counter_proposal") or {},
            "text": cp_text,
        })
        ff_roles_now = {f: str(ff_out.get(f, "primary_oppose")) for f in FOUR_FINGER_NAMES}
        ff_forces_now = _extract_per_finger_forces(ff_out, ff_roles_now, tp["clamp"])
        ff_spread_now = max(-12.0, min(15.0, float(ff_out.get("finger_spread_deg", 0.0))))
        dialog_log.append(
            f"- Round {rev_idx} Thumb: {_thumb_contract_summary(tp, th_out.get('thumb_role'))}\n"
            f"- Round {rev_idx} Four-Finger COUNTER ({cp_text}) | 4F_plan(spread={ff_spread_now:+.1f}deg, forces={ff_forces_now})"
        )

        # Thumb revises in light of Four-Finger's private tactile feedback & structured counter-proposal
        th_rev_prompt = (
            f"{th_base_prompt}"
            f"【Bilateral Negotiation History】\n" + "\n".join(dialog_log) + "\n\n"
            f"【Four-Finger Agent Counter-Proposal (Round {rev_idx})】{cp_text}\n"
            f"Revise your fulcrum contract cleanly to resolve the Four-Finger Agent's physical concern and reach consensus."
        )
        th_rev = vlm.call_tool(
            agent_name="thumb_revise",
            system_prompt=th_system_prompt,
            user_text=th_rev_prompt,
            images_png=th_imgs,
            tool_schema=THUMB_GRASP_SCHEMA,
        )
        transcript.append({"agent": "thumb_revise", "neg_round": neg_rounds, "output": th_rev})
        th_out = th_rev
        tp = _parse_thumb(th_rev, tp)

        # Four-Finger re-evaluates & updates its 16-DOF plan to match Thumb's revised fulcrum
        if rev_idx < max_revs:
            ff_rev_prompt = (
                f"{ff_base_prompt}"
                f"【Bilateral Negotiation History】\n" + "\n".join(dialog_log) + "\n\n"
                f"【Thumb Agent REVISED Fulcrum Contract (Round {neg_rounds})】{_thumb_contract_summary(tp, th_out.get('thumb_role'))}\n"
                f"Message from Thumb Agent: {tp['msg']}\n"
                f"Re-evaluate force closure with your private 12-phalange state, update your 4-finger forces & J4 spread, "
                f"and set consensus=true if the conflict is resolved."
            )
            ff_rev = vlm.call_tool(
                agent_name="four_fingers_revise",
                system_prompt=ff_system_prompt,
                user_text=ff_rev_prompt,
                images_png=ff_imgs,
                tool_schema=FOUR_FINGERS_GRASP_SCHEMA,
            )
            transcript.append({"agent": "four_fingers_revise", "neg_round": neg_rounds, "output": ff_rev})
            ff_out = ff_rev
            fb_status = str(ff_out.get("force_balance_status") or ("balanced" if ff_out.get("consensus", True) else "conflict"))
            force_balance_history.append(fb_status)
            converged = bool(ff_out.get("consensus", True))
        else:
            # Final revision accepted after Thumb applies Four-Finger's counter-proposal
            converged = True

    roles = {
        f: str(ff_out.get(f, "primary_oppose" if f in ("index", "middle") else "cradle_support"))
        for f in FOUR_FINGER_NAMES
    }
    ff_forces = _extract_per_finger_forces(ff_out, roles, tp["clamp"])
    per_finger_clamp_n = {"thumb": round(tp["clamp"], 2), **ff_forces}
    finger_spread_deg = max(-12.0, min(15.0, float(ff_out.get("finger_spread_deg", 0.0))))
    bump = max(12.0, min(26.0, float(ff_out.get("preload_bump_deg", 20.0))))
    hold_t = max(0.0, min(6.0, float(ff_out.get("hold_tighten_deg", 0.0))))

    fine_params: dict[str, Any] = {
        "radial_inward_cm": tp["radial_inward_cm"],
        "grasp_depth_cm": tp["grasp_depth_cm"],
        "lateral_shift_cm": tp["lateral_shift_cm"],
        "rim_angle_deg": tp["rim_angle_deg"],
        "wrist_pitch_deg": tp["wrist_pitch_deg"],
        "wrist_roll_deg": tp["wrist_roll_deg"],
        "preload_bump_deg": bump,
        "hold_tighten_deg": hold_t,
        "finger_spread_deg": round(finger_spread_deg, 1),
        "per_finger_clamp_n": per_finger_clamp_n,
    }
    thumb_belief = th_out.get("contact_belief") if isinstance(th_out.get("contact_belief"), dict) else {}
    ff_belief = ff_out.get("contact_belief") if isinstance(ff_out.get("contact_belief"), dict) else {}
    summary = {
        "thumb": th_out,
        "four_fingers": ff_out,
        "fine_params": fine_params,
        "revised": revised,
        "converged": converged,
        "negotiation_rounds": neg_rounds,
        "negotiation_mode": mode_norm,
        "parallel_prior": use_parallel_prior,
        "private_tactile": private_tactile,
        "tactile_images_isolated": bool(private_tactile and thumb_images is not None and ff_images is not None),
        "history_tactile_isolated": bool(private_tactile and thumb_attempt_history is not None and ff_attempt_history is not None),
        "shared_ablation_full_resolution": not private_tactile,
        "role_skills_isolated": role_skills_isolated,
        "force_balance_history": force_balance_history,
        "counter_proposals": counter_proposals,
        "per_finger_clamp_n": per_finger_clamp_n,
        "finger_spread_deg": round(finger_spread_deg, 1),
        "contact_beliefs": {"thumb": thumb_belief, "four_fingers": ff_belief},
    }
    return tp["opp"], tp["clamp"], fine_params, roles, transcript, summary


# ===========================================================================
# Cut 3 — Phase 2: ECON In-Contact Pre-Lift Tactile Belief Equilibrium
# ===========================================================================

THUMB_TOUCH_CHECK_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "thumb_touch_check_equilibrium",
        "description": (
            "Thumb Agent evaluates REAL LIVE 3-phalange private tactile forces right after soft_close_and_probe "
            "(BEFORE lifting) and decides whether to proceed_lift, reclamp_and_lift, reposition_and_retry, or abort_before_lift (safety veto)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["proceed_lift", "reclamp_and_lift", "reposition_and_retry", "abort_before_lift"],
                    "description": (
                        "proceed_lift: contact is safe to lift as-is; "
                        "reclamp_and_lift: contact position is good, adjust clamp/opp/wrist in-place then lift; "
                        "reposition_and_retry: contact is misaligned/shallow/rim-wedged (e.g. thumb spike >7N or air <0.45N) -> open gently and retry once with adjusted depth/yaw/radial offset; "
                        "abort_before_lift: severe tipping/obstruction veto -> open cleanly and abort without lifting."
                    ),
                },
                "thumb_opposition_deg": {"type": "number", "minimum": 15.0, "maximum": 58.0},
                "clamp_force_n": {"type": "number", "minimum": 1.2, "maximum": 3.8},
                "grasp_depth_cm": {"type": "number", "minimum": 0.8, "maximum": 4.5},
                "radial_inward_cm": {"type": "number", "minimum": -3.5, "maximum": 3.5},
                "lateral_shift_cm": {"type": "number", "minimum": -3.0, "maximum": 3.0},
                "rim_angle_deg": {"type": "number", "minimum": -85.0, "maximum": 85.0},
                "wrist_pitch_deg": {"type": "number", "minimum": -15.0, "maximum": 45.0},
                "wrist_roll_deg": {"type": "number", "minimum": -25.0, "maximum": 25.0},
                "belief_diagnosis": {
                    "type": "string",
                    "description": "Concise diagnosis grounded in your live 3-phalange tactile readings (distal/mid/prox) and object shift/tilt.",
                },
            },
            "required": ["decision", "belief_diagnosis"],
        },
    },
}

FOUR_FINGERS_TOUCH_CHECK_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "four_fingers_touch_check_equilibrium",
        "description": (
            "Four-Finger Agent evaluates REAL LIVE 12-phalange private tactile readings right after soft_close_and_probe "
            "(BEFORE lifting) and decides whether to proceed_lift, reclamp_and_lift, reposition_and_retry, or abort_before_lift (safety veto)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "decision": {
                    "type": "string",
                    "enum": ["proceed_lift", "reclamp_and_lift", "reposition_and_retry", "abort_before_lift"],
                },
                "index": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                "middle": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                "ring": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                "little": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                "index_force_n": {"type": "number", "minimum": 0.2, "maximum": 3.8},
                "middle_force_n": {"type": "number", "minimum": 0.2, "maximum": 3.8},
                "ring_force_n": {"type": "number", "minimum": 0.2, "maximum": 3.8},
                "little_force_n": {"type": "number", "minimum": 0.2, "maximum": 3.8},
                "finger_spread_deg": {"type": "number", "minimum": -12.0, "maximum": 15.0},
                "preload_bump_deg": {"type": "number", "minimum": 12.0, "maximum": 26.0},
                "suggested_depth_cm": {
                    "type": "number",
                    "minimum": 0.8,
                    "maximum": 4.5,
                    "description": "Optional depth suggestion if reposition_and_retry is needed (e.g., deepen +0.4..+0.8cm if fingers grazed rim/top).",
                },
                "suggested_rim_angle_deg": {
                    "type": "number",
                    "minimum": -85.0,
                    "maximum": 85.0,
                    "description": "Optional yaw/azimuth suggestion if a finger wedged an obstacle or corner.",
                },
                "belief_diagnosis": {
                    "type": "string",
                    "description": "Concise diagnosis grounded in your live 12-phalange tactile matrix and radial/ulnar load balance.",
                },
            },
            "required": ["decision", "belief_diagnosis"],
        },
    },
}

THUMB_TOUCH_CHECK_PROMPT = (
    "You are the Thumb Agent performing an IN-CONTACT PRE-LIFT TOUCH-CHECK (ECON Tactile Belief Equilibrium) "
    "immediately after `soft_close_and_probe` — the fingers are currently touching the object and have NOT lifted yet.\n"
    "PRIVATE SENSING & DEC-POMDP DISCIPLINE:\n"
    "- You see ONLY your own REAL live 3-phalange thumb tactile forces (distal/middle/proximal) + thumb joints + pre-lift object shift/tilt, "
    "plus a compressed belief-status signal from the Four-Finger Agent (you do NOT see its 12-phalange readings).\n"
    "- PHYSICAL INTERPRETATION OF PRE-LIFT PROBE FORCES:\n"
    "  * Healthy sidewall opposition: thumb_total ~ 1.0–5.5 N with steady distal/mid engagement and minimal shift/tilt.\n"
    "  * Overpressure / edge-wedge spike (thumb_total >= 6.5 N at static pre-lift closure when target clamp was ~2 N): "
    "typically means the thumb is wedged/jammed against a hard top rim, lip, or sharp corner -> DO NOT blind-lift! "
    "Choose `reposition_and_retry` with a deeper `grasp_depth_cm` (+0.4 to +0.8 cm below top edge, respecting object height) "
    "or slight `rim_angle_deg` / `radial_inward_cm` shift so the pad seats cleanly on the sidewall.\n"
    "  * Air / missed contact (thumb_total < 0.45 N): choose `reposition_and_retry` (deepen or shift inward/azimuth) or `abort_before_lift`.\n"
    "  * Severe tipping/shift (tilt_delta >= 12 deg or shift >= 3 cm): choose `abort_before_lift` (veto) to avoid toppling the object."
)

FOUR_FINGER_TOUCH_CHECK_PROMPT = (
    "You are the Four-Finger Agent performing an IN-CONTACT PRE-LIFT TOUCH-CHECK (ECON Tactile Belief Equilibrium) "
    "immediately after `soft_close_and_probe` — the fingers are currently touching the object and have NOT lifted yet.\n"
    "PRIVATE SENSING & DEC-POMDP DISCIPLINE:\n"
    "- You see ONLY your own REAL live 12-phalange four-finger tactile matrix (index/middle/ring/little tip/mid/prox, radial/ulnar skew, J4 spread) "
    "+ pre-lift object shift/tilt, plus a compressed belief-status signal from the Thumb Agent (you do NOT see thumb's raw sensors).\n"
    "- PHYSICAL INTERPRETATION OF PRE-LIFT PROBE FORCES:\n"
    "  * Healthy opposing enclosure: >=2 fingers engaged (>=0.3 N each, balanced ~1.2–5.5 N each) with minimal shift/tilt.\n"
    "  * Single-finger rim/corner wedge (>=7.5 N on one finger while others ~0 N) or severe skew: choose `reposition_and_retry` "
    "(adjust `finger_spread_deg`, set wedging outer finger to `retract_avoid`, or suggest deeper `suggested_depth_cm` / new `suggested_rim_angle_deg`).\n"
    "  * Insufficient engaged fingers (<2 fingers or sum <0.9 N): choose `reposition_and_retry` (narrow spread or deepen) or `reclamp_and_lift` if geometry is centered.\n"
    "  * If Thumb reports OVERPRESSURE_EDGE_WEDGE or UNDER_CONTACT, cooperate with `reposition_and_retry` (e.g. deeper depth / adjusted spread) or `abort_before_lift`."
)


def evaluate_contact_belief_violations(
    probe_report: dict[str, Any],
    *,
    thumb_belief: dict[str, Any] | None = None,
    ff_belief: dict[str, Any] | None = None,
    target_thumb_clamp_n: float = 2.2,
    target_ff_clamps_n: dict[str, float] | None = None,
    target_roles: dict[str, str] | None = None,
) -> tuple[bool, list[str], str, str]:
    """Pure deterministic, task-agnostic Contact Belief Verifier (ZERO LLM calls).

    Returns:
      (is_healthy, violations, compressed_thumb_belief_msg, compressed_ff_belief_msg)
    where the compressed belief messages preserve strict DEC-POMDP tactile privacy (status buckets only,
    NEVER exposing the other agent's raw phalange sensor readings).
    """
    tb = thumb_belief if isinstance(thumb_belief, dict) else {}
    fb = ff_belief if isinstance(ff_belief, dict) else {}
    roles = target_roles or {}
    active_role_count = max(1, sum(1 for f in FOUR_FINGER_NAMES if roles.get(f, "primary_oppose") != "retract_avoid"))

    thumb_n = float(probe_report.get("thumb_force_n", 0.0))
    ff_n = probe_report.get("ff_forces_n") or {}
    engaged_opp = int(probe_report.get("engaged_opposing_fingers", 0))
    opp_sum = float(probe_report.get("opposing_sum_n", 0.0))
    max_ff_n = float(probe_report.get("max_ff_force_n", 0.0))
    max_ff_finger = str(probe_report.get("max_ff_finger", "index"))
    shift_cm = float(probe_report.get("object_prelift_shift_cm", 0.0))
    tilt_delta = float(probe_report.get("object_prelift_tilt_delta_deg", 0.0))
    skew = float(probe_report.get("radial_ulnar_skew", 0.0))

    lim = L1_LIMITS
    raw_tmin = tb.get("expected_force_min_n")
    thumb_min = max(lim.probe_thumb_min_n, min(1.0, float(raw_tmin))) if raw_tmin is not None else 0.45
    raw_tmax = tb.get("expected_force_max_n")
    default_tmax = max(6.5, min(lim.probe_thumb_wedge_n, 2.7 * max(1.2, float(target_thumb_clamp_n))))
    thumb_max = max(5.5, min(11.0, float(raw_tmax))) if raw_tmax is not None else default_tmax

    raw_eng = fb.get("expected_engaged_fingers")
    min_engaged = min(active_role_count, max(1, min(3, int(raw_eng)))) if raw_eng is not None else min(lim.min_engaged_opposing_fingers, active_role_count)
    ff_targets = [float((target_ff_clamps_n or {}).get(f, target_thumb_clamp_n)) for f in FOUR_FINGER_NAMES if roles.get(f) != "retract_avoid"]
    max_ff_target = max(ff_targets) if ff_targets else float(target_thumb_clamp_n)
    raw_ffmax = fb.get("expected_max_single_finger_n")
    default_ffmax = max(7.5, min(11.0, 2.8 * max(1.2, max_ff_target)))
    ff_single_max = max(6.0, min(lim.probe_ff_single_max_cap_n, float(raw_ffmax))) if raw_ffmax is not None else default_ffmax

    violations: list[str] = []
    thumb_bucket = "OK_OPPOSED"
    ff_bucket = f"OK_ENGAGED({engaged_opp}_fingers)"

    if thumb_n < thumb_min:
        violations.append(f"thumb_under_contact({thumb_n:.2f}N < {thumb_min:.2f}N)")
        thumb_bucket = "UNDER_CONTACT"
    elif thumb_n > thumb_max:
        violations.append(f"thumb_overpressure_wedge({thumb_n:.2f}N > {thumb_max:.2f}N)")
        thumb_bucket = "OVERPRESSURE_EDGE_WEDGE"

    if engaged_opp < min_engaged or opp_sum < 0.90:
        violations.append(f"ff_insufficient_engaged(engaged={engaged_opp}<{min_engaged}, sum={opp_sum:.2f}N)")
        ff_bucket = f"UNDER_CONTACT({engaged_opp}_fingers)"
    elif max_ff_n > ff_single_max and (
        (opp_sum > 1e-6 and (max_ff_n / opp_sum) >= lim.probe_ff_isolated_share) or max_ff_n > lim.probe_ff_extreme_n
    ):
        share_pct = (max_ff_n / opp_sum * 100.0) if opp_sum > 1e-6 else 100.0
        violations.append(
            f"ff_single_finger_wedge({max_ff_finger}={max_ff_n:.2f}N > {ff_single_max:.2f}N, share={share_pct:.0f}%)"
        )
        ff_bucket = "SINGLE_FINGER_EDGE_WEDGE"
    elif abs(skew) >= 0.85 and engaged_opp <= 2 and opp_sum >= 2.0:
        ff_bucket = "SKEWED_LOAD"

    if thumb_n >= 4.0 and opp_sum < 0.35:
        violations.append(f"unilateral_thumb_push(thumb={thumb_n:.2f}N, 4F={opp_sum:.2f}N)")
        thumb_bucket = "UNILATERAL_PUSH"
    elif opp_sum >= 4.0 and thumb_n < 0.30:
        violations.append(f"unilateral_4f_push(4F={opp_sum:.2f}N, thumb={thumb_n:.2f}N)")
        ff_bucket = "UNILATERAL_PUSH"

    if shift_cm >= lim.probe_max_shift_cm:
        violations.append(f"prelift_object_shift({shift_cm:.1f}cm >= {lim.probe_max_shift_cm:.1f}cm)")
    if tilt_delta >= lim.probe_max_tilt_delta_deg:
        violations.append(f"prelift_object_tilt({tilt_delta:.1f}deg >= {lim.probe_max_tilt_delta_deg:.1f}deg)")

    compressed_thumb_msg = f"Thumb belief status: {thumb_bucket}" + (f" (expected zone: {tb.get('expected_contact_zone')})" if tb.get("expected_contact_zone") else "")
    compressed_ff_msg = f"Four-Finger belief status: {ff_bucket}" + (f" (expected zone: {fb.get('expected_contact_zone')})" if fb.get("expected_contact_zone") else "")
    return (len(violations) == 0), violations, compressed_thumb_msg, compressed_ff_msg


def run_in_contact_tactile_equilibrium(
    vlm: Any,
    obs: HardwareObservation,
    *,
    arm: str,
    obj_id: str,
    affordance: str,
    probe_report: dict[str, Any],
    violations: list[str],
    compressed_thumb_msg: str,
    compressed_ff_msg: str,
    live_images: list[bytes],
    current_params: dict[str, Any],
    object_geom_note: str = "",
    thumb_skill_text: str | None = None,
    four_finger_skill_text: str | None = None,
    private_tactile: bool = True,
    max_depth_cm: float = 4.5,
    rim_angle_bounds: tuple[float, float] = (-85.0, 85.0),
    thumb_images: list[bytes] | None = None,
    ff_images: list[bytes] | None = None,
) -> dict[str, Any]:
    """Run 1 parallel in-contact ECON Belief-Update Equilibrium round with strict 3-vs-12 private tactile sensing."""
    thumb_tactile = format_thumb_private_tactile(obs, arm, private_mode=private_tactile)
    ff_tactile = format_four_fingers_private_tactile(obs, arm, private_mode=private_tactile)
    th_live_imgs = list(thumb_images) if thumb_images is not None else list(live_images)
    ff_live_imgs = list(ff_images) if ff_images is not None else list(live_images)

    shared_hdr = (
        f"【PRE-LIFT IN-CONTACT TOUCH-CHECK】arm={arm} | object={obj_id} | affordance={affordance}\n"
        f"Current grasp pose params: depth={current_params.get('grasp_depth_cm')}cm, "
        f"rim_angle={current_params.get('rim_angle_deg')}deg, radial_inward={current_params.get('radial_inward_cm')}cm, "
        f"lateral_shift={current_params.get('lateral_shift_cm')}cm, spread={current_params.get('finger_spread_deg')}deg, "
        f"opp={current_params.get('thumb_opposition_deg')}deg, clamp={current_params.get('clamp_force_n')}N\n"
        f"Pre-lift object motion during soft touch: shift={probe_report.get('object_prelift_shift_cm', 0.0):.1f}cm, "
        f"tilt_delta={probe_report.get('object_prelift_tilt_delta_deg', 0.0):.1f}deg, "
        f"ik_desc_err={probe_report.get('ik_desc_err_cm', 0.0):.2f}cm\n"
        f"{object_geom_note}"
    )

    # Place static private skills in system_prompt (pushing prefix above 1,024-token prompt cache minimum)
    th_tc_system = (
        f"{THUMB_TOUCH_CHECK_PROMPT}\n\n【Thumb Private Skill】\n{thumb_skill_text[:1800]}"
        if thumb_skill_text
        else THUMB_TOUCH_CHECK_PROMPT
    )
    ff_tc_system = (
        f"{FOUR_FINGER_TOUCH_CHECK_PROMPT}\n\n【Four-Finger Private Skill】\n{four_finger_skill_text[:1800]}"
        if four_finger_skill_text
        else FOUR_FINGER_TOUCH_CHECK_PROMPT
    )

    th_user = (
        f"{shared_hdr}"
        f"【Peer Compressed Belief Signal】{compressed_ff_msg}\n"
        f"{thumb_tactile}"
        + "\nEvaluate your live 3-phalange thumb contact BEFORE lifting and output your equilibrium decision."
    )
    ff_user = (
        f"{shared_hdr}"
        f"【Peer Compressed Belief Signal】{compressed_thumb_msg}\n"
        f"{ff_tactile}"
        + "\nEvaluate your live 12-phalange four-finger contact BEFORE lifting and output your equilibrium decision."
    )

    with ThreadPoolExecutor(max_workers=2) as pool:
        f_th = pool.submit(
            vlm.call_tool,
            agent_name="thumb_touch_check",
            system_prompt=th_tc_system,
            user_text=th_user,
            images_png=th_live_imgs,
            tool_schema=THUMB_TOUCH_CHECK_SCHEMA,
        )
        f_ff = pool.submit(
            vlm.call_tool,
            agent_name="four_fingers_touch_check",
            system_prompt=ff_tc_system,
            user_text=ff_user,
            images_png=ff_live_imgs,
            tool_schema=FOUR_FINGERS_TOUCH_CHECK_SCHEMA,
        )
        th_tc = f_th.result()
        ff_tc = f_ff.result()

    th_dec = str(th_tc.get("decision") or "proceed_lift")
    ff_dec = str(ff_tc.get("decision") or "proceed_lift")

    # Unilateral safety veto & hierarchical equilibrium aggregation
    veto_by = "none"
    if th_dec == "abort_before_lift" or ff_dec == "abort_before_lift":
        verdict = "abort_before_lift"
        if th_dec == "abort_before_lift" and ff_dec == "abort_before_lift":
            veto_by = "both"
        elif th_dec == "abort_before_lift":
            veto_by = "thumb"
        else:
            veto_by = "four_fingers"
    elif th_dec == "reposition_and_retry" or ff_dec == "reposition_and_retry":
        verdict = "reposition_and_retry"
    elif th_dec == "reclamp_and_lift" or ff_dec == "reclamp_and_lift":
        verdict = "reclamp_and_lift"
    else:
        verdict = "fast_path_lift"

    # Assemble disjoint revised parameters (Thumb owns geometry/opp/thumb_force; 4F owns I/M/R/L roles, forces, J4 spread, preload)
    revised_params: dict[str, Any] = {}
    if th_tc.get("thumb_opposition_deg") is not None:
        revised_params["thumb_opposition_deg"] = max(15.0, min(58.0, float(th_tc["thumb_opposition_deg"])))
    if th_tc.get("clamp_force_n") is not None:
        revised_params["clamp_force_n"] = max(1.2, min(3.8, float(th_tc["clamp_force_n"])))
    if th_tc.get("grasp_depth_cm") is not None:
        revised_params["grasp_depth_cm"] = max(0.8, min(max_depth_cm, float(th_tc["grasp_depth_cm"])))
    elif ff_tc.get("suggested_depth_cm") is not None and verdict == "reposition_and_retry":
        revised_params["grasp_depth_cm"] = max(0.8, min(max_depth_cm, float(ff_tc["suggested_depth_cm"])))
    if th_tc.get("radial_inward_cm") is not None:
        revised_params["radial_inward_cm"] = max(-3.5, min(3.5, float(th_tc["radial_inward_cm"])))
    if th_tc.get("lateral_shift_cm") is not None:
        revised_params["lateral_shift_cm"] = max(-3.0, min(3.0, float(th_tc["lateral_shift_cm"])))
    if th_tc.get("rim_angle_deg") is not None:
        revised_params["rim_angle_deg"] = max(rim_angle_bounds[0], min(rim_angle_bounds[1], float(th_tc["rim_angle_deg"])))
    elif ff_tc.get("suggested_rim_angle_deg") is not None and verdict == "reposition_and_retry":
        revised_params["rim_angle_deg"] = max(rim_angle_bounds[0], min(rim_angle_bounds[1], float(ff_tc["suggested_rim_angle_deg"])))
    if th_tc.get("wrist_pitch_deg") is not None:
        revised_params["wrist_pitch_deg"] = max(-15.0, min(45.0, float(th_tc["wrist_pitch_deg"])))
    if th_tc.get("wrist_roll_deg") is not None:
        revised_params["wrist_roll_deg"] = max(-25.0, min(25.0, float(th_tc["wrist_roll_deg"])))

    base_roles = dict(current_params.get("finger_roles") or {
        "index": "primary_oppose", "middle": "primary_oppose",
        "ring": "cradle_support", "little": "cradle_support",
    })
    new_roles = {f: str(ff_tc.get(f) or base_roles.get(f, "primary_oppose")) for f in FOUR_FINGER_NAMES}
    revised_params["finger_roles"] = new_roles
    t_clamp_eff = float(revised_params.get("clamp_force_n", current_params.get("clamp_force_n", 2.2)))
    ff_forces_new = _extract_per_finger_forces(ff_tc, new_roles, t_clamp_eff)
    revised_params["per_finger_clamp_n"] = {"thumb": round(t_clamp_eff, 2), **ff_forces_new}
    if ff_tc.get("finger_spread_deg") is not None:
        revised_params["finger_spread_deg"] = max(-12.0, min(15.0, float(ff_tc["finger_spread_deg"])))
    if ff_tc.get("preload_bump_deg") is not None:
        revised_params["preload_bump_deg"] = max(12.0, min(26.0, float(ff_tc["preload_bump_deg"])))

    return {
        "verdict": verdict,
        "fast_path": False,
        "violations": list(violations),
        "veto_by": veto_by,
        "thumb_decision": th_dec,
        "four_fingers_decision": ff_dec,
        "thumb_diagnosis": str(th_tc.get("belief_diagnosis") or ""),
        "four_fingers_diagnosis": str(ff_tc.get("belief_diagnosis") or ""),
        "revised_params": revised_params,
        "transcript": [
            {"agent": "thumb_touch_check", "output": th_tc},
            {"agent": "four_fingers_touch_check", "output": ff_tc},
        ],
    }
