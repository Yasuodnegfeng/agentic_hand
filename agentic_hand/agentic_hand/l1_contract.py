"""Single-Source-of-Truth L1 Primitive Limits, Role-Private Contracts, and Read-Only Anomaly Code Inspector.

Eliminates contract drift between L1 motor primitives (`bimanual_primitives.py`), runtime verification
(`bimanual_runtime.py`), bilateral hand negotiation (`bilateral_negotiation.py`), video compilation
(`video_skill_compiler.py`), and offline skill evolution (`skill_evolver.py`).

Design invariants:
  1. 100% task-agnostic & zero privileged oracle references.
  2. Single source of numeric bounds (`L1_LIMITS`) shared by runtime clamps, verifier gates, and LLM docs.
  3. Zero silent clamping (`clamp_with_log`) so every clamped parameter is surfaced in execution telemetry.
  4. Strict anatomical 3-vs-12 privacy across role-scoped contracts and anomaly source excerpts.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_PKG_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class L1Limits:
    """Single-source physical and kinematic bounds enforced by L1 primitives and Verify."""

    # Thumb & Hand force / opposition bounds
    thumb_opp_deg: tuple[float, float] = (0.0, 58.0)
    grasp_min_opp_deg: float = 30.0
    clamp_force_n: tuple[float, float] = (0.2, 3.8)
    grasp_min_clamp_n: float = 1.2

    # Grasp geometry bounds (cm)
    grasp_depth_cm_upright: tuple[float, float] = (0.8, 4.5)
    grasp_depth_cm_rim_or_low: tuple[float, float] = (0.8, 3.0)
    radial_inward_cm: tuple[float, float] = (-3.5, 3.5)
    lateral_shift_cm: tuple[float, float] = (-3.0, 3.0)

    # Wrist orientation bounds (deg)
    rim_yaw_deg: tuple[float, float] = (-45.0, 45.0)
    top_center_yaw_left_deg: tuple[float, float] = (-50.0, 20.0)
    top_center_yaw_right_deg: tuple[float, float] = (-20.0, 50.0)
    wrist_pitch_deg: tuple[float, float] = (-15.0, 45.0)
    wrist_roll_deg: tuple[float, float] = (-25.0, 25.0)

    # Four-Finger 16-DOF bounds
    finger_spread_deg: tuple[float, float] = (-12.0, 15.0)
    preload_bump_deg: tuple[float, float] = (12.0, 26.0)
    hold_tighten_deg: tuple[float, float] = (0.0, 6.0)
    min_engaged_opposing_fingers: int = 2

    # Symmetric dual-arm single-arm reachable X bounds (m)
    arm_x_bounds_left_m: tuple[float, float] = (-0.90, 0.25)
    arm_x_bounds_right_m: tuple[float, float] = (-0.25, 0.90)

    # Universal pre-release IK reach safety guard (m):
    # Never open fingers to drop a held payload if final horizontal IK residual exceeds this threshold.
    place_release_max_xy_err_m: float = 0.05

    # Cut-3 pre-lift tactile belief probe thresholds
    probe_thumb_min_n: float = 0.35
    probe_thumb_wedge_n: float = 9.5
    probe_ff_single_max_cap_n: float = 12.0
    probe_ff_isolated_share: float = 0.75
    probe_ff_extreme_n: float = 45.0
    probe_max_shift_cm: float = 2.8
    probe_max_tilt_delta_deg: float = 12.0

    def arm_x_bounds_m(self, arm: str) -> tuple[float, float]:
        return self.arm_x_bounds_left_m if arm == "left" else self.arm_x_bounds_right_m

    def top_center_yaw_deg(self, arm: str) -> tuple[float, float]:
        return self.top_center_yaw_left_deg if arm == "left" else self.top_center_yaw_right_deg


L1_LIMITS = L1Limits()

THUMB_PARAM_KEYS: frozenset[str] = frozenset({
    "thumb_opposition_deg",
    "clamp_force_n",
    "grasp_depth_cm",
    "grasp_depth_m",
    "radial_inward_cm",
    "radial_inward_m",
    "lateral_shift_cm",
    "lateral_shift_m",
    "rim_angle_deg",
    "wrist_pitch_deg",
    "wrist_roll_deg",
})

FOUR_FINGER_PARAM_KEYS: frozenset[str] = frozenset({
    "finger_spread_deg",
    "preload_bump_deg",
    "hold_tighten_deg",
    "index_force_n",
    "middle_force_n",
    "ring_force_n",
    "little_force_n",
    "per_finger_clamp_n",
})

PLANNER_PARAM_KEYS: frozenset[str] = frozenset({
    "target_x_cm",
    "target_y_cm",
    "target_z_cm",
    "dx_cm",
    "dy_cm",
    "dz_cm",
    "arc_radius_m",
    "arc_radius_cm",
    "sweep_start_deg",
    "sweep_end_deg",
    "contact_z_offset_cm",
    "clear_dz_m",
    "pull_dy_m",
})


def clamp_with_log(
    name: str,
    raw_value: float,
    lo: float,
    hi: float,
    clamped_log: dict[str, dict[str, Any]] | None = None,
    *,
    tol: float = 1e-4,
) -> float:
    """Clamp `raw_value` to `[lo, hi]` and record any actual modification into `clamped_log`."""
    raw_f = float(raw_value)
    used = max(float(lo), min(float(hi), raw_f))
    if clamped_log is not None and abs(used - raw_f) > tol:
        clamped_log[name] = {
            "raw": round(raw_f, 3),
            "used": round(used, 3),
            "bounds": [round(float(lo), 3), round(float(hi), 3)],
        }
    return used


# ---------------------------------------------------------------------------
# Role-Scoped Single-Source L1 Contract Renderers (Plan A)
# ---------------------------------------------------------------------------

def render_l1_contract(scope: str = "planner", *, compact: bool = False) -> str:
    """Render exact, task-agnostic L1 Primitive API & Verify contract from `L1_LIMITS`.

    `scope` in {"planner", "thumb", "four_fingers", "full"} preserves strict anatomical privacy:
      - `planner`      : macro 8-verb semantics, coordinate formulas, dual-arm reachability, diagnostics
      - `thumb`        : Thumb's own opposition/force/geometry bounds & 3-phalange probe rules ONLY
      - `four_fingers` : Four-Finger's own 16-DOF force/spread/preload bounds & 12-phalange probe rules ONLY
      - `full`         : complete reference (for offline documentation/diagnostics)
    """
    lim = L1_LIMITS
    lx0, lx1 = lim.arm_x_bounds_left_m[0] * 100.0, lim.arm_x_bounds_left_m[1] * 100.0
    rx0, rx1 = lim.arm_x_bounds_right_m[0] * 100.0, lim.arm_x_bounds_right_m[1] * 100.0
    rel_err_cm = lim.place_release_max_xy_err_m * 100.0

    if scope == "planner":
        if compact:
            return (
                "L1 UNIVERSAL 8-VERB CONTRACT (exact built-in execution & Verify rules):\n"
                "- `open_door` / `close_door`: Sweeps an articulated door and auto-retracts in 1 call (no follow-up `retract_arm`).\n"
                "- `grasp_object`: Eye-in-hand pre-grasp hover -> descend -> 100Hz tactile 5-finger grasp + pre-lift tactile check -> smooth lift in 1 call.\n"
                "- `place_object`: 1-call obstacle-clearing carry -> gentle release -> auto-retract. COORDINATE SEMANTICS: pass EITHER absolute `(target_x_cm, target_y_cm)` (set `dx_cm=0, dy_cm=0`) OR `target_container_id` with relative `(dx_cm, dy_cm)` (set `target_x_cm=0, target_y_cm=0`); if both are supplied and match `container_center + dxy` within 2 cm, absolute `(target_x_cm, target_y_cm)` is used once without double-adding, while conflicting pairs are rejected by Verify. Release Z: explicit `target_z_cm` = desired object BOTTOM Z (+ `dz_cm`); else container default = `cont_top + obj_hz + hmb_z + 2.5cm + dz_cm`; else tabletop rest Z. Pre-release IK reach guard: if horizontal IK error > "
                f"{rel_err_cm:.0f} cm, release is ABORTED (`released=False, ik_unreachable=True`, object stays safely held) so you can re-place to a reachable coordinate next round.\n"
                "- `reorient_held`: Slow in-hand wrist leveling (use ONLY when upright object tilt > 22 deg; never on horizontal objects).\n"
                "- `move_held` + `release_and_retract`: Reserve for constrained multi-step cavity insertion; use `place_object` directly for open-space/open-container placement.\n"
                "- `retract_arm`: Use ONLY when switching arms across the same workspace if the other arm is still close.\n"
                f"- SYMMETRIC DUAL-ARM REACHABILITY: Left UR5 base sits on -X (highest accuracy x <= 0 cm; Verify bound x in [{lx0:.0f}, {lx1:.0f}] cm); Right UR5 base sits on +X (highest accuracy x >= 0 cm; Verify bound x in [{rx0:.0f}, {rx1:.0f}] cm). Avoid deep cross-midline high-Y targets that overextend the arm. Note that container `x_span/y_span` is the OUTER bounding box — keep placed objects inside the flat inner floor margin away from sloped rims."
            )
        return (
            "ROBOT UNIVERSAL 8-VERB L1 SDK CONTRACT (Single Source of Truth — exact runtime execution & Verify semantics):\n"
            "1. `open_door` / `close_door`: Sweeps an articulated hinged door AND automatically retracts the arm afterward in 1 call. Do NOT follow with redundant `retract_arm` or `release_and_retract`. Omitting optional `arc_radius_cm / sweep_start_deg / sweep_end_deg / contact_z_offset_cm` uses built-in geometric defaults. Returns `door_joint_rad`, `ik_max_err_cm`, and `clamped_params`.\n"
            "2. `grasp_object`: Automatically hovers above `object_id` for a live eye-in-hand pre-grasp close-up, descends, executes 100Hz tactile 5-finger closure with pre-lift tactile handshake, and lifts in 1 call. If `held_ok=False`, the hand is already open and clear above the object (no separate `retract_arm` needed unless switching arms across the same workspace). Returns `held_ok`, `z_lifted_cm`, `ik_desc_err_cm`, `ik_max_err_cm`, `clamped_params`.\n"
            "3. `place_object`: Complete 1-call carry-and-place — computes symmetric 2D path obstacle clearance, transports the held object, lowers gently, releases, AND auto-retracts in 1 call! For open-space tabletop or open-container placement, ALWAYS use `grasp_object -> place_object` directly (2 rounds total — NEVER prepend redundant `move_held` or append `release_and_retract` / `retract_arm`!).\n"
            "   - **COORDINATE SEMANTICS (NO DOUBLE-ADDING!)**:\n"
            "     * Mode A (Absolute World XY): pass `(target_x_cm, target_y_cm)` as desired OBJECT CENTER XY (leave `dx_cm=0, dy_cm=0`).\n"
            "     * Mode B (Container-Relative XY): pass `target_container_id` plus `(dx_cm, dy_cm)` offset from container center (leave `target_x_cm=0, target_y_cm=0`).\n"
            "     * If both are passed and agree (`|target_xy - (container_center + dxy)| <= 2 cm`), L1 uses absolute `(target_x_cm, target_y_cm)` ONCE without double-adding; conflicting pairs are REJECTED by Verify!\n"
            "   - **EXACT RELEASE Z FORMULA**:\n"
            "     * Explicit `target_z_cm` (>10 cm): desired object BOTTOM Z -> `hand_z = (target_z_cm + dz_cm) + obj_hz + hmb_z`.\n"
            "     * Container default (`target_container_id` without `target_z_cm`): `hand_z = cont_top + obj_hz + hmb_z + 2.5cm + dz_cm`.\n"
            "     * Open tabletop default: `hand_z = rest_z + max(1.0cm, hmb_z) + 1.0cm + dz_cm`.\n"
            f"   - **PRE-RELEASE IK REACH GUARD**: Before opening fingers, L1 checks horizontal IK error against target. If `final_xy_err_cm > {rel_err_cm:.1f} cm`, L1 ABORTS release (object stays safely held, arm does NOT retract) and returns `released=False, ik_unreachable=True, target_vs_actual_xy_cm`. Next round simply re-place to a closer reachable coordinate on the arm's own side.\n"
            "   - **CONTAINER WALL / FOOTPRINT MARGIN**: Telemetry `x_span/y_span` reports the OUTER 3D bounding box; open containers/trays often have sloped rims (2-4 cm wide), so place objects well inside the flat interior margin rather than right on the outer edge.\n"
            "4. `reorient_held`: Slow in-hand wrist leveling WITHOUT releasing. Use ONLY when an upright object is significantly tilted (tilt > 22 deg); NEVER call on flat horizontal objects (blocked by Verify) or already-upright objects (tilt <= 20 deg).\n"
            "5. `move_held`: Closed-loop incremental translation of a held object (`move_mode='relative'` with non-zero `dx_cm/dy_cm/dz_cm`, OR `move_mode='absolute'` with `target_x_cm/target_y_cm/target_z_cm`). Reserve ONLY for constrained multi-step insertion into bounded cavities where step-by-step clearance verification is required BEFORE `release_and_retract`.\n"
            "6. `release_and_retract`: Flat-finger release in place + small vertical clearance (`dz_cm`) + straight pull-out (`dy_cm`) + full arm retraction. Use ONLY right after constrained `move_held` insertion (NEVER after `place_object` or `open_door`).\n"
            "7. `retract_arm`: Parks an arm symmetrically clear of the workspace. Use ONLY when switching arms across the same workspace if the previous arm is still near the target area.\n"
            f"8. **SYMMETRIC DUAL-ARM KINEMATIC ENVELOPE**: Left UR5 base sits on -X (most accurate & singularity-free at x <= 0 cm; Verify bound x in [{lx0:.0f}, {lx1:.0f}] cm); Right UR5 base sits on +X (most accurate & singularity-free at x >= 0 cm; Verify bound x in [{rx0:.0f}, {rx1:.0f}] cm). Avoid pushing an arm deep across midline at high +Y where full arm extension triggers IK stall/flip.\n"
            "9. **EXECUTION DIAGNOSTICS**: Every executed L1 action reports `ik_max_err_cm`, `final_ori_err_deg`, `clamped_params` (any parameter clamped to L1 bounds), and (for `place_object`) `released`, `ik_unreachable`, `final_xy_err_cm`, `target_vs_actual_xy_cm`, `joint_limit_near`."
        )

    if scope == "thumb":
        if compact:
            return (
                "L1 THUMB PRIMITIVE CONTRACT (exact bounds & grasp-Z formulas; strictly Thumb-private):\n"
                f"- Bounds (clamped & logged in `clamped_params`): `thumb_opposition_deg` in [{lim.thumb_opp_deg[0]:.0f}, {lim.thumb_opp_deg[1]:.0f}] deg (grasp Verify requires >= {lim.grasp_min_opp_deg:.0f} deg); "
                f"`clamp_force_n` in [{lim.clamp_force_n[0]:.1f}, {lim.clamp_force_n[1]:.1f}] N (grasp Verify requires >= {lim.grasp_min_clamp_n:.1f} N); "
                f"`grasp_depth_cm` in [{lim.grasp_depth_cm_upright[0]:.1f}, {lim.grasp_depth_cm_upright[1]:.1f}] cm for upright `top_center` (clamped to <= {lim.grasp_depth_cm_rim_or_low[1]:.1f} cm for low-profile `hz<3.5cm` or rim grasps); "
                f"`radial_inward_cm` in [{lim.radial_inward_cm[0]:+.1f}, {lim.radial_inward_cm[1]:+.1f}] cm; `lateral_shift_cm` in [{lim.lateral_shift_cm[0]:+.1f}, {lim.lateral_shift_cm[1]:+.1f}] cm.\n"
                f"- Wrist Yaw/Tilt Bounds: `rim_angle_deg` clamped to [{lim.top_center_yaw_left_deg[0]:+.0f}, {lim.top_center_yaw_left_deg[1]:+.0f}] deg (left `top_center`), "
                f"[{lim.top_center_yaw_right_deg[0]:+.0f}, {lim.top_center_yaw_right_deg[1]:+.0f}] deg (right `top_center`), or [{lim.rim_yaw_deg[0]:+.0f}, {lim.rim_yaw_deg[1]:+.0f}] deg (rim grasps); "
                f"`wrist_pitch_deg` in [{lim.wrist_pitch_deg[0]:+.0f}, {lim.wrist_pitch_deg[1]:+.0f}] deg; `wrist_roll_deg` in [{lim.wrist_roll_deg[0]:+.0f}, {lim.wrist_roll_deg[1]:+.0f}] deg.\n"
                f"- Grasp-Z Formula: upright `top_center` -> `max(cz + 0.5cm, top - depth)`; low-profile -> `cz + 0.2cm - (depth - 1.8cm)`; rim -> `z_rim - depth`.\n"
                f"- Pre-Lift Tactile Probe (Thumb 3-phalange): triggers touch-check if `thumb < {lim.probe_thumb_min_n:.2f}N` (under-contact), `thumb > {lim.probe_thumb_wedge_n:.1f}N` (edge-wedge overpressure), object shifts > {lim.probe_max_shift_cm:.1f} cm, or tilts > {lim.probe_max_tilt_delta_deg:.0f} deg."
            )
        return (
            "L1 THUMB PRIMITIVE CONTRACT (Single Source of Truth — exact runtime formulas, bounds & Thumb-private probe rules):\n"
            f"- `thumb_opposition_deg` (THJ5): clamped to [{lim.thumb_opp_deg[0]:.0f}, {lim.thumb_opp_deg[1]:.0f}] deg; `grasp_object` Verify REJECTS values < {lim.grasp_min_opp_deg:.0f} deg.\n"
            f"- `clamp_force_n` (Thumb normal clamp): clamped to [{lim.clamp_force_n[0]:.1f}, {lim.clamp_force_n[1]:.1f}] N; `grasp_object` Verify REJECTS values < {lim.grasp_min_clamp_n:.1f} N.\n"
            f"- `grasp_depth_cm`: clamped to [{lim.grasp_depth_cm_upright[0]:.1f}, {lim.grasp_depth_cm_upright[1]:.1f}] cm for upright `top_center`, and to [{lim.grasp_depth_cm_rim_or_low[0]:.1f}, {lim.grasp_depth_cm_rim_or_low[1]:.1f}] cm for low-profile horizontal objects (`hz < 3.5 cm` and elongated) or `near_rim`/`near_right_rim`.\n"
            f"  * Exact L1 Grasp-Z math: upright `top_center` uses `grasp_z = max(cz + 0.5cm, top - depth)`; low-profile uses `grasp_z = cz + 0.2cm - (depth - 1.8cm)`; rim uses `grasp_z = z_rim - depth`.\n"
            f"- `radial_inward_cm` in [{lim.radial_inward_cm[0]:+.1f}, {lim.radial_inward_cm[1]:+.1f}] cm; `lateral_shift_cm` in [{lim.lateral_shift_cm[0]:+.1f}, {lim.lateral_shift_cm[1]:+.1f}] cm.\n"
            f"- `rim_angle_deg` (UR5 elbow-out singularity-free clamp): left `top_center` [{lim.top_center_yaw_left_deg[0]:+.0f}, {lim.top_center_yaw_left_deg[1]:+.0f}] deg; right `top_center` [{lim.top_center_yaw_right_deg[0]:+.0f}, {lim.top_center_yaw_right_deg[1]:+.0f}] deg; rim grasps [{lim.rim_yaw_deg[0]:+.0f}, {lim.rim_yaw_deg[1]:+.0f}] deg.\n"
            f"- `wrist_pitch_deg` in [{lim.wrist_pitch_deg[0]:+.0f}, {lim.wrist_pitch_deg[1]:+.0f}] deg (+ tilts top back toward -Y to fix `fwd_droop`); `wrist_roll_deg` in [{lim.wrist_roll_deg[0]:+.0f}, {lim.wrist_roll_deg[1]:+.0f}] deg (+ tilts top toward -X to fix `right_roll`). Verify rejects wrong-sign deltas > 6 deg and roll overshoots > 10 deg when `|right_roll| < 6 deg`.\n"
            f"- Pre-Lift Tactile Probe (Thumb 3-phalange private checks): fast-paths when healthy; triggers in-contact rescue if `thumb < {lim.probe_thumb_min_n:.2f}N`, `thumb > {lim.probe_thumb_wedge_n:.1f}N` (edge-wedge), `shift > {lim.probe_max_shift_cm:.1f}cm`, or `tilt_delta > {lim.probe_max_tilt_delta_deg:.0f}deg`.\n"
            "- Any parameter outside these bounds is clamped and explicitly logged in `clamped_params` — NEVER prescribe out-of-range numbers in skills!"
        )

    if scope == "four_fingers":
        if compact:
            return (
                "L1 FOUR-FINGER PRIMITIVE CONTRACT (exact 16-DOF bounds & 12-phalange probe rules; strictly 4F-private):\n"
                f"- Bounds (clamped & logged in `clamped_params`): `index/middle/ring/little_force_n` in [{lim.clamp_force_n[0]:.1f}, {lim.clamp_force_n[1]:.1f}] N (`retract_avoid` defaults to 0.25 N); "
                f"`finger_spread_deg` (J4 abduction) in [{lim.finger_spread_deg[0]:+.0f}, {lim.finger_spread_deg[1]:+.0f}] deg; "
                f"`preload_bump_deg` in [{lim.preload_bump_deg[0]:.0f}, {lim.preload_bump_deg[1]:.0f}] deg (locked right before lift); "
                f"`hold_tighten_deg` in [{lim.hold_tighten_deg[0]:.0f}, {lim.hold_tighten_deg[1]:.0f}] deg. `grasp_object` Verify requires >= {lim.min_engaged_opposing_fingers} non-retracted fingers.\n"
                f"- Pre-Lift Tactile Probe (4F 12-phalange): triggers touch-check if engaged fingers < {lim.min_engaged_opposing_fingers}, OR an ISOLATED single-finger wedge occurs (`max_ff > {lim.probe_ff_single_max_cap_n:.0f}N` carrying >= {int(lim.probe_ff_isolated_share * 100)}% of total 4F load, or > {lim.probe_ff_extreme_n:.0f}N). Distributed firm multi-finger loads (15-35N shared across >=2 fingers) fast-path cleanly!"
            )
        return (
            "L1 FOUR-FINGER PRIMITIVE CONTRACT (Single Source of Truth — exact 16-DOF bounds & 4F-private probe rules):\n"
            f"- Per-finger roles: each of `index/middle/ring/little` in `primary_oppose | cradle_support | anchor_hold | retract_avoid`. `grasp_object` Verify REJECTS plans with < {lim.min_engaged_opposing_fingers} active (non-`retract_avoid`) fingers.\n"
            f"- Per-finger clamp forces (`index/middle/ring/little_force_n`): clamped to [{lim.clamp_force_n[0]:.1f}, {lim.clamp_force_n[1]:.1f}] N (if omitted, `retract_avoid`=0.25N, `cradle_support`=0.85x base, others=1.0x base).\n"
            f"- `finger_spread_deg` (J4 abduction): clamped to [{lim.finger_spread_deg[0]:+.0f}, {lim.finger_spread_deg[1]:+.0f}] deg; maps to J4 angles `index=-s, middle=-0.35s, ring=-0.35s, little=-s` (negative narrows together, 0 = neutral parallel, positive fans wider).\n"
            f"- `preload_bump_deg`: clamped to [{lim.preload_bump_deg[0]:.0f}, {lim.preload_bump_deg[1]:.0f}] deg; added to current commanded finger flexion (with J4 held fixed) right before lifting (held at 80 N gravity ceiling during lift/transport).\n"
            f"- `hold_tighten_deg`: clamped to [{lim.hold_tighten_deg[0]:.0f}, {lim.hold_tighten_deg[1]:.0f}] deg (incremental flexion during held `reorient_held` / `move_held`; keep 0 when grip is already firm).\n"
            f"- Pre-Lift Tactile Probe (4F 12-phalange private checks): triggers in-contact rescue if engaged opposing fingers (< 0.30N) < {lim.min_engaged_opposing_fingers}, OR isolated single-finger wedge (`max_ff > {lim.probe_ff_single_max_cap_n:.0f}N` AND single finger carries >= {int(lim.probe_ff_isolated_share * 100)}% of total 4F force, OR `max_ff > {lim.probe_ff_extreme_n:.0f}N`). Distributed firm multi-finger wraps (e.g. 15-35N shared across 2-4 fingers) are healthy and fast-path directly to lift!\n"
            "- Any parameter outside these bounds is clamped and explicitly logged in `clamped_params` — NEVER prescribe out-of-range numbers in skills!"
        )

    return "\n\n".join([
        render_l1_contract("planner", compact=compact),
        render_l1_contract("thumb", compact=compact),
        render_l1_contract("four_fingers", compact=compact),
    ])


# ---------------------------------------------------------------------------
# Plan B: Selective Read-Only L1 Source Excerpt Inspector (Anomaly-Triggered)
# ---------------------------------------------------------------------------

def _read_ast_symbol_source(
    rel_file: str,
    symbol_path: str,
    *,
    max_lines: int = 45,
) -> str:
    """Read a single function or Class.method verbatim from package source (strictly read-only)."""
    path = _PKG_DIR / rel_file
    if not path.is_file():
        return ""
    src = path.read_text(encoding="utf-8")
    lines = src.splitlines()
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""

    parts = symbol_path.split(".")
    target_node: ast.AST | None = None
    if len(parts) == 1:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == parts[0]:
                target_node = node
                break
    elif len(parts) == 2:
        cls_name, meth_name = parts
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == meth_name:
                        target_node = sub
                        break
                break
    if target_node is None or not hasattr(target_node, "lineno") or not hasattr(target_node, "end_lineno"):
        return ""
    s_ln = max(1, int(target_node.lineno))
    e_ln = min(len(lines), int(target_node.end_lineno or s_ln))
    snippet_lines = lines[s_ln - 1 : e_ln]
    truncated = False
    if len(snippet_lines) > max_lines:
        snippet_lines = snippet_lines[:max_lines]
        truncated = True
    header = f"# {rel_file}:{s_ln}-{s_ln + len(snippet_lines) - 1} ({symbol_path})"
    body = "\n".join(snippet_lines)
    if truncated:
        body += "\n    # ... (truncated for conciseness)"
    return f"{header}\n{body}"


def _read_labeled_block(
    rel_file: str,
    start_marker: str,
    end_marker: str,
    *,
    max_lines: int = 55,
) -> str:
    """Read a labeled code block between two literal comment/header markers."""
    path = _PKG_DIR / rel_file
    if not path.is_file():
        return ""
    lines = path.read_text(encoding="utf-8").splitlines()
    s_idx: int | None = None
    e_idx: int | None = None
    for i, ln in enumerate(lines):
        if s_idx is None and start_marker in ln:
            s_idx = i
        elif s_idx is not None and end_marker in ln:
            e_idx = i
            break
    if s_idx is None:
        return ""
    if e_idx is None:
        e_idx = min(len(lines), s_idx + max_lines)
    chunk = lines[s_idx : min(e_idx, s_idx + max_lines)]
    header = f"# {rel_file}:{s_idx + 1}-{s_idx + len(chunk)}"
    return header + "\n" + "\n".join(chunk)


def detect_role_l1_anomalies(rollouts: list[Any], *, role: str) -> dict[str, Any]:
    """Scan sanitized observable rollouts for L1 execution/contract anomalies strictly scoped to `role`."""
    anomalies: list[str] = []
    triggered_symbols: list[tuple[str, str, str]] = []  # (kind, file, selector)

    def _add(kind: str, rel_file: str, selector: str, note: str) -> None:
        if note not in anomalies:
            anomalies.append(note)
        key = (kind, rel_file, selector)
        if key not in triggered_symbols:
            triggered_symbols.append(key)

    for ro in rollouts:
        rounds = getattr(ro, "observable_rounds", None) or []
        for rd in rounds:
            act = str(rd.get("action") or "")
            info = rd.get("info") if isinstance(rd.get("info"), dict) else {}
            clamped = info.get("clamped_params") if isinstance(info.get("clamped_params"), dict) else {}
            rej = bool(info.get("verify_rejected"))

            if role == "planner":
                if rej:
                    fb = str(info.get("feedback") or "")[:90]
                    _add("ast", "bimanual_runtime.py", "BimanualHarness._verify_plan_safety", f"verify_rejected({act}): {fb}")
                if act == "place_object":
                    ik_u = bool(info.get("ik_unreachable")) or (info.get("released") is False)
                    ik_e = float(info.get("ik_max_err_cm") or info.get("final_xy_err_cm") or 0.0)
                    drift = info.get("target_vs_actual_xy_cm")
                    drift_norm = 0.0
                    if isinstance(drift, (list, tuple)) and len(drift) >= 2:
                        drift_norm = (float(drift[0]) ** 2 + float(drift[1]) ** 2) ** 0.5
                    if ik_u or ik_e >= 2.5 or drift_norm >= 4.0:
                        _add("block", "bimanual_runtime.py", "4. place_object||5. release_and_retract", f"place_object anomaly (ik_err={ik_e:.1f}cm, unreachable={ik_u}, xy_drift={drift_norm:.1f}cm)")
                        _add("ast", "bimanual_primitives.py", "BimanualPrimitives.transport_and_place", f"transport_and_place IK/release guard (ik_err={ik_e:.1f}cm)")
                elif act == "move_held" and (info.get("obstruction_suspected") or float(info.get("ik_err_cm") or 0.0) >= 2.5):
                    _add("block", "bimanual_runtime.py", "3. reorient_held / move_held||4. place_object", f"move_held obstruction/IK residual ({info.get('ik_err_cm')}cm)")
                elif act == "grasp_object" and float(info.get("ik_desc_err_cm") or 0.0) >= 5.0:
                    _add("ast", "bimanual_primitives.py", "BimanualPrimitives._compute_grasp_pose", f"grasp_object high descent IK error ({info.get('ik_desc_err_cm')}cm)")
                elif act in ("open_door", "close_door"):
                    dr = info.get("door_result") if isinstance(info.get("door_result"), dict) else {}
                    if float(dr.get("ik_max_err_cm") or 0.0) >= 3.0 or dr.get("clamped_params"):
                        fn = "BimanualPrimitives.open_hinge_door" if act == "open_door" else "BimanualPrimitives.close_hinge_door"
                        _add("ast", "bimanual_primitives.py", fn, f"{act} IK/clamp anomaly")
                p_clamped = {k: v for k, v in clamped.items() if k in PLANNER_PARAM_KEYS}
                if p_clamped:
                    _add("block", "bimanual_runtime.py", "4. place_object||5. release_and_retract", f"planner clamped_params={p_clamped}")

            elif role == "thumb":
                t_clamped = {k: v for k, v in clamped.items() if k in THUMB_PARAM_KEYS}
                if t_clamped:
                    _add("ast", "bimanual_primitives.py", "BimanualPrimitives._compute_grasp_pose", f"thumb clamped_params={t_clamped}")
                if act == "grasp_object" and float(info.get("ik_desc_err_cm") or 0.0) >= 3.0:
                    _add("ast", "bimanual_primitives.py", "BimanualPrimitives._compute_grasp_pose", f"grasp descent IK error ({info.get('ik_desc_err_cm')}cm)")
                if act == "reorient_held" and rej:
                    _add("ast", "bimanual_runtime.py", "BimanualHarness._verify_negotiation", f"reorient verify_rejected: {str(info.get('feedback') or '')[:80]}")

            elif role == "four_fingers":
                f_clamped = {k: v for k, v in clamped.items() if k in FOUR_FINGER_PARAM_KEYS}
                if f_clamped:
                    _add("ast", "bimanual_primitives.py", "_spread_j4_deg", f"4F clamped_params={f_clamped}")
                    _add("ast", "bimanual_primitives.py", "_lock_preload_deg", f"4F preload clamp: {f_clamped}")
                ps = info.get("probe_summary") if isinstance(info.get("probe_summary"), dict) else {}
                ff_viols = [
                    str(v) for v in (ps.get("violations") or [])
                    if any(tok in str(v) for tok in ("ff_", "opposing_fingers", "skew"))
                ]
                if ff_viols:
                    _add("ast", "bimanual_primitives.py", "_lock_preload_deg", f"4F tactile probe violations={ff_viols[:2]}")

    return {"anomalies": anomalies[:6], "symbols": triggered_symbols[:3]}


def extract_l1_source_excerpts_for_anomalies(
    rollouts: list[Any],
    *,
    role: str,
    max_total_lines: int = 135,
) -> str:
    """Plan B: Return concise read-only L1 source excerpts ONLY when rollouts exhibit L1 anomalies for `role`.

    Returns `""` (zero extra tokens!) when rollouts have no L1 kinematic/clamp/Verify anomalies.
    Strictly preserves 3-vs-12 privacy and never reads privileged oracle code.
    """
    det = detect_role_l1_anomalies(rollouts, role=role)
    syms = det["symbols"]
    if not syms:
        return ""

    blocks: list[str] = []
    budget = max(45, int(max_total_lines))
    for idx, (kind, rel_file, selector) in enumerate(syms):
        rem = len(syms) - idx
        if budget <= 12:
            break
        per_cap = max(30, min(50, budget // max(1, rem)))
        if kind == "ast":
            code = _read_ast_symbol_source(rel_file, selector, max_lines=per_cap)
        else:
            s_mark, e_mark = selector.split("||", 1)
            code = _read_labeled_block(rel_file, s_mark, e_mark, max_lines=per_cap)
        if code:
            blocks.append(code)
            budget -= len(code.splitlines())

    if not blocks:
        return ""
    reasons = "; ".join(det["anomalies"])
    return (
        f"\n【Read-Only L1 Primitive Source Reference (auto-attached for detected L1 anomalies: {reasons})】\n"
        "Inspect the exact L1 execution code below so your skill update aligns strictly with true primitive kinematics, clamps, and Verify gates:\n"
        "```python\n"
        + "\n\n".join(blocks)
        + "\n```\n"
    )
