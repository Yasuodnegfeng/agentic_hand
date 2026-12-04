"""Bimanual L1 Executable Motor Primitives for Long-Horizon Bench2Dex Tasks.

Pure Robot-SDK control (encoders + 15-phalange ContactSensors + palm Jacobian DLS-IK
+ 100Hz hardware tactile grasp). Supports both right and left UR5 + ShadowHand arms
for multi-stage bimanual manipulation with zero task-specific hardcoded coordinates
or privileged evaluator oracle access:
  * open_hinge_door     : parameterized circular arc sweep using observable articulation qpos
  * close_hinge_door    : parameterized return arc sweep or linear push using observable qpos
  * grasp_object        : approach + 100Hz tactile wrap & bilateral force closure
  * transport_and_place : preload-locked multi-waypoint carry + controlled release
  * retract_arm         : safe high retraction clearing observed scene objects
"""

from __future__ import annotations

import math
from typing import Any, Callable

from .bilateral_negotiation import evaluate_contact_belief_violations
from .kinematics import (
    dls_step,
    offset_point_jacobian,
    quat_error_axis_angle,
    quat_to_rotmat,
    rotmat_to_quat,
)
from .l1_contract import L1_LIMITS, clamp_with_log
from .protocol import HardwareRPCClient
from .sdk_spec import (
    CONTACT_PHALANGES,
    FOUR_FINGER_JOINTS,
    FOUR_FINGER_NAMES,
    HardwareObservation,
    LEFT_ARM_WRIST_JOINTS,
    LEFT_CONTACT_PHALANGES,
    LEFT_FOUR_FINGER_JOINTS,
    LEFT_THUMB_JOINTS,
    RIGHT_ARM_WRIST_JOINTS,
    THUMB_JOINTS,
)


def _phalange_breakdown(obs: HardwareObservation, arm: str) -> dict[str, dict[str, float]]:
    """Normalized 15-phalange contact force breakdown (3 thumb + 12 four-finger) for any arm."""
    fmap = obs.left_phalange_forces_n if arm == "left" else obs.phalange_forces_n
    cmap = LEFT_CONTACT_PHALANGES if arm == "left" else CONTACT_PHALANGES
    out: dict[str, dict[str, float]] = {}
    t_links = fmap.get("thumb") or {}
    td, tm, tp = cmap["thumb"]
    out["thumb"] = {
        "distal": round(float(t_links.get(td, 0.0)), 2),
        "middle": round(float(t_links.get(tm, 0.0)), 2),
        "proximal": round(float(t_links.get(tp, 0.0)), 2),
    }
    for f in FOUR_FINGER_NAMES:
        links = fmap.get(f) or {}
        dk, mk, pk = cmap[f]
        out[f] = {
            "tip": round(float(links.get(dk, 0.0)), 2),
            "mid": round(float(links.get(mk, 0.0)), 2),
            "prox": round(float(links.get(pk, 0.0)), 2),
        }
    return out


def _quat_angle_delta_deg(q0: list[float] | None, q1: list[float] | None) -> float:
    """Axis-invariant 3D orientation delta (deg) between two wxyz quaternions."""
    if not q0 or not q1 or len(q0) != 4 or len(q1) != 4:
        return 0.0
    n0 = math.sqrt(sum(float(v) * float(v) for v in q0))
    n1 = math.sqrt(sum(float(v) * float(v) for v in q1))
    if n0 < 1e-8 or n1 < 1e-8:
        return 0.0
    dot = abs(sum((float(a) / n0) * (float(b) / n1) for a, b in zip(q0, q1)))
    dot = max(-1.0, min(1.0, dot))
    return round(math.degrees(2.0 * math.acos(dot)), 1)


def _measure_prelift_probe_report(
    obs_before: HardwareObservation,
    obs_after: HardwareObservation,
    obj_id: str,
    arm: str,
    *,
    affordance: str,
    desc_err_m: float,
    used_params: dict[str, Any],
) -> dict[str, Any]:
    """Build a purely physical, task-agnostic pre-lift tactile & object-motion report."""
    f_map = _finger_forces(obs_after, arm)
    thumb_n = round(float(f_map["thumb"]), 2)
    ff_n = {f: round(float(f_map[f]), 2) for f in FOUR_FINGER_NAMES}
    opp_sum = round(sum(ff_n.values()), 2)
    engaged_opp = sum(1 for v in ff_n.values() if v >= 0.30)
    rad_sum = ff_n["index"] + ff_n["middle"]
    uln_sum = ff_n["ring"] + ff_n["little"]
    skew = round((rad_sum - uln_sum) / max(opp_sum, 1e-3), 2) if opp_sum >= 0.30 else 0.0
    max_ff_f = max(ff_n.items(), key=lambda kv: kv[1])

    shift_cm = 0.0
    tilt_delta_deg = 0.0
    if obj_id in obs_before.scene_objects_w and obj_id in obs_after.scene_objects_w:
        c0 = obs_before.scene_objects_w[obj_id].get("center_w") or [0.0, 0.0, 0.0]
        c1 = obs_after.scene_objects_w[obj_id].get("center_w") or [0.0, 0.0, 0.0]
        shift_cm = round(
            math.sqrt(sum((float(c1[i]) - float(c0[i])) ** 2 for i in range(3))) * 100.0,
            2,
        )
        q0 = obs_before.scene_objects_w[obj_id].get("root_quat_wxyz")
        q1 = obs_after.scene_objects_w[obj_id].get("root_quat_wxyz")
        tilt_delta_deg = _quat_angle_delta_deg(q0, q1)

    phal = _phalange_breakdown(obs_after, arm)
    return {
        "arm": arm,
        "object_id": obj_id,
        "affordance": affordance,
        "thumb_force_n": thumb_n,
        "thumb_phalanges_n": phal["thumb"],
        "ff_forces_n": ff_n,
        "ff_phalanges_n": {f: phal[f] for f in FOUR_FINGER_NAMES},
        "forces_at_probe": {"thumb": thumb_n, **ff_n},
        "engaged_opposing_fingers": engaged_opp,
        "opposing_sum_n": opp_sum,
        "radial_ulnar_skew": skew,
        "max_ff_finger": max_ff_f[0],
        "max_ff_force_n": max_ff_f[1],
        "object_prelift_shift_cm": shift_cm,
        "object_prelift_tilt_delta_deg": tilt_delta_deg,
        "ik_desc_err_cm": round(float(desc_err_m) * 100.0, 2),
        "used_params": dict(used_params),
    }


def _articulation_joint_rad(obs: HardwareObservation, obj_id: str, joint_name: str = "joint_0") -> float | None:
    """Read an articulated object's observable joint angle (rad) from scene perception/state (never evaluator oracle)."""
    entry = obs.scene_objects_w.get(obj_id)
    if not isinstance(entry, dict):
        return None
    qpos = entry.get("qpos")
    if isinstance(qpos, dict) and joint_name in qpos:
        return float(qpos[joint_name])
    if isinstance(qpos, dict) and qpos:
        return float(next(iter(qpos.values())))
    return None


def _scene_max_top_z(obs: HardwareObservation, default_z: float = 0.95) -> float:
    """Compute the highest observed top surface Z across all tracked scene objects (task-agnostic)."""
    tops = [
        float(o["center_w"][2]) + float(o["half_extents_w"][2])
        for o in obs.scene_objects_w.values()
        if isinstance(o, dict) and "center_w" in o and "half_extents_w" in o
    ]
    return max(tops) if tops else default_z


def _object_horiz_radius_m(obj_info: dict[str, Any]) -> float:
    """Rotation-invariant horizontal radius (m) of a roughly circular/compact object from its live AABB + pose."""
    he = obj_info.get("half_extents_w") or [0.06, 0.06, 0.04]
    r_m = 0.5 * (float(he[0]) + float(he[1]))
    q = obj_info.get("root_quat_wxyz")
    if q and len(q) == 4:
        rot = quat_to_rotmat(q)
        r_m = r_m / max(1.0, abs(rot[0][0]) + abs(rot[0][1]))
    return r_m


def _finger_forces(obs: HardwareObservation, arm: str) -> dict[str, float]:
    fmap = obs.left_phalange_forces_n if arm == "left" else obs.phalange_forces_n
    return {f: sum(links.values()) for f, links in fmap.items()}


def _thumb_distal_force_n(obs: HardwareObservation, arm: str) -> float:
    fmap = obs.left_phalange_forces_n if arm == "left" else obs.phalange_forces_n
    th = fmap.get("thumb") or {}
    return sum(float(v) for k, v in th.items() if "distal" in str(k).lower())


def _finger_phalange_parts(obs: HardwareObservation, arm: str, finger: str) -> tuple[float, float, float]:
    """Return `(distal/tip, middle/mid, proximal/prox)` force magnitudes (N) for one finger."""
    fmap = obs.left_phalange_forces_n if arm == "left" else obs.phalange_forces_n
    links = fmap.get(finger) or {}
    distal = middle = proximal = 0.0
    for k, v in links.items():
        kl = str(k).lower()
        fv = float(v)
        if "distal" in kl or "tip" in kl:
            distal += fv
        elif "middle" in kl or "mid" in kl:
            middle += fv
        elif "prox" in kl:
            proximal += fv
    return distal, middle, proximal


# Measured flexion (deg) above which a finger/thumb joint is NOT considered open (hand blocked by an object).
OPEN_POSTURE_MAX_FLEX_DEG = 25.0
# Upper bound (N) on thumb middle+proximal residual that can be attributed to internal self-collision.
THUMB_BASE_SELF_COLLISION_MAX_N = 8.0


def _hand_measured_open(
    obs: HardwareObservation,
    arm: str,
    *,
    max_flex_deg: float = OPEN_POSTURE_MAX_FLEX_DEG,
) -> tuple[bool, str]:
    """Observable proof that the hand ACTUALLY opened (measured joints, not commanded targets).

    Checks measured flexion of thumb THJ2/THJ1 and four-finger J3/J2. If any required joint reading is
    missing, or any flexion stays above `max_flex_deg`, the hand cannot be certified open (fail-closed):
    an object blocking the fingers keeps them flexed, whereas internal self-collision occurs with open joints.
    """
    jpos = obs.joint_pos_deg or {}
    tj = _thumb_joints(arm)
    names: list[str] = [tj[2], tj[3]]
    for joints in _four_finger_joints(arm).values():
        names.extend([joints[1], joints[2]])
    worst_name, worst_val = "", -1e9
    for n in names:
        v = jpos.get(n)
        if v is None:
            return False, f"missing_joint_evidence({n})"
        fv = float(v)
        if fv > worst_val:
            worst_name, worst_val = n, fv
    if worst_val > float(max_flex_deg):
        return False, f"joint_still_flexed({worst_name}={worst_val:.1f}deg)"
    return True, ""


def _is_thumb_self_collision_only(
    obs: HardwareObservation,
    arm: str,
    *,
    contact_clear_sum_n: float = 0.25,
    contact_clear_max_finger_n: float = 0.15,
    allow_low_distal_n: float = 0.0,
    max_base_force_n: float = THUMB_BASE_SELF_COLLISION_MAX_N,
    require_open_posture: bool = True,
) -> tuple[bool, str]:
    """Detect ShadowHand internal thumb self-collision under unfiltered_net tactile sensing.

    Under unfiltered net body forces, ShadowHand's thumb proximal/middle links (or thumb tip near
    the index knuckle) can register internal self-collision even while the hand is wide open and
    all four opposing fingers are completely unloaded (0.00 N).

    Evidence required (fail-closed): (1) all four opposing fingers unloaded, (2) thumb distal unloaded
    (or below `allow_low_distal_n`), (3) bounded thumb middle+proximal residual (<= `max_base_force_n`),
    and (4) MEASURED joint posture proves the hand actually opened (an object hooked by the thumb keeps
    the thumb/fingers flexed). Missing joint evidence never certifies self-collision.
    """
    f_now = _finger_forces(obs, arm)
    ff_vals = [float(f_now.get(f, 0.0)) for f in FOUR_FINGER_NAMES]
    if sum(ff_vals) >= contact_clear_sum_n or max(ff_vals, default=0.0) >= contact_clear_max_finger_n:
        return False, ""
    _, th_mid, th_prox = _finger_phalange_parts(obs, arm, "thumb")
    if (th_mid + th_prox) > float(max_base_force_n):
        return False, ""
    if require_open_posture:
        is_open, _ = _hand_measured_open(obs, arm)
        if not is_open:
            return False, ""
    th_distal = _thumb_distal_force_n(obs, arm)
    if th_distal < contact_clear_max_finger_n:
        return True, "thumb_base_self_collision_only"
    th_total = float(f_now.get("thumb", 0.0))
    if allow_low_distal_n > 0.0 and th_total <= allow_low_distal_n:
        return True, "unilateral_low_thumb_clear"
    return False, ""


def _is_open_hand_self_collision_only(
    obs: HardwareObservation,
    arm: str,
    *,
    contact_clear_sum_n: float = 0.25,
    contact_clear_max_finger_n: float = 0.15,
    allow_low_distal_n: float = 0.0,
    allow_ulnar_pair: bool = False,
) -> tuple[bool, str]:
    """Detect ShadowHand internal self-collision when the hand is commanded flat-open under unfiltered_net.

    Covers both thumb-base self-collision (4F=0, thumb.distal=0) and ulnar adjacent-finger
    self-collision (`little.distal` pressing against `ring.middle` while `thumb.distal`, `index`,
    `middle`, `ring.distal`, and `ring.proximal` are all unloaded).
    """
    is_th_sc, th_mode = _is_thumb_self_collision_only(
        obs,
        arm,
        contact_clear_sum_n=contact_clear_sum_n,
        contact_clear_max_finger_n=contact_clear_max_finger_n,
        allow_low_distal_n=allow_low_distal_n,
    )
    if is_th_sc:
        return True, th_mode
    if not allow_ulnar_pair:
        return False, ""
    is_open, _ = _hand_measured_open(obs, arm)
    if not is_open:
        return False, ""
    f_now = _finger_forces(obs, arm)
    th_distal = _thumb_distal_force_n(obs, arm)
    if (
        th_distal >= contact_clear_max_finger_n
        or float(f_now.get("index", 0.0)) >= contact_clear_max_finger_n
        or float(f_now.get("middle", 0.0)) >= contact_clear_max_finger_n
    ):
        return False, ""
    r_dist, r_mid, r_prox = _finger_phalange_parts(obs, arm, "ring")
    l_dist, _, _ = _finger_phalange_parts(obs, arm, "little")
    if (
        r_dist < contact_clear_max_finger_n
        and r_prox < contact_clear_max_finger_n
        and r_mid >= contact_clear_max_finger_n
        and l_dist >= contact_clear_max_finger_n
    ):
        return True, "ulnar_ring_little_self_collision_only"
    return False, ""


def _arm_joints(arm: str) -> tuple[str, ...]:
    return LEFT_ARM_WRIST_JOINTS if arm == "left" else RIGHT_ARM_WRIST_JOINTS


def _thumb_joints(arm: str) -> tuple[str, ...]:
    return LEFT_THUMB_JOINTS if arm == "left" else THUMB_JOINTS


def _four_finger_joints(arm: str) -> dict[str, tuple[str, str, str, str]]:
    return LEFT_FOUR_FINGER_JOINTS if arm == "left" else FOUR_FINGER_JOINTS


def _spread_j4_deg(spread_deg: float = 0.0, clamped_log: dict[str, dict[str, Any]] | None = None) -> dict[str, float]:
    """Map Four-Finger Agent scalar spread_deg to per-finger J4 abduction angles."""
    lo, hi = L1_LIMITS.finger_spread_deg
    s = clamp_with_log("finger_spread_deg", float(spread_deg), lo, hi, clamped_log)
    return {"index": -s, "middle": -0.35 * s, "ring": -0.35 * s, "little": -s}


def _open_hand_deg(
    arm: str,
    opp_deg: float = 40.0,
    spread_deg: float = 0.0,
    clamped_log: dict[str, dict[str, Any]] | None = None,
) -> dict[str, float]:
    tj = _thumb_joints(arm)
    j4 = _spread_j4_deg(spread_deg, clamped_log=clamped_log)
    out = {tj[0]: opp_deg, tj[1]: 30.0, tj[2]: 6.0, tj[3]: 5.0}
    for f, joints in _four_finger_joints(arm).items():
        out.update({joints[0]: j4[f], joints[1]: 12.0, joints[2]: 8.0, joints[3]: 5.0})
    return out


def _flat_open_hand_deg(
    arm: str,
    *,
    opp_deg: float = 5.0,
    spread_deg: float = 0.0,
) -> dict[str, float]:
    """Fully flat extended hand posture for confirmed tactile release (zero flexion preload)."""
    tj = _thumb_joints(arm)
    j4 = _spread_j4_deg(spread_deg)
    out: dict[str, float] = {
        tj[0]: max(0.0, min(15.0, float(opp_deg))),
        tj[1]: 5.0,
        tj[2]: 0.0,
        tj[3]: 0.0,
    }
    for f, joints in _four_finger_joints(arm).items():
        out.update({joints[0]: j4[f], joints[1]: 0.0, joints[2]: 0.0, joints[3]: 0.0})
    return out


def _curled_hook_deg(arm: str) -> dict[str, float]:
    """Downward-pointing flat blade (J3=80 deg, J2/J1 straight) for hooking hinged door edges."""
    tj = _thumb_joints(arm)
    out = {tj[0]: 0.0, tj[1]: 0.0, tj[2]: 0.0, tj[3]: 0.0}
    for f, joints in _four_finger_joints(arm).items():
        out.update({joints[0]: 0.0, joints[1]: 80.0, joints[2]: 5.0, joints[3]: 5.0})
    return out


def _lock_preload_deg(obs: HardwareObservation, arm: str, bump_deg: float = 14.0) -> dict[str, float]:
    """Preserve current commanded finger preload + inward pinch margin (THJ5 & J4 fixed).

    Left ShadowHand mirrors THJ2 axis: inward flexion is negative on `l_THJ2`.
    """
    out: dict[str, float] = {}
    tj = _thumb_joints(arm)
    thj2_sign = -1.0 if arm == "left" else 1.0
    for idx, j in enumerate(tj):
        cur = float(obs.last_commanded_deg.get(j, obs.joint_pos_deg.get(j, 0.0)))
        lo, hi = obs.joint_limits_deg.get(j, (-60.0, 90.0))
        delta = 0.0 if idx == 0 else (thj2_sign * bump_deg if idx == 2 else bump_deg)
        out[j] = min(hi, max(lo, cur + delta))
    for f, joints in _four_finger_joints(arm).items():
        for idx, j in enumerate(joints):
            cur = float(obs.last_commanded_deg.get(j, obs.joint_pos_deg.get(j, 0.0)))
            lo, hi = obs.joint_limits_deg.get(j, (-20.0, 90.0))
            out[j] = min(hi, max(lo, cur + (bump_deg if idx > 0 else 0.0)))
    return out


def yaw_top_down_quat(yaw_deg: float) -> list[float]:
    """Top-down palm orientation rotated around world +Z by yaw_deg (0 = fingers +Y, -90 = +X, +90 = -X)."""
    r = math.radians(float(yaw_deg))
    c, s = math.cos(r), math.sin(r)
    return rotmat_to_quat([[-c, 0.0, -s], [-s, 0.0, c], [0.0, 1.0, 0.0]])


def compose_wrist_offset(base_quat: list[float], pitch_deg: float = 0.0, roll_deg: float = 0.0) -> list[float]:
    """World-frame wrist offset on top of a base palm orientation (generic, task-agnostic).

    pitch_deg > 0: rotate about world +x so a held object's top tilts back toward the robot (-y),
                   i.e. counteracts positive forward droop toward +y.
    roll_deg  > 0: rotate about world y so a held object's top tilts toward -x,
                   i.e. counteracts positive right roll toward +x.
    """
    p = math.radians(float(pitch_deg))
    r = math.radians(float(roll_deg))
    if abs(p) < 1e-4 and abs(r) < 1e-4:
        return list(base_quat)
    cp, sp = math.cos(p), math.sin(p)
    cr, sr = math.cos(-r), math.sin(-r)
    rx = [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]]
    ry = [[cr, 0.0, sr], [0.0, 1.0, 0.0], [-sr, 0.0, cr]]
    rb = quat_to_rotmat(base_quat)
    m = [[sum(ry[i][k] * rx[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    rc = [[sum(m[i][k] * rb[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    return rotmat_to_quat(rc)


def measure_wrist_offset(base_quat: list[float], palm_quat: list[float]) -> tuple[float, float]:
    """Inverse of `compose_wrist_offset`: measured (pitch_deg, roll_deg) of the actual palm vs. the base orientation."""
    rb = quat_to_rotmat(base_quat)
    ra = quat_to_rotmat(palm_quat)
    m = [[sum(ra[i][k] * rb[j][k] for k in range(3)) for j in range(3)] for i in range(3)]
    pitch = math.degrees(math.atan2(-m[1][2], m[1][1]))
    roll = -math.degrees(math.atan2(-m[2][0], m[0][0]))
    return pitch, roll


class BimanualPrimitives:
    """Reusable bimanual L1 motor primitives for long-horizon Bench2Dex tasks."""

    def __init__(self, client: HardwareRPCClient, cfg: dict[str, Any]) -> None:
        self.client = client
        self.cfg = cfg
        h_cfg = cfg.get("harness", {})
        hand_cfg = cfg.get("hand", {})
        self.ik_iters = int(h_cfg.get("ik_max_iters", 45))
        self.ik_damping = float(h_cfg.get("ik_damping", 0.005))
        self.ik_tol = float(h_cfg.get("ik_pos_tol_m", 0.010))
        self.ik_step_s = float(h_cfg.get("ik_step_duration_s", 0.12))
        self.ik_max_dq = math.radians(float(h_cfg.get("ik_max_joint_step_deg", 6.0)))
        self.grasp_offset_right = [float(v) for v in hand_cfg.get("palm_grasp_offset_m", [0.015, -0.04, 0.105])]
        self.grasp_offset_left = [-self.grasp_offset_right[0], self.grasp_offset_right[1], self.grasp_offset_right[2]]
        self.pinch_center_offset_m = float(hand_cfg.get("pinch_center_offset_m", 0.012))
        orient = hand_cfg.get("palm_orientation_matrix", [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
        self.right_top_down_quat = rotmat_to_quat(orient)
        self.left_top_down_quat = self.right_top_down_quat
        self.last_ori_err_deg: float = 0.0
        self.last_joint_limit_hits: list[str] = []
        self.last_transport_info: dict[str, Any] = {}
        self.last_release_info: dict[str, Any] = {}
        self.last_abort_info: dict[str, Any] = {}

    def _confirmed_open_release(
        self,
        obs: HardwareObservation,
        arm: str,
        *,
        primary_open_deg: dict[str, float],
        release_force_n: float = 0.5,
        primary_duration_s: float = 0.45,
        max_retries: int = 2,
        contact_clear_sum_n: float = 0.25,
        contact_clear_max_finger_n: float = 0.15,
    ) -> tuple[HardwareObservation, bool, dict[str, Any]]:
        """Open hand and confirm via live tactile sensors that object contact has actually cleared.

        Prevents blind upward/backward retraction while fingers are still pinching or snagging the object.
        """
        rel_f = max(0.25, float(release_force_n))
        force_limits = {"thumb": rel_f, **{f: rel_f for f in FOUR_FINGER_NAMES}}
        schedule: list[tuple[dict[str, float], float]] = [(dict(primary_open_deg), float(primary_duration_s))]
        if max_retries >= 1:
            schedule.append((_flat_open_hand_deg(arm, opp_deg=5.0, spread_deg=0.0), 0.35))
        if max_retries >= 2:
            # Fan fingers apart (+spread_deg) & keep thumb off palm so little/ring do not self-collide
            schedule.append((_flat_open_hand_deg(arm, opp_deg=10.0, spread_deg=8.0), 0.35))

        attempts = 0
        released = False
        clear_mode = ""
        f_now: dict[str, float] = {}
        f_sum = 0.0
        f_max = 0.0
        for targets_deg, dur_s in schedule:
            attempts += 1
            self.client.execute_sdk_frame(
                active_joint_targets_deg=targets_deg,
                finger_max_force_n=force_limits,
                duration_s=dur_s,
                speed_level="normal",
                check_lift_hold=False,
                hold_duration_s=0.0,
                arm=arm,
            )
            obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
            f_now = _finger_forces(obs, arm)
            f_sum = sum(f_now.values())
            f_max = max(f_now.values(), default=0.0)
            if f_sum < contact_clear_sum_n and f_max < contact_clear_max_finger_n:
                released = True
                clear_mode = "all_zero"
                break
            if attempts >= 2 or attempts == len(schedule):
                is_sc, sc_mode = _is_open_hand_self_collision_only(
                    obs,
                    arm,
                    contact_clear_sum_n=contact_clear_sum_n,
                    contact_clear_max_finger_n=contact_clear_max_finger_n,
                    allow_low_distal_n=1.5 if attempts == len(schedule) else 0.0,
                    allow_ulnar_pair=(attempts >= 2),
                )
                if is_sc:
                    released = True
                    clear_mode = sc_mode
                    break

        # Deadlock-free unilateral micro-lift escape (strictly fail-closed):
        # If the hand is ALREADY measured open AND contact is strictly unilateral (thumb-only OR 4F-only,
        # so bilateral pinching/holding is physically impossible), a finger/thumb side may simply be
        # resting against the tabletop or a fallen object. Perform one gentle +3 cm vertical micro-lift
        # with no horizontal sweep and re-verify tactile clearance; certify release ONLY if forces drop to zero.
        if not released and max_retries >= 1 and _hand_measured_open(obs, arm):
            th_n = float(f_now.get("thumb", 0.0))
            ff_sum_n = sum(float(f_now.get(fn, 0.0)) for fn in FOUR_FINGER_NAMES)
            strictly_unilateral = (th_n < contact_clear_max_finger_n) or (ff_sum_n < contact_clear_sum_n)
            if strictly_unilateral:
                try:
                    gp_now = self.grasp_point_w(obs, arm)
                    open_last = dict(schedule[-1][0])
                    obs, _ = self.ik_move(
                        obs,
                        [gp_now[0], gp_now[1], gp_now[2] + 0.03],
                        open_last,
                        arm=arm,
                        max_force_n=rel_f,
                        speed="slow",
                        max_step_m=0.012,
                        max_dq_deg=8.0,
                        max_iters=12,
                    )
                    obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
                    f_now = _finger_forces(obs, arm)
                    f_sum = sum(f_now.values())
                    f_max = max(f_now.values(), default=0.0)
                    if f_sum < contact_clear_sum_n and f_max < contact_clear_max_finger_n:
                        released = True
                        clear_mode = "micro_lift_unilateral_clear"
                except Exception:
                    pass

        diag: dict[str, Any] = {
            "release_confirmed": released,
            "release_attempts": attempts,
            "residual_force_sum_n": round(f_sum, 2),
            "residual_max_finger_n": round(f_max, 2),
            "residual_forces_n": {k: round(v, 2) for k, v in f_now.items()},
        }
        if clear_mode:
            diag["release_clear_mode"] = clear_mode
        self.last_release_info = diag
        return obs, released, diag

    def default_quat(self, arm: str) -> list[float]:
        return self.left_top_down_quat if arm == "left" else self.right_top_down_quat

    def grasp_point_w(self, obs: HardwareObservation, arm: str) -> list[float]:
        pose = obs.left_palm_pose_w if arm == "left" else obs.palm_pose_w
        off_local = self.grasp_offset_left if arm == "left" else self.grasp_offset_right
        rot = quat_to_rotmat(pose[3:7])
        off = [sum(rot[i][j] * off_local[j] for j in range(3)) for i in range(3)]
        return [pose[i] + off[i] for i in range(3)]

    def ik_move(
        self,
        obs: HardwareObservation,
        target_w: list[float],
        finger_targets_deg: dict[str, float],
        *,
        arm: str = "right",
        max_force_n: float = 15.0,
        speed: str = "normal",
        max_step_m: float | None = None,
        target_quat: list[float] | None = None,
        max_iters: int | None = None,
        ori_weight: float = 0.35,
        ori_tol_deg: float | None = None,
        max_ori_step_deg: float = 10.3,
        max_dq_deg: float | None = None,
    ) -> tuple[HardwareObservation, float]:
        """Closed-loop DLS-IK tracking for either right or left arm.

        If `ori_tol_deg` is given, the loop only terminates once BOTH position and orientation have
        converged (enables slow in-place wrist reorientation without translating the palm).
        `max_ori_step_deg` caps the per-step orientation correction for smooth, slow rotations.
        `max_dq_deg` optionally overrides the per-step joint angle cap (used for crisp empty-hand retracts).
        """
        arm_joints = _arm_joints(arm)
        off_local = self.grasp_offset_left if arm == "left" else self.grasp_offset_right
        q_tgt = target_quat or self.default_quat(arm)
        force_limits = {"thumb": max_force_n, **{f: max_force_n for f in FOUR_FINGER_NAMES}}
        step_cap = max_step_m if max_step_m is not None else (0.018 if speed == "slow" else 0.035)
        dq_cap = math.radians(float(max_dq_deg)) if max_dq_deg is not None else self.ik_max_dq
        iters = max_iters or self.ik_iters
        err_norm = float("inf")
        ori_cap = math.radians(max(0.2, float(max_ori_step_deg)))
        ori_tol = math.radians(float(ori_tol_deg)) if ori_tol_deg is not None else None
        self.last_ori_err_deg = float("nan")
        self.last_joint_limit_hits = []
        prev_err: tuple[float, float] | None = None
        stall = 0

        for _ in range(iters):
            pose = obs.left_palm_pose_w if arm == "left" else obs.palm_pose_w
            jac_raw = obs.left_palm_jacobian if arm == "left" else obs.palm_jacobian
            if not jac_raw or not pose:
                raise RuntimeError(f"Missing {arm} palm Jacobian/pose from sim server.")
            gp = self.grasp_point_w(obs, arm)
            pos_err = [target_w[i] - gp[i] for i in range(3)]
            err_norm = math.sqrt(sum(e * e for e in pos_err))
            ori_full = quat_error_axis_angle(q_tgt, pose[3:7])
            ori_norm = math.sqrt(sum(e * e for e in ori_full))
            self.last_ori_err_deg = math.degrees(ori_norm)
            if err_norm <= self.ik_tol and (ori_tol is None or ori_norm <= ori_tol):
                break
            # Stall early-stop (joint limits / contact): neither position nor orientation improving for 4 steps
            if prev_err is not None and (prev_err[0] - err_norm) < 0.0005 and (prev_err[1] - ori_norm) < math.radians(0.2):
                stall += 1
                if stall >= 4:
                    break
            else:
                stall = 0
            prev_err = (err_norm, ori_norm)
            scale = min(1.0, step_cap / max(err_norm, 1e-9))
            pos_err = [e * scale for e in pos_err]
            o_scale = min(1.0, ori_cap / max(ori_norm, 1e-9))
            ori_err = [e * o_scale for e in ori_full]

            rot = quat_to_rotmat(pose[3:7])
            jac = offset_point_jacobian(jac_raw, rot, off_local)
            dq = dls_step(jac, pos_err + ori_err, self.ik_damping, [1.0, 1.0, 1.0, ori_weight, ori_weight, ori_weight])
            peak = max(abs(v) for v in dq) or 1.0
            if peak > dq_cap:
                dq = [v * dq_cap / peak for v in dq]

            targets = dict(finger_targets_deg)
            # General L1 per-finger impedance ceiling: once a finger reaches a finite force ceiling
            # (< 50 N), hold its current commanded preload rather than ramping excess flexion into
            # a tapered/rigid surface (prevents wedge-ejection spikes while preserving full holding load).
            if max_force_n < 50.0 and targets:
                cur_ff = _finger_forces(obs, arm)
                for fn, fval in cur_ff.items():
                    if fval >= max_force_n:
                        fjs = _thumb_joints(arm) if fn == "thumb" else _four_finger_joints(arm)[fn]
                        for jn in fjs:
                            if jn in targets and jn in obs.last_commanded_deg:
                                targets[jn] = float(obs.last_commanded_deg[jn])
            limit_hits: list[str] = []
            for jname, delta in zip(arm_joints, dq):
                lo, hi = obs.joint_limits_deg.get(jname, (-360.0, 360.0))
                raw_tgt = obs.joint_pos_deg[jname] + math.degrees(delta)
                clamped_tgt = min(hi, max(lo, raw_tgt))
                if abs(clamped_tgt - raw_tgt) > 0.25 or (clamped_tgt <= lo + 0.5) or (clamped_tgt >= hi - 0.5):
                    limit_hits.append(jname)
                targets[jname] = clamped_tgt
            self.last_joint_limit_hits = limit_hits
            self.client.execute_sdk_frame(
                active_joint_targets_deg=targets,
                finger_max_force_n=force_limits,
                duration_s=self.ik_step_s,
                speed_level=speed,
                check_lift_hold=False,
                hold_duration_s=0.0,
                arm=arm,
            )
            obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
        return obs, err_norm

    # ------------------------------------------------- L1: reorient_held_object
    def reorient_held(
        self,
        obs: HardwareObservation,
        *,
        arm: str,
        base_quat: list[float],
        from_offset: tuple[float, float],
        to_offset: tuple[float, float],
        finger_targets_deg: dict[str, float],
        anchor_w: list[float] | None = None,
        target_anchor_w: list[float] | None = None,
        step_deg: float = 2.0,
        max_force_n: float = 80.0,
        obj_id: str | None = None,
        rest_z_m: float | None = None,
        rest_hz_m: float | None = None,
        cur_tilt_deg: float = 0.0,
        user_dz_m: float = 0.0,
        ws_z_bounds: tuple[float, float] = (0.755, 1.35),
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        """Slow in-hand reorientation of a held object WITHOUT releasing it (generic L1 primitive).

        Interpolates the world-frame wrist offset (pitch, roll) from `from_offset` to `to_offset` in
        sub-steps of at most `step_deg`. When `obj_id` and `rest_z_m` are provided, computes pure
        Euclidean rigid-body tabletop-collision clearance (`r_obj * sin(tilt) + hz_rest * cos(tilt)`)
        and co-interpolates vertical clearance over the first half of rotation so tilted objects
        never strike the tabletop while leveling.
        """
        p0, r0 = float(from_offset[0]), float(from_offset[1])
        p1, r1 = float(to_offset[0]), float(to_offset[1])
        gp = self.grasp_point_w(obs, arm)
        start_anchor = list(anchor_w) if anchor_w is not None else list(gp)
        if target_anchor_w is not None:
            end_anchor = list(target_anchor_w)
        else:
            lift_dz = float(user_dz_m)
            if obj_id and obj_id in obs.scene_objects_w and rest_z_m is not None:
                oi = obs.scene_objects_w[obj_id]
                oc_z = float(oi["center_w"][2])
                r_obj = _object_horiz_radius_m(oi)
                hz_r = float(rest_hz_m) if rest_hz_m is not None else float((oi.get("half_extents_w") or [0.05, 0.05, 0.04])[2])
                tilt_rad = math.radians(min(60.0, max(0.0, float(cur_tilt_deg))))
                min_clear_h = r_obj * math.sin(tilt_rad) + hz_r * math.cos(tilt_rad) + 0.015
                if float(cur_tilt_deg) >= 20.0 and (oc_z - float(rest_z_m)) < min_clear_h:
                    lift_dz = max(lift_dz, min(0.08, min_clear_h - (oc_z - float(rest_z_m))))
                anchor_z = max(ws_z_bounds[0], min(ws_z_bounds[1], start_anchor[2] + lift_dz))
                end_anchor = [start_anchor[0], start_anchor[1], anchor_z]
                # Gentle breakaway lift before pitching if lowest rigid edge sits within 1.5 cm of tabletop
                if (oc_z - float(rest_z_m)) < (r_obj * math.sin(tilt_rad) + 0.015) and end_anchor[2] - start_anchor[2] >= 0.015:
                    pre_z = min(end_anchor[2], start_anchor[2] + 0.015)
                    cur_q = compose_wrist_offset(base_quat, p0, r0)
                    obs, _ = self.ik_move(
                        obs, [start_anchor[0], start_anchor[1], pre_z], finger_targets_deg,
                        arm=arm, max_force_n=max_force_n, speed="slow", max_step_m=0.008,
                        target_quat=cur_q, max_iters=12, ori_tol_deg=3.0, max_ori_step_deg=2.0,
                    )
                    start_anchor = self.grasp_point_w(obs, arm)
            else:
                anchor_z = max(ws_z_bounds[0], min(ws_z_bounds[1], start_anchor[2] + lift_dz))
                end_anchor = [start_anchor[0], start_anchor[1], anchor_z]

        n = max(1, int(math.ceil(max(abs(p1 - p0), abs(r1 - r0)) / max(0.5, float(step_deg)))))
        quat = compose_wrist_offset(base_quat, p0, r0)
        max_ik_err = 0.0
        for k in range(1, n + 1):
            a = k / n
            az = min(1.0, 2.0 * a)
            cur_anchor = [start_anchor[i] + (end_anchor[i] - start_anchor[i]) * az for i in range(3)]
            quat = compose_wrist_offset(base_quat, p0 + (p1 - p0) * a, r0 + (r1 - r0) * a)
            obs, step_err = self.ik_move(
                obs, cur_anchor, finger_targets_deg, arm=arm, max_force_n=max_force_n, speed="slow",
                max_step_m=0.008, target_quat=quat, max_iters=8, ori_weight=0.6,
                ori_tol_deg=1.0, max_ori_step_deg=step_deg,
            )
            max_ik_err = max(max_ik_err, float(step_err))
        return obs, {
            "quat": quat,
            "substeps": n,
            "final_ori_err_deg": round(self.last_ori_err_deg, 2),
            "ik_max_err_cm": round(max_ik_err * 100.0, 2),
        }

    # ------------------------------------------------- L1: release_and_retract
    def release_and_retract(
        self,
        obs: HardwareObservation,
        arm: str = "right",
        *,
        opp_deg: float = 10.0,
        clamp_f: float = 0.25,
        clear_dz_m: float = 0.025,
        pull_dy_m: float = -0.22,
        held_quat: list[float] | None = None,
        ws_y_bounds: tuple[float, float] = (-0.55, 0.55),
        ws_z_bounds: tuple[float, float] = (0.755, 1.35),
    ) -> HardwareObservation:
        """Flat-finger release, small relative vertical clearance, relative straight pull-out, and safe retract (L/R symmetric)."""
        gp = self.grasp_point_w(obs, arm)
        tj = _thumb_joints(arm)
        flat_deg: dict[str, float] = {
            tj[0]: min(15.0, max(5.0, float(opp_deg))),
            tj[1]: 15.0,
            tj[2]: 0.0,
            tj[3]: 0.0,
        }
        for _, joints in _four_finger_joints(arm).items():
            for jn in joints:
                flat_deg[jn] = 0.0
        rel_f = min(0.8, max(0.35, float(clamp_f)))
        obs, released_ok, _ = self._confirmed_open_release(
            obs,
            arm,
            primary_open_deg=flat_deg,
            release_force_n=rel_f,
            primary_duration_s=0.35,
            max_retries=2,
        )
        if not released_ok:
            # Release not yet confirmed by tactile sensors — stop in place instead of yanking the object
            return obs
        dz_safe = max(0.0, min(0.08, float(clear_dz_m)))
        dy_safe = max(-0.45, min(0.0, float(pull_dy_m)))
        z_clear = max(ws_z_bounds[0], min(ws_z_bounds[1], gp[2] + dz_safe))
        pull_y = max(ws_y_bounds[0], min(ws_y_bounds[1], gp[1] + dy_safe))
        if z_clear - gp[2] >= 0.005:
            obs, _ = self.ik_move(
                obs, [gp[0], gp[1], z_clear], flat_deg, arm=arm, speed="normal",
                max_step_m=0.035, max_dq_deg=10.0, max_iters=12, target_quat=held_quat, max_ori_step_deg=4.0,
            )
        if abs(pull_y - gp[1]) >= 0.01:
            obs, _ = self.ik_move(
                obs, [gp[0], pull_y, z_clear], flat_deg, arm=arm, speed="normal",
                max_step_m=0.065, max_dq_deg=14.0, max_iters=18, target_quat=held_quat, max_ori_step_deg=5.0,
            )
        return self.retract_arm(obs, arm, hold_grip=False)

    def ik_move_bimanual(
        self,
        obs: HardwareObservation,
        left_target_w: list[float],
        right_target_w: list[float],
        left_fingers_deg: dict[str, float],
        right_fingers_deg: dict[str, float],
        *,
        max_force_n: float = 15.0,
        speed: str = "slow",
        max_step_m: float = 0.018,
        max_iters: int = 40,
        ori_weight: float = 0.35,
    ) -> tuple[HardwareObservation, float, float]:
        """Synchronized dual-arm DLS-IK: moves left and right palms in lockstep within the same SDK frame."""
        force_limits = {"thumb": max_force_n, **{f: max_force_n for f in FOUR_FINGER_NAMES}}
        l_err = r_err = float("inf")
        for _ in range(max_iters):
            l_gp = self.grasp_point_w(obs, "left")
            r_gp = self.grasp_point_w(obs, "right")
            l_pe = [left_target_w[i] - l_gp[i] for i in range(3)]
            r_pe = [right_target_w[i] - r_gp[i] for i in range(3)]
            l_err = math.sqrt(sum(e * e for e in l_pe))
            r_err = math.sqrt(sum(e * e for e in r_pe))
            if l_err <= self.ik_tol and r_err <= self.ik_tol:
                break

            targets: dict[str, float] = {}
            targets.update(left_fingers_deg)
            targets.update(right_fingers_deg)
            for arm, pe, err in (("left", l_pe, l_err), ("right", r_pe, r_err)):
                pose = obs.left_palm_pose_w if arm == "left" else obs.palm_pose_w
                jac_raw = obs.left_palm_jacobian if arm == "left" else obs.palm_jacobian
                off_local = self.grasp_offset_left if arm == "left" else self.grasp_offset_right
                scale = min(1.0, max_step_m / max(err, 1e-9))
                pe_s = [e * scale for e in pe]
                oe = [max(-0.18, min(0.18, e)) for e in quat_error_axis_angle(self.default_quat(arm), pose[3:7])]
                rot = quat_to_rotmat(pose[3:7])
                jac = offset_point_jacobian(jac_raw, rot, off_local)
                dq = dls_step(jac, pe_s + oe, self.ik_damping, [1.0, 1.0, 1.0, ori_weight, ori_weight, ori_weight])
                peak = max(abs(v) for v in dq) or 1.0
                if peak > self.ik_max_dq:
                    dq = [v * self.ik_max_dq / peak for v in dq]
                for jname, delta in zip(_arm_joints(arm), dq):
                    lo, hi = obs.joint_limits_deg.get(jname, (-360.0, 360.0))
                    targets[jname] = min(hi, max(lo, obs.joint_pos_deg[jname] + math.degrees(delta)))

            self.client.execute_sdk_frame(
                active_joint_targets_deg=targets,
                finger_max_force_n=force_limits,
                duration_s=self.ik_step_s,
                speed_level=speed,
                check_lift_hold=False,
                hold_duration_s=0.0,
                arm="right",
            )
            obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
        return obs, l_err, r_err

    def _clear_reset_corner(
        self,
        obs: HardwareObservation,
        arm: str,
        top_z_m: float,
        open_f: dict[str, float],
    ) -> tuple[HardwareObservation, list[float]]:
        """Symmetric UR5 outer-corner transit when starting far back in the reset corner."""
        gp = self.grasp_point_w(obs, arm)
        if gp[1] > 0.22 and abs(gp[0]) > 0.35:
            pre_x = -0.44 if arm == "left" else 0.44
            pre_yaw = -25.0 if arm == "left" else 25.0
            pre_z = min(1.02, float(top_z_m) + 0.15)
            obs, _ = self.ik_move(
                obs, [pre_x, 0.02, pre_z], open_f, arm=arm, speed="normal",
                max_step_m=0.055, max_dq_deg=12.0, target_quat=yaw_top_down_quat(pre_yaw), max_iters=45,
            )
            gp = self.grasp_point_w(obs, arm)
        return obs, gp

    def retract_arm(
        self, obs: HardwareObservation, arm: str, *, hold_grip: bool = False, settle_s: float = 0.0
    ) -> HardwareObservation:
        """Retract either arm symmetrically high above observed scene objects back to its ready side."""
        fingers = _lock_preload_deg(obs, arm, bump_deg=0.0) if hold_grip else _open_hand_deg(arm)
        gp = self.grasp_point_w(obs, arm)
        side_x = -0.52 if arm == "left" else 0.52
        scene_top = _scene_max_top_z(obs, default_z=0.95)
        safe_z = min(1.16, max(gp[2], scene_top + 0.08))
        wps = ([gp[0], gp[1], safe_z], [side_x, 0.02, safe_z])
        retract_quat = None if hold_grip else yaw_top_down_quat(-25.0 if arm == "left" else 25.0)
        for wp in wps:
            if hold_grip:
                obs, _ = self.ik_move(obs, wp, fingers, arm=arm, speed="normal", target_quat=retract_quat, max_iters=30)
            else:
                obs, _ = self.ik_move(
                    obs, wp, fingers, arm=arm, speed="normal", max_step_m=0.065, max_dq_deg=14.0,
                    target_quat=retract_quat, max_iters=22,
                )
        if float(settle_s) > 0.0:
            self.client.execute_sdk_frame(
                active_joint_targets_deg={},
                finger_max_force_n={"thumb": 0.5, **{f: 0.5 for f in FOUR_FINGER_NAMES}},
                duration_s=min(2.0, float(settle_s)),
                speed_level="slow",
                check_lift_hold=False,
                hold_duration_s=0.0,
                arm=arm,
            )
            obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
        return obs

    # --------------------------------------------------------- L1: open_hinge_door
    def open_hinge_door(
        self,
        obs: HardwareObservation,
        obj_id: str,
        arm: str = "right",
        *,
        hinge_side: str = "left",
        arc_radius_m: float | None = None,
        arc_radius_delta_m: float = 0.0,
        contact_z_offset_m: float = 0.03,
        blade_depth_delta_m: float = 0.0,
        sweep_start_deg: float = 20.0,
        sweep_end_deg: float = 85.0,
        sweep_steps: int = 5,
        target_open_rad: float | None = None,
        thumb_tuck_deg: float = 0.0,
        finger_force_cap_n: float = 15.0,
        joint_name: str = "joint_0",
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        """Open a hinged door (`hinge_side='left'` or `'right'`) by dropping a finger blade behind the top edge and sweeping an arc.

        All geometric parameters are LLM-controlled; early stop reads ONLY the articulation's observable `qpos`.
        """
        ap = obs.scene_objects_w[obj_id]
        cx, cy, cz = ap["center_w"]
        hx, hy, hz = ap["half_extents_w"]
        width_x = 2.0 * float(hx)
        front_y = float(cy) - float(hy)
        s_dir = -1.0 if str(hinge_side).lower() == "right" else 1.0
        hinge_x = (float(cx) + float(hx) - 0.02) if s_dir < 0 else (float(cx) - float(hx) + 0.02)
        hinge_y = front_y + 0.02
        clamped: dict[str, dict[str, Any]] = {}
        base_r = float(arc_radius_m) if arc_radius_m is not None else (0.55 * width_x)
        r_delta = clamp_with_log("arc_radius_delta_m", float(arc_radius_delta_m), -0.08, 0.08, clamped)
        door_r = clamp_with_log("arc_radius_m", base_r + r_delta, 0.08, 0.95 * width_x, clamped)
        z_top = float(cz) + float(hz)
        b_delta = clamp_with_log("blade_depth_delta_m", float(blade_depth_delta_m), -0.04, 0.04, clamped)
        z_hook = z_top + float(contact_z_offset_m) - b_delta
        f_cap = clamp_with_log("finger_force_cap_n", float(finger_force_cap_n), 2.0, 25.0, clamped)

        start_d = clamp_with_log("sweep_start_deg", float(sweep_start_deg), 0.0, 120.0, clamped)
        end_d = clamp_with_log("sweep_end_deg", float(sweep_end_deg), start_d, 120.0, clamped)
        n_steps = max(2, min(8, int(sweep_steps)))
        sweep_angles = [start_d + (end_d - start_d) * i / (n_steps - 1) for i in range(n_steps)]
        stop_rad = float(target_open_rad) if target_open_rad is not None else math.radians(max(15.0, end_d))

        hook_f = _curled_hook_deg(arm)
        hook_f[_thumb_joints(arm)[0]] = clamp_with_log("thumb_tuck_deg", float(thumb_tuck_deg), 0.0, 30.0, clamped)
        ik_max_err = 0.0
        # 1. Transit high above top edge and drop finger blade straight down behind door top edge
        obs, e1 = self.ik_move(obs, [hinge_x + s_dir * door_r, front_y + 0.005, z_top + 0.14], hook_f, arm=arm, speed="normal", max_iters=35, max_force_n=f_cap)
        obs, e2 = self.ik_move(obs, [hinge_x + s_dir * door_r, front_y + 0.005, z_hook], hook_f, arm=arm, speed="slow", max_iters=30, max_force_n=f_cap)
        ik_max_err = max(ik_max_err, float(e1), float(e2))
        # 2. Sweep circular arc outward around hinge, monitoring observable joint angle
        for deg in sweep_angles:
            rad = math.radians(deg)
            wx = hinge_x + s_dir * door_r * math.cos(rad)
            wy = hinge_y - door_r * math.sin(rad)
            obs, e_sw = self.ik_move(obs, [wx, wy, z_hook], hook_f, arm=arm, speed="slow", max_iters=25, max_force_n=f_cap)
            ik_max_err = max(ik_max_err, float(e_sw))
            q_now = _articulation_joint_rad(obs, obj_id, joint_name)
            if q_now is not None and q_now >= stop_rad:
                break
        # 3. Retract straight up clear of the door, then back to ready side
        gp = self.grasp_point_w(obs, arm)
        obs, _ = self.ik_move(obs, [gp[0], gp[1], z_top + 0.14], _open_hand_deg(arm), arm=arm, max_iters=25)
        obs = self.retract_arm(obs, arm, hold_grip=False)
        obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
        q_after = _articulation_joint_rad(obs, obj_id, joint_name)
        res: dict[str, Any] = {
            "arm": arm,
            "hinge_side": hinge_side,
            "arc_radius_cm": round(door_r * 100.0, 1),
            "z_contact_cm": round(z_hook * 100.0, 1),
            "sweep_deg": [round(start_d, 1), round(end_d, 1)],
            "door_joint_rad": round(q_after, 3) if q_after is not None else None,
            "door_angle_deg": round(math.degrees(q_after), 1) if q_after is not None else None,
            "ik_max_err_cm": round(ik_max_err * 100.0, 2),
        }
        if clamped:
            res["clamped_params"] = clamped
        return obs, res

    # -------------------------------------------------------- L1: close_hinge_door
    def close_hinge_door(
        self,
        obs: HardwareObservation,
        obj_id: str,
        arm: str = "left",
        *,
        hinge_side: str = "left",
        push_mode: str = "auto",
        arc_radius_m: float | None = None,
        arc_radius_delta_m: float = 0.0,
        contact_z_offset_m: float = -0.015,
        blade_depth_delta_m: float = 0.0,
        sweep_start_deg: float = 75.0,
        sweep_end_deg: float = 20.0,
        sweep_steps: int = 4,
        target_close_rad: float = 0.15,
        wrist_yaw_deg: float | None = None,
        thumb_tuck_deg: float = 0.0,
        finger_force_cap_n: float = 15.0,
        joint_name: str = "joint_0",
        settle_s: float = 2.0,
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        """Close a hinged door using the LLM-selected arm, `hinge_side`, and `push_mode` (`arc_sweep` | `front_push` | `auto`).

        In `auto` mode, matching-hinge arm sweeps along the hinge arc and opposite arm pushes straight inward (+y).
        No silent cross-arm fallback and zero privileged evaluator checks: returns observable joint angle and IK diagnostics.
        """
        ap = obs.scene_objects_w[obj_id]
        cx, cy, cz = ap["center_w"]
        hx, hy, hz = ap["half_extents_w"]
        width_x = 2.0 * float(hx)
        front_y = float(cy) - float(hy)
        s_dir = -1.0 if str(hinge_side).lower() == "right" else 1.0
        hinge_x = (float(cx) + float(hx) - 0.02) if s_dir < 0 else (float(cx) - float(hx) + 0.02)
        hinge_y = front_y + 0.02
        clamped: dict[str, dict[str, Any]] = {}
        base_r = float(arc_radius_m) if arc_radius_m is not None else (0.55 * width_x)
        r_delta = clamp_with_log("arc_radius_delta_m", float(arc_radius_delta_m), -0.08, 0.08, clamped)
        door_r = clamp_with_log("arc_radius_m", base_r + r_delta, 0.08, 0.95 * width_x, clamped)
        z_top = float(cz) + float(hz)
        b_delta = clamp_with_log("blade_depth_delta_m", float(blade_depth_delta_m), -0.04, 0.04, clamped)
        z_push = z_top + float(contact_z_offset_m) - b_delta
        f_cap = clamp_with_log("finger_force_cap_n", float(finger_force_cap_n), 2.0, 25.0, clamped)

        push_f = _curled_hook_deg(arm)
        push_f[_thumb_joints(arm)[0]] = clamp_with_log("thumb_tuck_deg", float(thumb_tuck_deg), 0.0, 30.0, clamped)
        resolved_mode = str(push_mode).lower()
        if resolved_mode not in ("front_push", "arc_sweep"):
            resolved_mode = "arc_sweep" if arm == str(hinge_side).lower() else "front_push"
        ik_max_err = 0.0

        if resolved_mode == "front_push":
            q_push = yaw_top_down_quat(wrist_yaw_deg) if wrist_yaw_deg is not None else None
            obs, e1 = self.ik_move(
                obs, [hinge_x + s_dir * door_r, front_y - 0.16, z_top + 0.12], push_f,
                arm=arm, speed="normal", target_quat=q_push, max_iters=35, max_force_n=f_cap,
            )
            obs, e2 = self.ik_move(
                obs, [hinge_x + s_dir * door_r, front_y - 0.16, z_push], push_f,
                arm=arm, speed="normal", target_quat=q_push, max_iters=30, max_force_n=f_cap,
            )
            obs, e3 = self.ik_move(
                obs, [hinge_x + s_dir * door_r, front_y + 0.04, z_push], push_f,
                arm=arm, speed="slow", target_quat=q_push, max_iters=35, max_force_n=f_cap,
            )
            ik_max_err = max(ik_max_err, float(e1), float(e2), float(e3))
            obs, _ = self.ik_move(
                obs, [hinge_x + s_dir * door_r, front_y - 0.16, z_top + 0.12], _open_hand_deg(arm),
                arm=arm, target_quat=q_push, max_iters=25,
            )
            obs = self.retract_arm(obs, arm, hold_grip=False)
        else:
            if self.grasp_point_w(obs, arm)[1] > 0.20:
                obs = self.retract_arm(obs, arm, hold_grip=False)
            yaw_default = -35.0 if s_dir > 0 else 35.0
            yaw_l = float(wrist_yaw_deg) if wrist_yaw_deg is not None else yaw_default
            q_close = yaw_top_down_quat(yaw_l)
            start_d = clamp_with_log("sweep_start_deg", float(sweep_start_deg), 5.0, 115.0, clamped)
            end_d = clamp_with_log("sweep_end_deg", float(sweep_end_deg), 0.0, start_d, clamped)
            n_steps = max(2, min(8, int(sweep_steps)))
            sweep_angles = [start_d + (end_d - start_d) * i / (n_steps - 1) for i in range(n_steps)]

            obs, e1 = self.ik_move(
                obs, [hinge_x - s_dir * 0.14, hinge_y - door_r, z_top + 0.14], push_f,
                arm=arm, speed="normal", target_quat=q_close, max_iters=45, max_dq_deg=10.0, max_force_n=f_cap,
            )
            obs, e2 = self.ik_move(
                obs, [hinge_x - s_dir * 0.12, hinge_y - door_r, z_push], push_f,
                arm=arm, speed="slow", target_quat=q_close, max_iters=35, max_dq_deg=10.0, max_force_n=f_cap,
            )
            ik_max_err = max(ik_max_err, float(e1), float(e2))
            for deg in sweep_angles:
                rad = math.radians(deg)
                wx = hinge_x + s_dir * door_r * math.cos(rad)
                wy = hinge_y - door_r * math.sin(rad)
                obs, e_sw = self.ik_move(
                    obs, [wx, wy, z_push], push_f,
                    arm=arm, speed="slow", target_quat=q_close, max_iters=30, max_dq_deg=10.0, max_force_n=f_cap,
                )
                ik_max_err = max(ik_max_err, float(e_sw))
                q_now = _articulation_joint_rad(obs, obj_id, joint_name)
                if q_now is not None and q_now <= float(target_close_rad):
                    break
            gp = self.grasp_point_w(obs, arm)
            obs, _ = self.ik_move(
                obs, [gp[0], gp[1], z_top + 0.14], _open_hand_deg(arm),
                arm=arm, target_quat=q_close, max_iters=25, max_dq_deg=12.0,
            )
            obs = self.retract_arm(obs, arm, hold_grip=False)

        if float(settle_s) > 0.0:
            self.client.execute_sdk_frame(
                active_joint_targets_deg={},
                finger_max_force_n={"thumb": 0.5, **{f: 0.5 for f in FOUR_FINGER_NAMES}},
                duration_s=min(2.5, float(settle_s)),
                speed_level="slow",
                check_lift_hold=False,
                hold_duration_s=0.0,
                arm=arm,
            )
        obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
        q_after = _articulation_joint_rad(obs, obj_id, joint_name)
        res: dict[str, Any] = {
            "arm": arm,
            "hinge_side": hinge_side,
            "push_mode": resolved_mode,
            "arc_radius_cm": round(door_r * 100.0, 1),
            "z_contact_cm": round(z_push * 100.0, 1),
            "door_joint_rad": round(q_after, 3) if q_after is not None else None,
            "door_angle_deg": round(math.degrees(q_after), 1) if q_after is not None else None,
            "ik_max_err_cm": round(ik_max_err * 100.0, 2),
        }
        if clamped:
            res["clamped_params"] = clamped
        return obs, res

    # -------------------------------------------------------- L1: pregrasp_hover
    def pregrasp_hover(
        self,
        obs: HardwareObservation,
        obj_id: str,
        *,
        arm: str = "right",
        affordance: str = "top_center",
        initial_yaw_deg: float | None = None,
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        """Active eye-in-hand pre-grasp visual inspection (100% generic, task-agnostic).

        Moves the open hand cleanly above `obj_id` so the wrist camera looks directly down onto
        the object, its rim, and any nearby/contained obstacles BEFORE Thumb <-> Four-Finger
        negotiation chooses grasp geometry and per-finger contact forces.
        """
        if obj_id not in obs.scene_objects_w:
            return obs, {"skipped": True, "reason": "object_not_found"}
        info = obs.scene_objects_w[obj_id]
        cx, cy, cz = (float(v) for v in info["center_w"])
        hx, hy, hz = (float(v) for v in (info.get("half_extents_w") or [0.05, 0.05, 0.04]))
        top = cz + hz
        r_true = _object_horiz_radius_m(info)

        if affordance == "near_rim":
            hover_yaw = 0.0
            hx_h = cx
            hy_h = cy - 0.65 * r_true
        elif affordance == "near_right_rim":
            hover_yaw = max(-45.0, min(45.0, float(initial_yaw_deg) if initial_yaw_deg is not None else 25.0))
            ang = math.radians(hover_yaw)
            hx_h = cx + 0.65 * r_true * math.sin(ang)
            hy_h = cy - 0.65 * r_true * math.cos(ang)
        else:
            raw_y = float(initial_yaw_deg) if initial_yaw_deg is not None else 0.0
            hover_yaw = max(-45.0, min(15.0, raw_y)) if arm == "left" else max(-15.0, min(45.0, raw_y))
            hx_h = cx
            hy_h = cy

        hover_z = min(1.14, top + 0.14)
        hover_quat = yaw_top_down_quat(hover_yaw) if abs(hover_yaw) >= 1e-3 else self.default_quat(arm)
        open_f = _open_hand_deg(arm, opp_deg=35.0)
        obs, gp = self._clear_reset_corner(obs, arm, top, open_f)

        d_xy = math.hypot(hx_h - gp[0], hy_h - gp[1])
        if d_xy > 0.15:
            transit_z = min(1.16, max(gp[2], hover_z, _scene_max_top_z(obs, default_z=0.95) + 0.05))
            if gp[2] < transit_z - 0.02:
                obs, _ = self.ik_move(
                    obs, [gp[0], gp[1], transit_z], open_f, arm=arm, speed="normal",
                    max_step_m=0.055, max_dq_deg=12.0, max_iters=25,
                )
            obs, _ = self.ik_move(
                obs, [hx_h, hy_h, transit_z], open_f, arm=arm, speed="normal",
                max_step_m=0.055, max_dq_deg=12.0, target_quat=hover_quat, max_iters=45,
            )
        elif gp[2] < hover_z - 0.02:
            obs, _ = self.ik_move(
                obs, [gp[0], gp[1], hover_z], open_f, arm=arm, speed="normal",
                max_step_m=0.04, max_dq_deg=10.0, target_quat=hover_quat, max_iters=25,
            )

        obs, hover_err = self.ik_move(
            obs, [hx_h, hy_h, hover_z], open_f, arm=arm, speed="normal",
            max_step_m=0.035, max_dq_deg=10.0, target_quat=hover_quat, max_iters=30,
        )
        # Capture fresh eye-in-hand wrist image + target-centered external zoom right above `obj_id`
        obs = HardwareObservation.from_wire(
            self.client.get_observation(include_cameras=True, focus_point_w=[cx, cy, cz])
        )
        return obs, {
            "hover_target_cm": [round(hx_h * 100.0, 1), round(hy_h * 100.0, 1), round(hover_z * 100.0, 1)],
            "hover_err_cm": round(hover_err * 100.0, 2),
            "hover_yaw_deg": round(hover_yaw, 1),
        }

    # ---------------------------------------- L1: soft_close_and_probe & lift
    def _compute_grasp_pose(
        self,
        obs: HardwareObservation,
        obj_id: str,
        *,
        arm: str,
        affordance: str,
        is_thin: bool,
        inward: float,
        depth_m: float,
        grasp_depth_explicit: bool,
        lat_m: float,
        rim_angle_deg: float | None,
        w_pitch: float,
        w_roll: float,
        attempt: int = 0,
        clamped_log: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Pure geometric target pose calculation for rim, low-elongated, or upright top-down grasps."""
        info = obs.scene_objects_w[obj_id]
        cx, cy, cz = info["center_w"]
        hx, hy, hz = info["half_extents_w"]
        top = cz + hz

        def _yaw_quat(yaw_deg: float) -> list[float]:
            if abs(yaw_deg) < 1e-3:
                return self.default_quat(arm)
            return yaw_top_down_quat(yaw_deg)

        r_true = _object_horiz_radius_m(info)
        q_obj = info.get("root_quat_wxyz")
        rot_obj = quat_to_rotmat(q_obj) if (q_obj and len(q_obj) == 4) else None

        base_quat = self.default_quat(arm)
        used_rim_angle: float | None = None
        z_rim = top
        fan_near = (0.0, 18.0, -18.0)
        fan_side = (24.0, 32.0, 15.0)
        if affordance in ("near_rim", "near_right_rim"):
            fan = fan_near if affordance == "near_rim" else fan_side
            if rim_angle_deg is not None and attempt == 0:
                rlo, rhi = L1_LIMITS.rim_yaw_deg
                ang_deg = clamp_with_log("rim_angle_deg", float(rim_angle_deg), rlo, rhi, clamped_log)
            else:
                ang_deg = fan[attempt % 3]
            used_rim_angle = ang_deg
            ang = math.radians(ang_deg)
            r_eff = max(0.04, r_true + 0.010 - inward)
            ax = cx + r_eff * math.sin(ang) + lat_m
            ay = cy - r_eff * math.cos(ang)
            if rot_obj is not None:
                nx, ny, nz = rot_obj[0][2], rot_obj[1][2], rot_obj[2][2]
                sin_tilt = math.hypot(nx, ny)
                if nz >= 0.35 and sin_tilt >= 0.05:
                    ux, uy = math.sin(ang), -math.cos(ang)
                    vz_raw = -(ux * nx + uy * ny) / nz
                    v_norm = math.sqrt(1.0 + vz_raw * vz_raw)
                    vx, vy, vz = ux / v_norm, uy / v_norm, vz_raw / v_norm
                    ax = cx + r_eff * vx + lat_m
                    ay = cy + r_eff * vy
                    z_rim_center = top - r_true * sin_tilt
                    z_rim = max(cz - 0.02, min(top, z_rim_center + r_true * vz))
            grasp_z = z_rim - depth_m
            base_quat = _yaw_quat(ang_deg)
        elif is_thin:
            ylo, yhi = L1_LIMITS.top_center_yaw_deg(arm)
            if rim_angle_deg is not None:
                yaw_deg = clamp_with_log("rim_angle_deg", float(rim_angle_deg), ylo, yhi, clamped_log)
            else:
                yaw_deg = 0.0
            used_rim_angle = yaw_deg
            base_quat = _yaw_quat(yaw_deg)
            yaw_rad = math.radians(yaw_deg)
            c_off = self.pinch_center_offset_m
            ax = cx + lat_m + math.sin(yaw_rad) * c_off
            ay = cy + inward - math.cos(yaw_rad) * c_off
            grasp_z = cz + 0.002 - (depth_m - 0.018)
        else:
            if rim_angle_deg is not None:
                ylo, yhi = L1_LIMITS.top_center_yaw_deg(arm)
                yaw_deg = clamp_with_log("rim_angle_deg", float(rim_angle_deg), ylo, yhi, clamped_log)
                used_rim_angle = yaw_deg
                base_quat = _yaw_quat(yaw_deg)
            ax = cx + lat_m
            ay = cy + inward
            eff_depth = depth_m if grasp_depth_explicit else 0.028
            grasp_z = max(cz + 0.005, top - eff_depth)

        grasp_quat = compose_wrist_offset(base_quat, w_pitch, w_roll)
        return {
            "ax": ax,
            "ay": ay,
            "grasp_z": grasp_z,
            "z_rim": z_rim,
            "top": top,
            "cz": cz,
            "base_quat": base_quat,
            "grasp_quat": grasp_quat,
            "used_rim_angle": used_rim_angle,
        }

    def soft_close_and_probe(
        self,
        obs: HardwareObservation,
        obj_id: str,
        *,
        arm: str = "right",
        affordance: str = "top_center",
        thumb_opposition_deg: float = 44.0,
        finger_roles: dict[str, str] | None = None,
        clamp_force_n: float = 2.2,
        radial_inward_m: float = 0.0,
        grasp_depth_m: float | None = None,
        lateral_shift_m: float = 0.0,
        rim_angle_deg: float | None = None,
        wrist_pitch_deg: float = 0.0,
        wrist_roll_deg: float = 0.0,
        thin_object: bool | None = None,
        finger_clamp_forces_n: dict[str, float] | None = None,
        finger_spread_deg: float = 0.0,
        probe_force_scale: float = 1.0,
        probe_closure_s: float = 0.85,
        include_cameras: bool = False,
        attempt: int = 0,
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        """Universal L1 pre-lift tactile handshake: descend -> soft tactile closure -> STOP BEFORE LIFT.

        Builds real 3-vs-12 phalange contact without blind lifting so Thumb & Four-Finger Agents can
        verify contact beliefs, detect unilateral push / edge-wedge spikes / pre-lift tipping, and
        either fast-path lift, reclamp, reposition, or veto cleanly before lifting.
        """
        info = obs.scene_objects_w[obj_id]
        hx, hy, hz = info["half_extents_w"]
        is_thin = bool(thin_object) if thin_object is not None else (
            affordance == "top_center" and hz < 0.035 and max(hx, hy) > 1.3 * max(hz, 1e-4)
        )
        lim = L1_LIMITS
        clamped: dict[str, dict[str, Any]] = {}
        opp = clamp_with_log("thumb_opposition_deg", float(thumb_opposition_deg), 15.0, lim.thumb_opp_deg[1], clamped)
        clamp_f = clamp_with_log("clamp_force_n", float(clamp_force_n), lim.grasp_min_clamp_n, lim.clamp_force_n[1], clamped)
        roles = dict(finger_roles) if finger_roles else {
            "index": "primary_oppose", "middle": "primary_oppose",
            "ring": "cradle_support", "little": "cradle_support",
        }
        inward = clamp_with_log(
            "radial_inward_cm", float(radial_inward_m) * 100.0, lim.radial_inward_cm[0], lim.radial_inward_cm[1], clamped
        ) / 100.0
        d_lo, d_hi = lim.grasp_depth_cm_upright if (not is_thin and affordance == "top_center") else lim.grasp_depth_cm_rim_or_low
        depth_m = (
            clamp_with_log("grasp_depth_cm", float(grasp_depth_m) * 100.0, d_lo, d_hi, clamped) / 100.0
            if grasp_depth_m is not None
            else 0.018
        )
        lat_m = clamp_with_log(
            "lateral_shift_cm", float(lateral_shift_m) * 100.0, lim.lateral_shift_cm[0], lim.lateral_shift_cm[1], clamped
        ) / 100.0
        w_pitch = clamp_with_log("wrist_pitch_deg", float(wrist_pitch_deg), lim.wrist_pitch_deg[0], lim.wrist_pitch_deg[1], clamped)
        w_roll = clamp_with_log("wrist_roll_deg", float(wrist_roll_deg), lim.wrist_roll_deg[0], lim.wrist_roll_deg[1], clamped)

        obs_pre_descent = obs
        pose = self._compute_grasp_pose(
            obs, obj_id, arm=arm, affordance=affordance, is_thin=is_thin,
            inward=inward, depth_m=depth_m, grasp_depth_explicit=(grasp_depth_m is not None),
            lat_m=lat_m, rim_angle_deg=rim_angle_deg, w_pitch=w_pitch, w_roll=w_roll,
            attempt=attempt, clamped_log=clamped,
        )
        ax, ay, grasp_z = pose["ax"], pose["ay"], pose["grasp_z"]
        z_rim, top, cz = pose["z_rim"], pose["top"], pose["cz"]
        base_quat, grasp_quat = pose["base_quat"], pose["grasp_quat"]
        used_rim_angle = pose["used_rim_angle"]

        open_f = _open_hand_deg(arm, opp_deg=opp, spread_deg=finger_spread_deg, clamped_log=clamped)
        obs, gp = self._clear_reset_corner(obs, arm, top, open_f)
        ik_max_err = 0.0
        hi_z = min(max(gp[2], top + 0.13), top + 0.16) if gp[2] > top + 0.20 else max(gp[2], top + 0.14)
        if gp[2] < hi_z - 0.02:
            obs, e_up = self.ik_move(
                obs, [gp[0], gp[1], hi_z], open_f, arm=arm, speed="normal",
                max_iters=30, max_dq_deg=10.0,
            )
            ik_max_err = max(ik_max_err, float(e_up))
        for wp in ([ax, ay, hi_z], [ax, ay, z_rim + 0.055]):
            obs, e_ap = self.ik_move(
                obs, wp, open_f, arm=arm, speed="normal", target_quat=grasp_quat,
                max_iters=45, max_dq_deg=10.0,
            )
            ik_max_err = max(ik_max_err, float(e_ap))
        obs, desc_err = self.ik_move(
            obs, [ax, ay, grasp_z], open_f, arm=arm, speed="slow", target_quat=grasp_quat, max_iters=30,
        )
        ik_max_err = max(ik_max_err, float(desc_err))

        # Gentle tactile probe closure (stops before locking preload or lifting!)
        scale = max(0.55, min(1.0, float(probe_force_scale)))
        probe_clamp = round(max(1.1, min(clamp_f, clamp_f * scale)), 2)
        probe_per_finger: dict[str, float] | None = None
        if finger_clamp_forces_n:
            probe_per_finger = {
                k: round(max(0.25, min(float(v), float(v) * scale)), 2)
                for k, v in finger_clamp_forces_n.items()
            }
        reply = self.client.execute_tactile_grasp(
            thumb_opposition_deg=opp,
            finger_roles=roles,
            contact_force_n=0.35,
            clamp_force_n=probe_clamp,
            max_seek_s=1.8,
            closure_s=float(probe_closure_s),
            arm=arm,
            finger_clamp_forces_n=probe_per_finger,
            finger_spread_deg=finger_spread_deg,
        )
        obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=include_cameras))
        used_params = {
            "thumb_opposition_deg": round(opp, 1),
            "clamp_force_n": round(clamp_f, 2),
            "grasp_depth_cm": round(depth_m * 100.0, 2),
            "radial_inward_cm": round(inward * 100.0, 2),
            "lateral_shift_cm": round(lat_m * 100.0, 2),
            "rim_angle_deg": used_rim_angle,
            "wrist_pitch_deg": round(w_pitch, 1),
            "wrist_roll_deg": round(w_roll, 1),
            "finger_spread_deg": round(float(finger_spread_deg), 1),
            "finger_roles": roles,
            "per_finger_clamp_n": dict(finger_clamp_forces_n) if finger_clamp_forces_n else None,
        }
        probe_report = _measure_prelift_probe_report(
            obs_pre_descent,
            obs,
            obj_id,
            arm,
            affordance=affordance,
            desc_err_m=desc_err,
            used_params=used_params,
        )
        probe_state: dict[str, Any] = {
            "obj_id": obj_id,
            "arm": arm,
            "affordance": affordance,
            "is_thin": is_thin,
            "cz_before": cz,
            "top_before": top,
            "open_f": open_f,
            "base_quat": base_quat,
            "grasp_quat": grasp_quat,
            "wrist_offset_deg": [w_pitch, w_roll],
            "used_rim_angle": used_rim_angle,
            "desc_err": desc_err,
            "ik_max_err": ik_max_err,
            "clamped_params": clamped,
            "grasp_reply": reply,
            "opp": opp,
            "clamp_f": clamp_f,
            "roles": roles,
            "finger_clamp_forces_n": dict(finger_clamp_forces_n) if finger_clamp_forces_n else None,
            "finger_spread_deg": float(finger_spread_deg),
            "probe_report": probe_report,
        }
        return obs, probe_state

    def abort_probed_grasp(
        self,
        obs: HardwareObservation,
        probe_state: dict[str, Any],
        *,
        clear_dz_m: float = 0.11,
    ) -> HardwareObservation:
        """Gently release a probed grasp in-place, confirm contact cleared, and ONLY THEN rise straight up.

        Unified release state machine: if tactile release is NOT confirmed, the arm does NOT rise (rising
        would drag/topple a still-engaged object). The hand stays open in place and
        `self.last_abort_info["release_confirmed"] = False` is reported so callers mark the contact unresolved.
        """
        arm = str(probe_state["arm"])
        open_f = dict(probe_state["open_f"])
        grasp_quat = probe_state["grasp_quat"]
        obs, released_ok, rel_diag = self._confirmed_open_release(
            obs,
            arm,
            primary_open_deg=open_f,
            release_force_n=0.5,
            primary_duration_s=0.35,
            max_retries=2,
        )
        self.last_abort_info = {
            "release_confirmed": bool(released_ok),
            "rose_clear": False,
            "release_diag": dict(rel_diag),
        }
        if not released_ok:
            return obs
        gp = self.grasp_point_w(obs, arm)
        top_before = float(probe_state.get("top_before", gp[2]))
        target_z = max(gp[2] + float(clear_dz_m), top_before + 0.08)
        obs, _ = self.ik_move(
            obs, [gp[0], gp[1], target_z], open_f, arm=arm, speed="normal",
            target_quat=grasp_quat, max_iters=30, max_dq_deg=10.0,
        )
        self.last_abort_info["rose_clear"] = True
        return obs

    def complete_probed_lift(
        self,
        obs: HardwareObservation,
        probe_state: dict[str, Any],
        *,
        lift_dz: float = 0.16,
        preload_bump_deg: float | None = None,
        reclamp: bool = False,
        thumb_opposition_deg: float | None = None,
        clamp_force_n: float | None = None,
        finger_roles: dict[str, str] | None = None,
        finger_clamp_forces_n: dict[str, float] | None = None,
        finger_spread_deg: float | None = None,
        wrist_pitch_deg: float | None = None,
        wrist_roll_deg: float | None = None,
        verify_after_reclamp: bool = False,
        thumb_belief: dict[str, Any] | None = None,
        ff_belief: dict[str, Any] | None = None,
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        """Optionally apply in-contact reclamp (with optional contact verification), lock preload, and lift."""
        obj_id = str(probe_state["obj_id"])
        arm = str(probe_state["arm"])
        affordance = str(probe_state["affordance"])
        is_thin = bool(probe_state["is_thin"])
        cz = float(probe_state["cz_before"])
        base_quat = probe_state["base_quat"]
        lim = L1_LIMITS
        clamped: dict[str, dict[str, Any]] = dict(probe_state.get("clamped_params") or {})
        w_pitch = (
            float(probe_state["wrist_offset_deg"][0])
            if wrist_pitch_deg is None
            else clamp_with_log("wrist_pitch_deg", float(wrist_pitch_deg), lim.wrist_pitch_deg[0], lim.wrist_pitch_deg[1], clamped)
        )
        w_roll = (
            float(probe_state["wrist_offset_deg"][1])
            if wrist_roll_deg is None
            else clamp_with_log("wrist_roll_deg", float(wrist_roll_deg), lim.wrist_roll_deg[0], lim.wrist_roll_deg[1], clamped)
        )
        grasp_quat = compose_wrist_offset(base_quat, w_pitch, w_roll)
        reply = probe_state["grasp_reply"]

        reclamp_meta: dict[str, Any] = {}
        if reclamp:
            obs_pre_reclamp = obs
            opp = clamp_with_log(
                "thumb_opposition_deg",
                float(thumb_opposition_deg if thumb_opposition_deg is not None else probe_state["opp"]),
                15.0,
                lim.thumb_opp_deg[1],
                clamped,
            )
            clamp_f = clamp_with_log(
                "clamp_force_n",
                float(clamp_force_n if clamp_force_n is not None else probe_state["clamp_f"]),
                lim.grasp_min_clamp_n,
                lim.clamp_force_n[1],
                clamped,
            )
            roles = dict(finger_roles) if finger_roles else dict(probe_state["roles"])
            per_f = finger_clamp_forces_n if finger_clamp_forces_n is not None else probe_state.get("finger_clamp_forces_n")
            spr = clamp_with_log(
                "finger_spread_deg",
                float(finger_spread_deg if finger_spread_deg is not None else probe_state.get("finger_spread_deg", 0.0)),
                lim.finger_spread_deg[0],
                lim.finger_spread_deg[1],
                clamped,
            )
            reply = self.client.execute_tactile_grasp(
                thumb_opposition_deg=opp,
                finger_roles=roles,
                contact_force_n=0.35,
                clamp_force_n=clamp_f,
                max_seek_s=1.0,
                closure_s=0.45,
                arm=arm,
                finger_clamp_forces_n=per_f,
                finger_spread_deg=spr,
            )
            obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
            if verify_after_reclamp:
                reclamp_rep = _measure_prelift_probe_report(
                    obs_pre_reclamp,
                    obs,
                    obj_id,
                    arm,
                    affordance=affordance,
                    desc_err_m=float(probe_state.get("desc_err", 0.0)),
                    used_params=dict((probe_state.get("probe_report") or {}).get("used_params") or {}),
                )
                reclamp_ok, reclamp_viols, _, _ = evaluate_contact_belief_violations(
                    reclamp_rep,
                    thumb_belief=thumb_belief,
                    ff_belief=ff_belief,
                    target_thumb_clamp_n=clamp_f,
                    target_ff_clamps_n=per_f,
                    target_roles=roles,
                )
                reclamp_meta = {
                    "reclamp_probe_report": reclamp_rep,
                    "reclamp_contact_verified": bool(reclamp_ok),
                    "reclamp_violations": list(reclamp_viols),
                }
                if not reclamp_ok:
                    obs = self.abort_probed_grasp(obs, probe_state)
                    reclamp_meta["abort_release_diag"] = dict(self.last_release_info)
                    reclamp_meta["abort_release_confirmed"] = bool(self.last_abort_info.get("release_confirmed", False))
                    obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
                    abort_out: dict[str, Any] = {
                        "grasp_reply": reply,
                        "forces_at_closure": reclamp_rep["forces_at_probe"],
                        "forces_after_lift": _finger_forces(obs, arm),
                        "grasp_quat": grasp_quat,
                        "base_quat": base_quat,
                        "wrist_offset_deg": [w_pitch, w_roll],
                        "rim_angle_deg": probe_state.get("used_rim_angle"),
                        "full_contact": False,
                        "engaged_opposing_fingers": 0,
                        "z_lifted_cm": 0.0,
                        "ik_desc_err_cm": round(float(probe_state.get("desc_err", 0.0)) * 100.0, 2),
                        "ik_max_err_cm": round(float(probe_state.get("ik_max_err", probe_state.get("desc_err", 0.0))) * 100.0, 2),
                        "aborted_before_lift": True,
                        "aborted_after_reclamp": True,
                        **reclamp_meta,
                    }
                    if clamped:
                        abort_out["clamped_params"] = clamped
                    return obs, abort_out

        last_closure_forces = {k: round(v, 2) for k, v in _finger_forces(obs, arm).items()}
        default_bump = 20.0 if (is_thin or affordance in ("near_rim", "near_right_rim")) else 16.0
        bump = (
            clamp_with_log("preload_bump_deg", float(preload_bump_deg), lim.preload_bump_deg[0], lim.preload_bump_deg[1], clamped)
            if preload_bump_deg is not None
            else default_bump
        )
        grip_f = _lock_preload_deg(obs, arm, bump_deg=bump)
        gp2 = self.grasp_point_w(obs, arm)
        ik_max_err = float(probe_state.get("ik_max_err", probe_state.get("desc_err", 0.0)))
        if affordance in ("near_rim", "near_right_rim"):
            obs, e_l1 = self.ik_move(
                obs, [gp2[0], gp2[1], gp2[2] + min(0.035, lift_dz)], grip_f,
                arm=arm, max_force_n=80.0, speed="slow", max_step_m=0.008, target_quat=grasp_quat, max_iters=20,
            )
            ik_max_err = max(ik_max_err, float(e_l1))
        obs, e_l2 = self.ik_move(
            obs, [gp2[0], gp2[1], gp2[2] + lift_dz], grip_f,
            arm=arm, max_force_n=80.0, speed="slow", max_step_m=0.014, target_quat=grasp_quat, max_iters=45,
        )
        ik_max_err = max(ik_max_err, float(e_l2))
        f_after = _finger_forces(obs, arm)
        opp_sum = sum(f_after[f] for f in FOUR_FINGER_NAMES)
        engaged_opp_count = sum(1 for f in FOUR_FINGER_NAMES if f_after[f] >= 0.30)
        z_lifted = obs.scene_objects_w[obj_id]["center_w"][2] - cz
        full_contact = False
        if is_thin:
            full_contact = f_after["thumb"] >= 0.35 and engaged_opp_count >= 2 and opp_sum >= 0.60 and z_lifted >= 0.05
        elif affordance in ("near_rim", "near_right_rim"):
            full_contact = f_after["thumb"] >= 0.50 and engaged_opp_count >= 2 and opp_sum >= 1.00 and z_lifted >= 0.020
        else:
            full_contact = (
                f_after["thumb"] >= 0.35
                and (engaged_opp_count >= 2 or (engaged_opp_count >= 1 and opp_sum >= 1.5))
                and z_lifted >= 0.04
            )
        obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
        out: dict[str, Any] = {
            "grasp_reply": reply,
            "forces_at_closure": last_closure_forces,
            "forces_after_lift": _finger_forces(obs, arm),
            "grasp_quat": grasp_quat,
            "base_quat": base_quat,
            "wrist_offset_deg": [w_pitch, w_roll],
            "rim_angle_deg": probe_state.get("used_rim_angle"),
            "full_contact": full_contact,
            "engaged_opposing_fingers": engaged_opp_count,
            "z_lifted_cm": round(z_lifted * 100.0, 1),
            "ik_desc_err_cm": round(float(probe_state.get("desc_err", 0.0)) * 100.0, 2),
            "ik_max_err_cm": round(ik_max_err * 100.0, 2),
        }
        if clamped:
            out["clamped_params"] = clamped
        if reclamp_meta:
            out.update(reclamp_meta)
        return obs, out

    # ----------------------------------------------------------- L1: grasp_object
    def grasp_object(
        self,
        obs: HardwareObservation,
        obj_id: str,
        *,
        arm: str = "right",
        affordance: str = "top_center",
        lift_dz: float = 0.16,
        thumb_opposition_deg: float | None = None,
        finger_roles: dict[str, str] | None = None,
        clamp_force_n: float | None = None,
        radial_inward_m: float = 0.0,
        grasp_depth_m: float | None = None,
        lateral_shift_m: float = 0.0,
        preload_bump_deg: float | None = None,
        max_attempts: int = 1,
        rim_angle_deg: float | None = None,
        wrist_pitch_deg: float = 0.0,
        wrist_roll_deg: float = 0.0,
        thin_object: bool | None = None,
        finger_clamp_forces_n: dict[str, float] | None = None,
        finger_spread_deg: float = 0.0,
        pre_lift_callback: Callable[[HardwareObservation, dict[str, Any]], dict[str, Any]] | None = None,
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        """Approach -> descend -> 100Hz tactile full-5-finger grasp -> optional pre-lift tactile handshake -> smooth lift.

        Unified single execution path (`soft_close_and_probe` + `complete_probed_lift`) for BOTH probed
        and direct grasps so pose math, bounds clamping, and IK telemetry can never diverge.
        """
        info0 = obs.scene_objects_w[obj_id]
        hx0, hy0, hz0 = info0["half_extents_w"]
        is_thin0 = bool(thin_object) if thin_object is not None else (
            affordance == "top_center" and hz0 < 0.035 and max(hx0, hy0) > 1.3 * max(hz0, 1e-4)
        )
        opp0 = float(thumb_opposition_deg) if thumb_opposition_deg is not None else (42.0 if is_thin0 else 44.0)
        clamp0 = (
            float(clamp_force_n)
            if clamp_force_n is not None
            else (3.2 if (is_thin0 or affordance in ("near_rim", "near_right_rim")) else 2.4)
        )

        if pre_lift_callback is not None:
            obs, pstate = self.soft_close_and_probe(
                obs,
                obj_id,
                arm=arm,
                affordance=affordance,
                thumb_opposition_deg=opp0,
                finger_roles=finger_roles,
                clamp_force_n=clamp0,
                radial_inward_m=radial_inward_m,
                grasp_depth_m=grasp_depth_m,
                lateral_shift_m=lateral_shift_m,
                rim_angle_deg=rim_angle_deg,
                wrist_pitch_deg=wrist_pitch_deg,
                wrist_roll_deg=wrist_roll_deg,
                thin_object=thin_object,
                finger_clamp_forces_n=finger_clamp_forces_n,
                finger_spread_deg=finger_spread_deg,
                include_cameras=False,
            )
            decision = pre_lift_callback(obs, pstate) or {"verdict": "fast_path_lift"}
            verdict = str(decision.get("verdict") or "fast_path_lift")
            rev = decision.get("revised_params") if isinstance(decision.get("revised_params"), dict) else {}
            cb_beliefs = decision.get("contact_beliefs") if isinstance(decision.get("contact_beliefs"), dict) else {}
            cb_thumb_belief = cb_beliefs.get("thumb") if isinstance(cb_beliefs.get("thumb"), dict) else None
            cb_ff_belief = cb_beliefs.get("four_fingers") if isinstance(cb_beliefs.get("four_fingers"), dict) else None
            probe_meta: dict[str, Any] = {
                "triggered": True,
                "verdict": verdict,
                "fast_path": bool(decision.get("fast_path", verdict == "fast_path_lift")),
                "violations": list(decision.get("violations") or []),
                "veto_by": decision.get("veto_by", "none"),
                "probe_report": pstate["probe_report"],
                "revised_params": rev,
                "retried": False,
                "rescue_success": False,
            }

            if verdict == "abort_before_lift":
                obs = self.abort_probed_grasp(obs, pstate)
                probe_meta["abort_release_diag"] = dict(self.last_release_info)
                probe_meta["abort_release_confirmed"] = bool(self.last_abort_info.get("release_confirmed", False))
                obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
                abort_out: dict[str, Any] = {
                    "grasp_reply": pstate["grasp_reply"],
                    "forces_at_closure": pstate["probe_report"]["forces_at_probe"],
                    "forces_after_lift": _finger_forces(obs, arm),
                    "grasp_quat": pstate["grasp_quat"],
                    "base_quat": pstate["base_quat"],
                    "wrist_offset_deg": pstate["wrist_offset_deg"],
                    "rim_angle_deg": pstate["used_rim_angle"],
                    "full_contact": False,
                    "engaged_opposing_fingers": 0,
                    "z_lifted_cm": 0.0,
                    "ik_desc_err_cm": round(float(pstate["desc_err"]) * 100.0, 2),
                    "ik_max_err_cm": round(float(pstate.get("ik_max_err", pstate["desc_err"])) * 100.0, 2),
                    "aborted_before_lift": True,
                    "probe_summary": probe_meta,
                }
                if pstate.get("clamped_params"):
                    abort_out["clamped_params"] = pstate["clamped_params"]
                return obs, abort_out

            if verdict == "reposition_and_retry":
                probe_meta["retried"] = True
                obs = self.abort_probed_grasp(obs, pstate)
                if not bool(self.last_abort_info.get("release_confirmed", False)):
                    # Release NOT confirmed: never re-descend for a retry while the object may still be engaged.
                    probe_meta["retried"] = False
                    probe_meta["retry_skipped_release_unconfirmed"] = True
                    probe_meta["abort_release_diag"] = dict(self.last_release_info)
                    probe_meta["abort_release_confirmed"] = False
                    obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
                    unconf_out: dict[str, Any] = {
                        "grasp_reply": pstate["grasp_reply"],
                        "forces_at_closure": pstate["probe_report"]["forces_at_probe"],
                        "forces_after_lift": _finger_forces(obs, arm),
                        "grasp_quat": pstate["grasp_quat"],
                        "base_quat": pstate["base_quat"],
                        "wrist_offset_deg": pstate["wrist_offset_deg"],
                        "rim_angle_deg": pstate["used_rim_angle"],
                        "full_contact": False,
                        "engaged_opposing_fingers": 0,
                        "z_lifted_cm": 0.0,
                        "ik_desc_err_cm": round(float(pstate["desc_err"]) * 100.0, 2),
                        "ik_max_err_cm": round(float(pstate.get("ik_max_err", pstate["desc_err"])) * 100.0, 2),
                        "aborted_before_lift": True,
                        "abort_release_confirmed": False,
                        "probe_summary": probe_meta,
                    }
                    if pstate.get("clamped_params"):
                        unconf_out["clamped_params"] = pstate["clamped_params"]
                    return obs, unconf_out
                new_opp = float(rev["thumb_opposition_deg"]) if rev.get("thumb_opposition_deg") is not None else opp0
                new_clamp = float(rev["clamp_force_n"]) if rev.get("clamp_force_n") is not None else clamp0
                new_roles = rev.get("finger_roles") if isinstance(rev.get("finger_roles"), dict) else finger_roles
                new_per_f = rev.get("per_finger_clamp_n") if isinstance(rev.get("per_finger_clamp_n"), dict) else finger_clamp_forces_n
                new_spr = float(rev["finger_spread_deg"]) if rev.get("finger_spread_deg") is not None else finger_spread_deg
                new_inward = float(rev["radial_inward_cm"]) / 100.0 if rev.get("radial_inward_cm") is not None else radial_inward_m
                new_depth = float(rev["grasp_depth_cm"]) / 100.0 if rev.get("grasp_depth_cm") is not None else grasp_depth_m
                new_lat = float(rev["lateral_shift_cm"]) / 100.0 if rev.get("lateral_shift_cm") is not None else lateral_shift_m
                new_rim = float(rev["rim_angle_deg"]) if rev.get("rim_angle_deg") is not None else rim_angle_deg
                new_pitch = float(rev["wrist_pitch_deg"]) if rev.get("wrist_pitch_deg") is not None else wrist_pitch_deg
                new_roll = float(rev["wrist_roll_deg"]) if rev.get("wrist_roll_deg") is not None else wrist_roll_deg
                new_bump = float(rev["preload_bump_deg"]) if rev.get("preload_bump_deg") is not None else preload_bump_deg
                obs, pstate2 = self.soft_close_and_probe(
                    obs,
                    obj_id,
                    arm=arm,
                    affordance=affordance,
                    thumb_opposition_deg=new_opp,
                    finger_roles=new_roles,
                    clamp_force_n=new_clamp,
                    radial_inward_m=new_inward,
                    grasp_depth_m=new_depth,
                    lateral_shift_m=new_lat,
                    rim_angle_deg=new_rim,
                    wrist_pitch_deg=new_pitch,
                    wrist_roll_deg=new_roll,
                    thin_object=thin_object,
                    finger_clamp_forces_n=new_per_f,
                    finger_spread_deg=new_spr,
                    probe_force_scale=1.0,
                    probe_closure_s=0.85,
                    include_cameras=False,
                )
                retry_ok, retry_violations, _, _ = evaluate_contact_belief_violations(
                    pstate2["probe_report"],
                    thumb_belief=cb_thumb_belief,
                    ff_belief=cb_ff_belief,
                    target_thumb_clamp_n=new_clamp,
                    target_ff_clamps_n=new_per_f,
                    target_roles=new_roles,
                )
                probe_meta["retry_probe_report"] = pstate2["probe_report"]
                probe_meta["retry_contact_verified"] = bool(retry_ok)
                probe_meta["retry_violations"] = list(retry_violations)
                if not retry_ok:
                    obs = self.abort_probed_grasp(obs, pstate2)
                    probe_meta["aborted_after_retry"] = True
                    probe_meta["abort_release_diag"] = dict(self.last_release_info)
                    probe_meta["abort_release_confirmed"] = bool(self.last_abort_info.get("release_confirmed", False))
                    probe_meta["rescue_success"] = False
                    obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
                    retry_abort_out: dict[str, Any] = {
                        "grasp_reply": pstate2["grasp_reply"],
                        "forces_at_closure": pstate2["probe_report"]["forces_at_probe"],
                        "forces_after_lift": _finger_forces(obs, arm),
                        "grasp_quat": pstate2["grasp_quat"],
                        "base_quat": pstate2["base_quat"],
                        "wrist_offset_deg": pstate2["wrist_offset_deg"],
                        "rim_angle_deg": pstate2["used_rim_angle"],
                        "full_contact": False,
                        "engaged_opposing_fingers": 0,
                        "z_lifted_cm": 0.0,
                        "ik_desc_err_cm": round(float(pstate2["desc_err"]) * 100.0, 2),
                        "ik_max_err_cm": round(float(pstate2.get("ik_max_err", pstate2["desc_err"])) * 100.0, 2),
                        "aborted_before_lift": True,
                        "aborted_after_retry": True,
                        "probe_summary": probe_meta,
                    }
                    if pstate2.get("clamped_params"):
                        retry_abort_out["clamped_params"] = pstate2["clamped_params"]
                    return obs, retry_abort_out

                obs, out = self.complete_probed_lift(
                    obs, pstate2, lift_dz=lift_dz, preload_bump_deg=new_bump, reclamp=False,
                )
                probe_meta["rescue_success"] = bool(out.get("full_contact", False))
                out["probe_summary"] = probe_meta
                return obs, out

            if verdict == "reclamp_and_lift":
                obs, out = self.complete_probed_lift(
                    obs,
                    pstate,
                    lift_dz=lift_dz,
                    preload_bump_deg=rev.get("preload_bump_deg", preload_bump_deg),
                    reclamp=True,
                    thumb_opposition_deg=rev.get("thumb_opposition_deg"),
                    clamp_force_n=rev.get("clamp_force_n"),
                    finger_roles=rev.get("finger_roles"),
                    finger_clamp_forces_n=rev.get("per_finger_clamp_n"),
                    finger_spread_deg=rev.get("finger_spread_deg"),
                    wrist_pitch_deg=rev.get("wrist_pitch_deg"),
                    wrist_roll_deg=rev.get("wrist_roll_deg"),
                    verify_after_reclamp=True,
                    thumb_belief=cb_thumb_belief,
                    ff_belief=cb_ff_belief,
                )
                if "reclamp_contact_verified" in out:
                    probe_meta["reclamp_contact_verified"] = bool(out["reclamp_contact_verified"])
                if out.get("reclamp_violations"):
                    probe_meta["reclamp_violations"] = list(out["reclamp_violations"])
                if out.get("aborted_after_reclamp"):
                    probe_meta["aborted_after_reclamp"] = True
                probe_meta["rescue_success"] = bool(out.get("full_contact", False))
                out["probe_summary"] = probe_meta
                return obs, out

            # Default: fast_path_lift (zero extra sim closure, zero extra LLM calls!)
            obs, out = self.complete_probed_lift(
                obs, pstate, lift_dz=lift_dz, preload_bump_deg=preload_bump_deg, reclamp=False,
            )
            out["probe_summary"] = probe_meta
            return obs, out

        # Direct grasp path (no pre-lift callback): reuses the EXACT same `soft_close_and_probe` + `complete_probed_lift`!
        n_attempts = max(1, int(max_attempts))
        out: dict[str, Any] = {}
        for attempt in range(n_attempts):
            obs, pstate = self.soft_close_and_probe(
                obs,
                obj_id,
                arm=arm,
                affordance=affordance,
                thumb_opposition_deg=opp0,
                finger_roles=finger_roles,
                clamp_force_n=clamp0,
                radial_inward_m=radial_inward_m,
                grasp_depth_m=grasp_depth_m,
                lateral_shift_m=lateral_shift_m,
                rim_angle_deg=rim_angle_deg,
                wrist_pitch_deg=wrist_pitch_deg,
                wrist_roll_deg=wrist_roll_deg,
                thin_object=thin_object,
                finger_clamp_forces_n=finger_clamp_forces_n,
                finger_spread_deg=finger_spread_deg,
                probe_force_scale=1.0,
                probe_closure_s=0.95,
                include_cameras=False,
                attempt=attempt,
            )
            obs, out = self.complete_probed_lift(
                obs, pstate, lift_dz=lift_dz, preload_bump_deg=preload_bump_deg, reclamp=False,
            )
            if out.get("full_contact"):
                break
            if attempt < n_attempts - 1:
                self.client.execute_sdk_frame(
                    active_joint_targets_deg=pstate["open_f"],
                    finger_max_force_n={"thumb": 0.25, **{f: 0.25 for f in FOUR_FINGER_NAMES}},
                    duration_s=0.35, speed_level="slow", check_lift_hold=False, hold_duration_s=0.0, arm=arm,
                )
                obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
        return obs, out

    # ---------------------------------------------------- L1: transport_and_place
    def transport_and_place(
        self,
        obs: HardwareObservation,
        waypoints_w: list[list[float]],
        *,
        arm: str = "right",
        release: bool = True,
        retract_back_dy: float = 0.0,
        retract_up_dz: float = 0.12,
        bump_deg: float = 0.0,
        target_quat: list[float] | None = None,
        max_release_xy_err_m: float = L1_LIMITS.place_release_max_xy_err_m,
    ) -> tuple[HardwareObservation, dict[str, Any]]:
        """Carry a held object along waypoints with locked preload, verify IK reachability, then gently release.

        Universal safety guard: if `release=True` but final horizontal IK error exceeds `max_release_xy_err_m`,
        aborts release (keeps the object safely held instead of dropping it off-target) and returns rich
        kinematic diagnostics (`released=False, ik_unreachable=True, final_xy_err_cm, actual_hand_xy_cm`).
        """
        grip_f = _lock_preload_deg(obs, arm, bump_deg=bump_deg)
        wp_errors_cm: list[float] = []
        joint_limit_hits: list[str] = []
        final_err_m = 0.0
        for wp in waypoints_w:
            obs, err_m = self.ik_move(
                obs, wp, grip_f, arm=arm, max_force_n=80.0, speed="slow", max_step_m=0.014,
                target_quat=target_quat, max_iters=70,
            )
            final_err_m = float(err_m)
            wp_errors_cm.append(round(final_err_m * 100.0, 2))
            for jh in self.last_joint_limit_hits:
                if jh not in joint_limit_hits:
                    joint_limit_hits.append(jh)

        gp_final = self.grasp_point_w(obs, arm)
        final_wp = waypoints_w[-1] if waypoints_w else list(gp_final)
        final_xy_err_m = math.hypot(float(final_wp[0]) - gp_final[0], float(final_wp[1]) - gp_final[1])
        final_ori_err_deg = round(float(self.last_ori_err_deg), 2) if not math.isnan(self.last_ori_err_deg) else 0.0
        ik_max_err_cm = max(wp_errors_cm) if wp_errors_cm else 0.0

        released = False
        release_stuck = False
        release_diag: dict[str, Any] = {}
        ik_unreachable = False
        abort_reason = ""
        if release:
            if final_xy_err_m > float(max_release_xy_err_m):
                # Universal pre-release IK guard: keep object safely held & lift back to safe hover height!
                ik_unreachable = True
                abort_reason = (
                    f"final_xy_err={final_xy_err_m * 100.0:.1f}cm > {float(max_release_xy_err_m) * 100.0:.1f}cm "
                    f"(target_hand_xy=({final_wp[0] * 100.0:+.1f}, {final_wp[1] * 100.0:+.1f})cm vs "
                    f"actual_hand_xy=({gp_final[0] * 100.0:+.1f}, {gp_final[1] * 100.0:+.1f})cm)"
                )
                safe_hover_z = max(gp_final[2], float(waypoints_w[0][2]) if waypoints_w else gp_final[2])
                if safe_hover_z > gp_final[2] + 0.015:
                    obs, _ = self.ik_move(
                        obs, [gp_final[0], gp_final[1], safe_hover_z], grip_f, arm=arm, max_force_n=80.0,
                        speed="slow", max_step_m=0.018, target_quat=target_quat, max_iters=35,
                    )
            else:
                open_f = _open_hand_deg(arm, opp_deg=15.0)
                obs, released, release_diag = self._confirmed_open_release(
                    obs,
                    arm,
                    primary_open_deg=open_f,
                    release_force_n=0.5,
                    primary_duration_s=0.5,
                    max_retries=2,
                )
                if released:
                    gp = self.grasp_point_w(obs, arm)
                    retract_f = open_f if release_diag.get("release_attempts", 1) <= 1 else _flat_open_hand_deg(arm, opp_deg=5.0)
                    if abs(retract_back_dy) > 1e-4:
                        obs, _ = self.ik_move(
                            obs, [gp[0], gp[1] + retract_back_dy, gp[2]], retract_f, arm=arm,
                            speed="normal", target_quat=target_quat, max_iters=30,
                        )
                        gp = self.grasp_point_w(obs, arm)
                    if retract_up_dz > 1e-4:
                        obs, _ = self.ik_move(
                            obs, [gp[0], gp[1], gp[2] + retract_up_dz], retract_f, arm=arm,
                            speed="normal", max_step_m=0.055, max_dq_deg=14.0, target_quat=target_quat, max_iters=25,
                        )
                else:
                    release_stuck = True
                    abort_reason = (
                        f"release_unconfirmed(residual_force_sum={release_diag.get('residual_force_sum_n')}N, "
                        f"forces={release_diag.get('residual_forces_n')})"
                    )
        obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
        tp_info: dict[str, Any] = {
            "released": released,
            "release_stuck": release_stuck,
            "ik_unreachable": ik_unreachable,
            "ik_max_err_cm": round(ik_max_err_cm, 2),
            "final_ik_err_cm": round(final_err_m * 100.0, 2),
            "final_xy_err_cm": round(final_xy_err_m * 100.0, 2),
            "final_ori_err_deg": final_ori_err_deg,
            "waypoint_errors_cm": wp_errors_cm,
            "actual_hand_xy_cm": [round(gp_final[0] * 100.0, 1), round(gp_final[1] * 100.0, 1)],
        }
        if release_diag:
            tp_info["release_diag"] = release_diag
        if joint_limit_hits:
            tp_info["joint_limit_near"] = joint_limit_hits
        if abort_reason:
            tp_info["abort_reason"] = abort_reason
        self.last_transport_info = tp_info
        return obs, tp_info
