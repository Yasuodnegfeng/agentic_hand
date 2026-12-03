"""Layer 4b: Harness — hardware driver layer (no hidden gestures!).

Responsibilities:
  1. Resolve the Planner's semantic palm action into a 6D palm target using the
     object localizer bbox + robot kinematics, and solve arm+wrist (8 DOF) with
     closed-loop damped-least-squares IK on the controller's palm Jacobian.
  2. Pack the 20 finger targets exactly as written by the two agents, plus
     per-finger firmware force limits, into a hardware SDK frame.
  3. Stream frames to the hardware endpoint and return its execution receipt.
"""

from __future__ import annotations

import math
from typing import Any

from .kinematics import (
    dls_step,
    offset_point_jacobian,
    quat_error_axis_angle,
    quat_to_rotmat,
    rotmat_to_quat,
)
from .protocol import HardwareRPCClient
from .sdk_spec import (
    FOUR_FINGER_JOINTS,
    RIGHT_ARM_WRIST_JOINTS,
    ExecutionReceipt,
    FourFingersSDKCommand,
    HardwareObservation,
    PlannerDispatch,
    ThumbSDKCommand,
)

PALM_DELTAS_M = {
    "lower_1_5cm": (0.0, 0.0, -0.015),
    "lower_3cm": (0.0, 0.0, -0.03),
    "shift_left_1cm": (-0.01, 0.0, 0.0),
    "shift_right_1cm": (0.01, 0.0, 0.0),
    "shift_forward_1cm": (0.0, 0.01, 0.0),
    "shift_backward_1cm": (0.0, -0.01, 0.0),
}


class Harness:
    def __init__(self, client: HardwareRPCClient, harness_cfg: dict[str, Any], hand_cfg: dict[str, Any]) -> None:
        self.client = client
        self.cfg = harness_cfg
        self.chunk_s = float(harness_cfg.get("chunk_duration_s", 0.35))
        self.lift_dz = float(harness_cfg.get("lift_delta_z_m", 0.12))
        self.hold_s = float(harness_cfg.get("hold_duration_s", 5.0))
        self.ik_iters = int(harness_cfg.get("ik_max_iters", 40))
        self.ik_damping = float(harness_cfg.get("ik_damping", 0.005))
        self.ik_tol = float(harness_cfg.get("ik_pos_tol_m", 0.008))
        self.ik_step_s = float(harness_cfg.get("ik_step_duration_s", 0.12))
        self.ik_max_dq = math.radians(float(harness_cfg.get("ik_max_joint_step_deg", 5.0)))
        self.pregrasp_clear = float(harness_cfg.get("default_pregrasp_clearance_m", 0.055))
        self.transit_clear = float(harness_cfg.get("transit_clearance_m", 0.15))
        self.grasp_offset_local = [float(v) for v in hand_cfg.get("palm_grasp_offset_m", [0.0, -0.04, 0.0])]
        orient = hand_cfg.get("palm_orientation_matrix")
        self.palm_target_quat = rotmat_to_quat(orient) if orient else None
        self.palm_goal_w: list[float] | None = None

    # ------------------------------------------------------------------ geometry
    def grasp_point_w(self, obs: HardwareObservation) -> list[float]:
        rot = quat_to_rotmat(obs.palm_pose_w[3:7])
        off = [sum(rot[i][j] * self.grasp_offset_local[j] for j in range(3)) for i in range(3)]
        return [obs.palm_pose_w[i] + off[i] for i in range(3)]

    def resolve_palm_target(self, obs: HardwareObservation, plan: PlannerDispatch) -> list[float] | None:
        """Return the palm grasp-point target in world frame, or None for 'stay'."""
        action = plan.palm_action
        current = self.grasp_point_w(obs)
        if action == "stay":
            return None
        if action == "lift_target":
            dz = self.lift_dz if plan.affordance_target == "top_center" else max(self.lift_dz, 0.20)
            return [current[0], current[1], current[2] + dz]
        if action in PALM_DELTAS_M:
            d = PALM_DELTAS_M[action]
            base = self.palm_goal_w or current
            return [base[0] + d[0], base[1] + d[1], base[2] + d[2]]

        bbox = obs.detected_object_bbox_w or {}
        center = bbox.get("center_w")
        half = bbox.get("half_extents_w")
        if not center or not half:
            return None
        cx, cy, cz = (float(v) for v in center)
        hx, hy, hz = (float(v) for v in half)
        top = cz + hz
        anchor = {
            "top_center": (cx, cy),
            "near_rim": (cx - 0.005, cy - hy - 0.012),
            "front_rim": (cx, cy + hy + 0.012),
            "left_rim": (cx - hx, cy),
            "right_rim": (cx + hx, cy),
            "side_handle": (cx + hx, cy),
        }.get(plan.affordance_target, (cx, cy))
        if action == "to_affordance_pregrasp":
            return [anchor[0], anchor[1], top + self.pregrasp_clear]
        if action == "to_affordance_grasp":
            if plan.affordance_target == "top_center":
                return [anchor[0], anchor[1], max(cz + 0.015, top - 0.032)]
            return [anchor[0], anchor[1], top - 0.016]
        return None

    # ------------------------------------------------------------------ execution
    def execute(
        self,
        obs: HardwareObservation,
        plan: PlannerDispatch,
        thumb: ThumbSDKCommand,
        fingers: FourFingersSDKCommand,
        finger_targets_deg: dict[str, float],
        palm_target_w: list[float] | None,
    ) -> tuple[ExecutionReceipt, HardwareObservation]:
        force_limits = {"thumb": float(thumb.max_force_n)}
        force_limits.update({f: float(v) for f, v in fingers.max_force_n.items()})
        speed = "normal" if "normal" in (thumb.speed_level, fingers.speed_level) else "slow"
        ik_note = ""

        if palm_target_w is not None:
            self.palm_goal_w = list(palm_target_w)
            waypoints = [palm_target_w]
            if plan.palm_action == "to_affordance_pregrasp":
                here = self.grasp_point_w(obs)
                hi_z = max(here[2], palm_target_w[2] + self.transit_clear - self.pregrasp_clear)
                waypoints = [[here[0], here[1], hi_z], [palm_target_w[0], palm_target_w[1], hi_z], palm_target_w]
            is_lift_move = plan.palm_action == "lift_target" or plan.stage == "lift_and_hold"
            for wp in waypoints:
                obs, err, receipt = self._ik_track(
                    obs, wp, finger_targets_deg, force_limits, speed, abort_on_new_contact=not is_lift_move
                )
                if receipt is not None and (
                    receipt.stop_reason == "slip_warning"
                    or (not is_lift_move and receipt.stop_reason == "new_contact")
                ):
                    receipt.ik_note = f"移动中途中断(剩余误差{err * 100:.1f}cm)"
                    return receipt, obs
                ik_note = "收敛" if err <= self.ik_tol else f"未完全收敛(误差{err * 100:.1f}cm)"

        frame_targets = dict(finger_targets_deg)
        frame_targets.update(self._arm_hold_targets(obs))
        is_lift = plan.palm_action == "lift_target" or plan.stage == "lift_and_hold"
        reply = self.client.execute_sdk_frame(
            active_joint_targets_deg=frame_targets,
            finger_max_force_n=force_limits,
            duration_s=self.hold_s + 0.5 if is_lift else self.chunk_s,
            speed_level=speed,
            check_lift_hold=is_lift,
            hold_duration_s=self.hold_s,
        )
        receipt = ExecutionReceipt.from_wire(reply)
        receipt.ik_note = ik_note
        return receipt, HardwareObservation.from_wire(self.client.get_observation())

    def _arm_hold_targets(self, obs: HardwareObservation) -> dict[str, float]:
        return {j: obs.joint_pos_deg[j] for j in RIGHT_ARM_WRIST_JOINTS if j in obs.joint_pos_deg}

    def _ik_track(
        self,
        obs: HardwareObservation,
        target_w: list[float],
        finger_targets_deg: dict[str, float],
        force_limits: dict[str, float],
        speed: str,
        *,
        abort_on_new_contact: bool = True,
    ) -> tuple[HardwareObservation, float, ExecutionReceipt | None]:
        """Closed-loop DLS IK: one small joint step per short hardware frame."""
        err_norm = float("inf")
        receipt: ExecutionReceipt | None = None
        for _ in range(self.ik_iters):
            if not obs.palm_jacobian:
                raise RuntimeError("Hardware endpoint did not provide the palm Jacobian for IK.")
            gp = self.grasp_point_w(obs)
            pos_err = [target_w[i] - gp[i] for i in range(3)]
            err_norm = math.sqrt(sum(e * e for e in pos_err))
            if err_norm <= self.ik_tol:
                break
            max_step = 0.015 if speed == "slow" else 0.03
            scale = min(1.0, max_step / max(err_norm, 1e-9))  # smooth lift when slow, 3 cm/step otherwise
            pos_err = [e * scale for e in pos_err]
            q_target = self.palm_target_quat or obs.palm_pose_w[3:7]
            ori_err = quat_error_axis_angle(q_target, obs.palm_pose_w[3:7])
            ori_err = [max(-0.15, min(0.15, e)) for e in ori_err]

            rot = quat_to_rotmat(obs.palm_pose_w[3:7])
            jac = offset_point_jacobian(obs.palm_jacobian, rot, self.grasp_offset_local)
            dq = dls_step(jac, pos_err + ori_err, self.ik_damping, [1.0, 1.0, 1.0, 0.35, 0.35, 0.35])
            peak = max(abs(v) for v in dq) or 1.0
            if peak > self.ik_max_dq:
                dq = [v * self.ik_max_dq / peak for v in dq]

            targets = dict(finger_targets_deg)
            for jname, delta in zip(RIGHT_ARM_WRIST_JOINTS, dq):
                lo, hi = obs.joint_limits_deg.get(jname, (-360.0, 360.0))
                targets[jname] = min(hi, max(lo, obs.joint_pos_deg[jname] + math.degrees(delta)))
            reply = self.client.execute_sdk_frame(
                active_joint_targets_deg=targets,
                finger_max_force_n=force_limits,
                duration_s=self.ik_step_s,
                speed_level=speed,
                check_lift_hold=False,
                hold_duration_s=self.hold_s,
            )
            receipt = ExecutionReceipt.from_wire(reply)
            obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=False))
            if receipt.stop_reason == "slip_warning" or (abort_on_new_contact and receipt.stop_reason == "new_contact"):
                obs = HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))
                return obs, err_norm, receipt
        return obs, err_norm, receipt


def merge_finger_targets(thumb: ThumbSDKCommand, fingers: FourFingersSDKCommand) -> dict[str, float]:
    targets = thumb.joint_dict_deg()
    for finger, joints in FOUR_FINGER_JOINTS.items():
        for j in joints:
            targets[j] = float(fingers.joint_targets_deg[finger][j])
    return targets
