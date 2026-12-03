"""Executable L1 Tactile Closed-Loop Control Primitives (Voyager-style Skill Layer).

Each L1 primitive is a reusable, parameterized, tactile closed-loop motor controller
with zero object-specific hardcoded grasp poses:
  * approach      : move palm to affordance pre-grasp + open/preshape fingers by role
  * grasp         : descend to grasp height + 100Hz tactile anti-push wrap & bilateral force closure
  * lift          : maintain bilateral preload + vertical DLS-IK lift & 5s hold verification
  * place_release : lower to support surface + controlled force bleed & finger opening
"""

from __future__ import annotations

from typing import Any

from .harness import Harness
from .perception import finger_total_forces
from .protocol import HardwareRPCClient
from .sdk_spec import (
    FOUR_FINGER_JOINTS,
    FOUR_FINGER_NAMES,
    ExecutionReceipt,
    FourFingersSDKCommand,
    HardwareObservation,
    PlannerDispatch,
    ThumbSDKCommand,
)


class PrimitiveLibrary:
    """Executes L1 primitive skills parameterized by Planner + Thumb/4F negotiation."""

    def __init__(self, client: HardwareRPCClient, harness: Harness, contact_thr: float = 0.02) -> None:
        self.client = client
        self.harness = harness
        self.contact_thr = float(contact_thr)

    def execute(
        self,
        obs: HardwareObservation,
        plan: PlannerDispatch,
        thumb: ThumbSDKCommand,
        fingers: FourFingersSDKCommand,
        palm_target_w: list[float] | None,
    ) -> tuple[ExecutionReceipt, HardwareObservation]:
        prim = (plan.primitive_skill or "").strip().lower()
        if prim == "approach" or plan.stage in ("approach_pregrasp", "recover"):
            return self.approach(obs, plan, thumb, fingers, palm_target_w)
        if prim == "lift" or plan.stage == "lift_and_hold" or plan.palm_action == "lift_target":
            return self.lift(obs, plan, thumb, fingers)
        if prim == "place_release":
            return self.place_release(obs, plan, thumb, fingers)
        return self.grasp(obs, plan, thumb, fingers, palm_target_w)

    # ------------------------------------------------------------------ L1: approach
    def approach(
        self,
        obs: HardwareObservation,
        plan: PlannerDispatch,
        thumb: ThumbSDKCommand,
        fingers: FourFingersSDKCommand,
        palm_target_w: list[float] | None,
    ) -> tuple[ExecutionReceipt, HardwareObservation]:
        """Move palm to affordance pre-grasp while opening/preshaping fingers by role."""
        target = palm_target_w
        if target is None:
            pre_plan = PlannerDispatch(
                stage="approach_pregrasp",
                affordance_target=plan.affordance_target,
                palm_action="to_affordance_pregrasp",
                active_skill=plan.active_skill,
                thumb_brief=plan.thumb_brief,
                fingers_brief=plan.fingers_brief,
            )
            target = self.harness.resolve_palm_target(obs, pre_plan)

        opp_deg = max(15.0, min(55.0, float(thumb.THJ5_deg or 35.0)))
        preshape_deg: dict[str, float] = {
            "THJ5": opp_deg,
            "THJ4": 32.0,
            "THJ2": 6.0,
            "THJ1": 5.0,
        }
        for f in FOUR_FINGER_NAMES:
            role = fingers.roles.get(f, "primary_oppose")
            j4, j3, j2, j1 = FOUR_FINGER_JOINTS[f]
            if role == "retract_avoid":
                preshape_deg.update({j4: 0.0, j3: 78.0, j2: 78.0, j1: 68.0})
            else:
                preshape_deg.update({j4: 0.0, j3: 15.0, j2: 10.0, j1: 5.0})

        return self.harness.execute(obs, plan, thumb, fingers, preshape_deg, target)

    # ------------------------------------------------------------------ L1: grasp
    def grasp(
        self,
        obs: HardwareObservation,
        plan: PlannerDispatch,
        thumb: ThumbSDKCommand,
        fingers: FourFingersSDKCommand,
        palm_target_w: list[float] | None,
    ) -> tuple[ExecutionReceipt, HardwareObservation]:
        """Descend to grasp height (if needed), then run 100Hz tactile anti-push wrap & closure."""
        # 1. Resolve palm target (default to affordance grasp height if still high & uncontacted)
        totals = finger_total_forces(obs)
        any_contact = any(v >= self.contact_thr for v in totals.values())
        target = palm_target_w
        if target is None and not any_contact and plan.palm_action != "stay":
            grasp_plan = PlannerDispatch(
                stage="seek_contact",
                affordance_target=plan.affordance_target,
                palm_action="to_affordance_grasp",
                active_skill=plan.active_skill,
                thumb_brief=plan.thumb_brief,
                fingers_brief=plan.fingers_brief,
            )
            target = self.harness.resolve_palm_target(obs, grasp_plan)

        opp_deg = max(20.0, min(58.0, float(thumb.THJ5_deg or 42.0)))
        ik_note = ""
        if target is not None:
            # Keep fingers gently open/current during descent so they clear the object top
            hold_fingers = {
                j: obs.joint_pos_deg.get(j, 0.0)
                for j in ("THJ5", "THJ4", "THJ2", "THJ1")
            }
            hold_fingers["THJ5"] = opp_deg
            for f in FOUR_FINGER_NAMES:
                for j in FOUR_FINGER_JOINTS[f]:
                    hold_fingers[j] = obs.joint_pos_deg.get(j, 0.0)
            force_limits = {"thumb": 0.35, **{f: 0.35 for f in FOUR_FINGER_NAMES}}
            obs, err, ik_receipt = self.harness._ik_track(
                obs,
                target,
                hold_fingers,
                force_limits,
                "normal",
                abort_on_new_contact=(plan.affordance_target == "top_center"),
            )
            ik_note = "收敛" if err <= self.harness.ik_tol else f"到达(误差{err * 100:.1f}cm)"

        # 2. Run 100Hz hardware tactile closed-loop wrap + bilateral force closure
        contact_force = max(0.15, min(0.5, float(thumb.max_force_n or 0.3)))
        clamp_force = max(2.2, min(3.2, max(
            float(thumb.max_force_n or 2.2),
            *(float(v) for v in fingers.max_force_n.values()),
            2.2,
        )))
        reply = self.client.execute_tactile_grasp(
            thumb_opposition_deg=opp_deg,
            finger_roles=dict(fingers.roles),
            contact_force_n=contact_force,
            clamp_force_n=clamp_force,
            max_seek_s=2.0,
            closure_s=0.85,
        )
        receipt = ExecutionReceipt.from_wire(reply)
        receipt.ik_note = ik_note
        return receipt, HardwareObservation.from_wire(self.client.get_observation(include_cameras=True))

    # ------------------------------------------------------------------ L1: lift
    def lift(
        self,
        obs: HardwareObservation,
        plan: PlannerDispatch,
        thumb: ThumbSDKCommand,
        fingers: FourFingersSDKCommand,
    ) -> tuple[ExecutionReceipt, HardwareObservation]:
        """Maintain bilateral grip preload, lift vertically by lift_dz, and hold for hold_s."""
        totals = finger_total_forces(obs)
        # Preserve current finger preload + strong inward pinch margin (keep THJ5 swivel & J4 abduction fixed!)
        grip_targets: dict[str, float] = {}
        for j in ("THJ5", "THJ4", "THJ2", "THJ1"):
            cur = float(obs.last_commanded_deg.get(j, obs.joint_pos_deg.get(j, 0.0)))
            lo, hi = obs.joint_limits_deg.get(j, (-60.0, 90.0))
            bump = 16.0 if j in ("THJ4", "THJ2", "THJ1") else 0.0
            grip_targets[j] = min(hi, max(lo, cur + bump))
        for f in FOUR_FINGER_NAMES:
            active_f = fingers.roles.get(f, "primary_oppose") != "retract_avoid"
            for j in FOUR_FINGER_JOINTS[f]:
                cur = float(obs.last_commanded_deg.get(j, obs.joint_pos_deg.get(j, 0.0)))
                lo, hi = obs.joint_limits_deg.get(j, (-20.0, 90.0))
                bump = 16.0 if (active_f and j[-1] in ("3", "2", "1")) else 0.0
                grip_targets[j] = min(hi, max(lo, cur + bump))

        # Ensure high hold force caps during lift so firmware never bleeds preload under gravity/torque
        lift_thumb = ThumbSDKCommand(
            role="firm_clamp",
            THJ5_deg=grip_targets["THJ5"],
            THJ4_deg=grip_targets["THJ4"],
            THJ2_deg=grip_targets["THJ2"],
            THJ1_deg=grip_targets["THJ1"],
            max_force_n=max(15.0, float(thumb.max_force_n or 15.0)),
            speed_level="slow",
        )
        lift_fingers = FourFingersSDKCommand(
            roles=dict(fingers.roles),
            joint_targets_deg={
                f: {j: grip_targets[j] for j in FOUR_FINGER_JOINTS[f]} for f in FOUR_FINGER_NAMES
            },
            max_force_n={f: max(15.0, float(fingers.max_force_n.get(f, 15.0))) for f in FOUR_FINGER_NAMES},
            speed_level="slow",
        )
        lift_plan = PlannerDispatch(
            stage="lift_and_hold",
            affordance_target=plan.affordance_target,
            palm_action="lift_target",
            active_skill=plan.active_skill,
            thumb_brief=plan.thumb_brief,
            fingers_brief=plan.fingers_brief,
            task_skill=plan.task_skill,
            general_skill=plan.general_skill,
            primitive_skill="lift",
        )
        palm_target = self.harness.resolve_palm_target(obs, lift_plan)
        return self.harness.execute(obs, lift_plan, lift_thumb, lift_fingers, grip_targets, palm_target)

    # ------------------------------------------------------------------ L1: place_release
    def place_release(
        self,
        obs: HardwareObservation,
        plan: PlannerDispatch,
        thumb: ThumbSDKCommand,
        fingers: FourFingersSDKCommand,
    ) -> tuple[ExecutionReceipt, HardwareObservation]:
        """Lower gently and open all five fingers with low force cap."""
        open_deg: dict[str, float] = {"THJ5": 15.0, "THJ4": 15.0, "THJ2": 0.0, "THJ1": 0.0}
        for f in FOUR_FINGER_NAMES:
            for j in FOUR_FINGER_JOINTS[f]:
                open_deg[j] = 0.0 if j.endswith("4") else 5.0
        rel_thumb = ThumbSDKCommand(
            role="open_release", THJ5_deg=15.0, THJ4_deg=15.0, THJ2_deg=0.0, THJ1_deg=0.0,
            max_force_n=0.2, speed_level="slow",
        )
        rel_fingers = FourFingersSDKCommand(
            roles={f: "retract_avoid" for f in FOUR_FINGER_NAMES},
            joint_targets_deg={f: {j: open_deg[j] for j in FOUR_FINGER_JOINTS[f]} for f in FOUR_FINGER_NAMES},
            max_force_n={f: 0.2 for f in FOUR_FINGER_NAMES},
            speed_level="slow",
        )
        palm_target = self.harness.resolve_palm_target(obs, plan)
        return self.harness.execute(obs, plan, rel_thumb, rel_fingers, open_deg, palm_target)
