"""Layer 4a: Verify — deterministic hardware-safety & coordination gate.

Runs BEFORE anything reaches the hardware. Errors bounce the round back to the
agents with a concrete reason; warnings are auto-corrected (clamped) and logged.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .perception import finger_total_forces
from .sdk_spec import (
    FOUR_FINGER_JOINTS,
    FOUR_FINGER_NAMES,
    SHADOW_RIGHT_JOINT_SPECS,
    THUMB_JOINTS,
    FourFingersSDKCommand,
    HardwareObservation,
    PlannerDispatch,
    ThumbSDKCommand,
)

FLEX_JOINTS_THUMB = ("THJ5", "THJ4", "THJ2", "THJ1")


@dataclass
class VerifyReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    clamped_targets_deg: dict[str, float] = field(default_factory=dict)

    def feedback_text(self) -> str:
        return "；".join(self.errors)

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "errors": self.errors, "warnings": self.warnings}


class Verifier:
    def __init__(self, cfg: dict[str, Any]) -> None:
        self.max_step_deg = float(cfg.get("max_joint_step_deg", 35.0))
        self.contact_thr = float(cfg.get("contact_active_threshold_n", 0.02))
        self.push_delta_deg = float(cfg.get("unbalanced_push_max_delta_deg", 8.0))
        self.min_lift_contacts = int(cfg.get("min_contacts_for_lift", 2))
        bounds = cfg.get("workspace_bounds_m") or {}
        self.bounds = {k: (float(v[0]), float(v[1])) for k, v in bounds.items()}

    def check(
        self,
        obs: HardwareObservation,
        plan: PlannerDispatch,
        thumb: ThumbSDKCommand,
        fingers: FourFingersSDKCommand,
        palm_target_w: list[float] | None,
    ) -> VerifyReport:
        report = VerifyReport(ok=True)
        targets: dict[str, float] = {}
        targets.update(thumb.joint_dict_deg())
        try:
            targets.update(fingers.flat_joint_dict_deg())
        except KeyError as exc:
            report.errors.append(f"四指指令缺少关节 {exc}")

        totals = finger_total_forces(obs)
        in_contact = {f for f, v in totals.items() if v >= self.contact_thr}

        # 1) Hardware range + per-step impact limit
        for jname, tgt in targets.items():
            lo, hi = obs.joint_limits_deg.get(
                jname, (SHADOW_RIGHT_JOINT_SPECS[jname].min_deg, SHADOW_RIGHT_JOINT_SPECS[jname].max_deg)
            )
            if tgt < lo - 1.0 or tgt > hi + 1.0:
                report.errors.append(f"{jname} 目标 {tgt:.1f}° 超出硬件量程 [{lo:.1f}°, {hi:.1f}°]")
                continue
            tgt = min(max(tgt, lo), hi)
            cur = obs.joint_pos_deg.get(jname, 0.0)
            delta = tgt - cur
            finger = SHADOW_RIGHT_JOINT_SPECS[jname].group
            if abs(delta) > self.max_step_deg:
                if finger in in_contact:
                    report.errors.append(
                        f"{jname} 所属手指已接触物体，单轮变化 {delta:+.1f}° 过大（上限 {self.max_step_deg:.0f}°），存在冲击/推飞风险"
                    )
                else:
                    tgt = cur + (self.max_step_deg if delta > 0 else -self.max_step_deg)
                    report.warnings.append(f"{jname} 单轮步长 {delta:+.1f}° 已限幅至 {self.max_step_deg:.0f}°")
            report.clamped_targets_deg[jname] = tgt

        # 2) Unbalanced single-side push (object not yet pinned from the other side)
        thumb_contact = "thumb" in in_contact
        finger_contacts = in_contact & set(FOUR_FINGER_NAMES)
        if plan.stage in ("seek_contact", "force_closure"):
            if thumb_contact and not finger_contacts and thumb.role != "anchor_hold":
                push = _flex_increase(obs, report.clamped_targets_deg, FLEX_JOINTS_THUMB)
                if push > self.push_delta_deg:
                    report.errors.append(
                        f"大拇指已接触而四指均未接触，拇指仍计划继续内压 {push:.1f}°：会单侧推跑物体，请拇指 anchor_hold 定锚、四指追赶合拢"
                    )
            if finger_contacts and not thumb_contact:
                for f in finger_contacts:
                    if fingers.roles.get(f) == "anchor_hold":
                        continue
                    push = _flex_increase(obs, report.clamped_targets_deg, FOUR_FINGER_JOINTS[f][1:])
                    if push > self.push_delta_deg:
                        report.errors.append(
                            f"{f} 已接触而大拇指未接触，{f} 仍计划继续内压 {push:.1f}°：请该指定锚，由大拇指合拢建立对向支点"
                        )

        # 3) Lift gate: require opposing force closure before lifting
        if plan.stage == "lift_and_hold" or plan.palm_action == "lift_target":
            if not thumb_contact or not finger_contacts or len(in_contact) < self.min_lift_contacts:
                report.errors.append(
                    f"抬升被拒绝：当前接触手指={sorted(in_contact) or '无'}，需要大拇指+至少一根对侧手指稳定接触（≥{self.min_lift_contacts}指）"
                )

        # 4) Workspace / reachability pre-check of the palm target
        if palm_target_w is not None:
            for axis, val in zip("xyz", palm_target_w):
                lo, hi = self.bounds.get(axis, (-10.0, 10.0))
                if not lo <= val <= hi:
                    report.errors.append(
                        f"手掌目标 {axis}={val:.3f}m 超出安全工作空间 [{lo:.2f}, {hi:.2f}]（可能撞桌或不可达）"
                    )

        # 5) Force-limit sanity
        for name, force in [("thumb", thumb.max_force_n)] + list(fingers.max_force_n.items()):
            if not 0.02 <= force <= 3.0:
                report.errors.append(f"{name} 力控阈值 {force:.2f}N 不合理（允许 0.02~3.0N）")

        report.ok = not report.errors
        return report


def _flex_increase(obs: HardwareObservation, targets: dict[str, float], joints: tuple[str, ...]) -> float:
    return sum(max(0.0, targets.get(j, obs.joint_pos_deg.get(j, 0.0)) - obs.joint_pos_deg.get(j, 0.0)) for j in joints)


__all__ = ["Verifier", "VerifyReport", "THUMB_JOINTS"]
