"""Real Dexterous Hand Hardware SDK Specification (ShadowHand Right Active DOFs).

Aligns strictly with ``Bench2Dex/robots/active_dof_maps.yml`` for
``multi_ur5_shadow_hand_with_flange``:
  - Right Arm + Wrist (solved by Harness IK): 6 UR5 joints + 2 Wrist joints (WRJ2, WRJ1)
  - Thumb Agent SDK (4 active motor DOFs): THJ5, THJ4, THJ2, THJ1
  - Four-Fingers Agent SDK (4 fingers x 4 active motor DOFs = 16):
      index  (FFJ4, FFJ3, FFJ2, FFJ1)
      middle (MFJ4, MFJ3, MFJ2, MFJ1)
      ring   (RFJ4, RFJ3, RFJ2, RFJ1)
      little (LFJ4, LFJ3, LFJ2, LFJ1)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any


@dataclass(frozen=True)
class JointSpec:
    name: str
    group: str
    min_deg: float
    max_deg: float
    home_deg: float
    description: str

    @property
    def min_rad(self) -> float:
        return math.radians(self.min_deg)

    @property
    def max_rad(self) -> float:
        return math.radians(self.max_deg)


RIGHT_ARM_JOINTS: tuple[str, ...] = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
RIGHT_WRIST_JOINTS: tuple[str, ...] = ("WRJ2", "WRJ1")
RIGHT_ARM_WRIST_JOINTS: tuple[str, ...] = RIGHT_ARM_JOINTS + RIGHT_WRIST_JOINTS

THUMB_JOINTS: tuple[str, ...] = ("THJ5", "THJ4", "THJ2", "THJ1")
FOUR_FINGER_NAMES: tuple[str, ...] = ("index", "middle", "ring", "little")
FOUR_FINGER_JOINTS: dict[str, tuple[str, str, str, str]] = {
    "index": ("FFJ4", "FFJ3", "FFJ2", "FFJ1"),
    "middle": ("MFJ4", "MFJ3", "MFJ2", "MFJ1"),
    "ring": ("RFJ4", "RFJ3", "RFJ2", "RFJ1"),
    "little": ("LFJ4", "LFJ3", "LFJ2", "LFJ1"),
}

RIGHT_HAND_FINGER_JOINTS: tuple[str, ...] = (
    FOUR_FINGER_JOINTS["index"]
    + FOUR_FINGER_JOINTS["middle"]
    + FOUR_FINGER_JOINTS["ring"]
    + FOUR_FINGER_JOINTS["little"]
    + THUMB_JOINTS
)
RIGHT_HAND_ACTIVE_JOINTS: tuple[str, ...] = RIGHT_ARM_WRIST_JOINTS + RIGHT_HAND_FINGER_JOINTS

LEFT_ARM_JOINTS: tuple[str, ...] = (
    "L_arm_shoulder_pan_joint",
    "L_arm_shoulder_lift_joint",
    "L_arm_elbow_joint",
    "L_arm_wrist_1_joint",
    "L_arm_wrist_2_joint",
    "L_arm_wrist_3_joint",
)
LEFT_WRIST_JOINTS: tuple[str, ...] = ("l_WRJ2", "l_WRJ1")
LEFT_ARM_WRIST_JOINTS: tuple[str, ...] = LEFT_ARM_JOINTS + LEFT_WRIST_JOINTS

LEFT_THUMB_JOINTS: tuple[str, ...] = ("l_THJ5", "l_THJ4", "l_THJ2", "l_THJ1")
LEFT_FOUR_FINGER_JOINTS: dict[str, tuple[str, str, str, str]] = {
    "index": ("l_FFJ4", "l_FFJ3", "l_FFJ2", "l_FFJ1"),
    "middle": ("l_MFJ4", "l_MFJ3", "l_MFJ2", "l_MFJ1"),
    "ring": ("l_RFJ4", "l_RFJ3", "l_RFJ2", "l_RFJ1"),
    "little": ("l_LFJ4", "l_LFJ3", "l_LFJ2", "l_LFJ1"),
}
LEFT_HAND_FINGER_JOINTS: tuple[str, ...] = (
    LEFT_FOUR_FINGER_JOINTS["index"]
    + LEFT_FOUR_FINGER_JOINTS["middle"]
    + LEFT_FOUR_FINGER_JOINTS["ring"]
    + LEFT_FOUR_FINGER_JOINTS["little"]
    + LEFT_THUMB_JOINTS
)
LEFT_HAND_ACTIVE_JOINTS: tuple[str, ...] = LEFT_ARM_WRIST_JOINTS + LEFT_HAND_FINGER_JOINTS

LEFT_CONTACT_PHALANGES: dict[str, tuple[str, str, str]] = {
    "thumb": ("l_thdistal", "l_thmiddle", "l_thproximal"),
    "index": ("l_ffdistal", "l_ffmiddle", "l_ffproximal"),
    "middle": ("l_mfdistal", "l_mfmiddle", "l_mfproximal"),
    "ring": ("l_rfdistal", "l_rfmiddle", "l_rfproximal"),
    "little": ("l_lfdistal", "l_lfmiddle", "l_lfproximal"),
}


def arm_joint_prefix(arm: str) -> str:
    return "l_" if arm == "left" else ""


def map_finger_joint_name(right_joint: str, arm: str) -> str:
    return f"l_{right_joint}" if (arm == "left" and not right_joint.startswith("l_")) else right_joint

FINGER_TIP_LABELS: dict[str, tuple[str, tuple[int, int, int]]] = {
    "thumb": ("T", (235, 64, 52)),
    "index": ("I", (46, 204, 113)),
    "middle": ("M", (52, 152, 219)),
    "ring": ("R", (155, 89, 182)),
    "little": ("L", (243, 156, 18)),
}

CONTACT_PHALANGES: dict[str, tuple[str, str, str]] = {
    "thumb": ("thdistal", "thmiddle", "thproximal"),
    "index": ("ffdistal", "ffmiddle", "ffproximal"),
    "middle": ("mfdistal", "mfmiddle", "mfproximal"),
    "ring": ("rfdistal", "rfmiddle", "rfproximal"),
    "little": ("lfdistal", "lfmiddle", "lfproximal"),
}

SHADOW_RIGHT_JOINT_SPECS: dict[str, JointSpec] = {
    # Thumb 4 active DOFs
    "THJ5": JointSpec("THJ5", "thumb", -60.0, 60.0, 0.0, "腕掌对掌旋转角 (+值向掌心/四指对掌旋转, -值向手背侧退开)"),
    "THJ4": JointSpec("THJ4", "thumb", 0.0, 70.0, 0.0, "拇指根部合拢/外展角 (0°贴近手侧, +值向掌心前方立起靠近物体)"),
    "THJ2": JointSpec("THJ2", "thumb", -40.0, 40.0, 0.0, "拇指中节屈曲角 (+值向内弯曲施压, -值向外反翘)"),
    "THJ1": JointSpec("THJ1", "thumb", -15.0, 90.0, 0.0, "拇指远节指尖屈曲角 (+值指尖向内扣紧)"),
    # Index 4 active DOFs
    "FFJ4": JointSpec("FFJ4", "index", -20.0, 20.0, 0.0, "食指根部侧摆角 (0°自然直指, 正负微调指间间距)"),
    "FFJ3": JointSpec("FFJ3", "index", -15.0, 90.0, 0.0, "食指近节(MCP)根部屈曲角 (0°伸直, +值向掌心弯曲)"),
    "FFJ2": JointSpec("FFJ2", "index", 0.0, 90.0, 0.0, "食指中节(PIP)屈曲角 (0°伸直, +值向内弯曲)"),
    "FFJ1": JointSpec("FFJ1", "index", 0.0, 90.0, 0.0, "食指远节(DIP)指尖屈曲角 (0°伸直, +值指尖内扣)"),
    # Middle 4 active DOFs
    "MFJ4": JointSpec("MFJ4", "middle", -20.0, 20.0, 0.0, "中指根部侧摆角"),
    "MFJ3": JointSpec("MFJ3", "middle", -15.0, 90.0, 0.0, "中指近节(MCP)屈曲角 (0°伸直, +值向掌心弯曲)"),
    "MFJ2": JointSpec("MFJ2", "middle", 0.0, 90.0, 0.0, "中指中节(PIP)屈曲角 (0°伸直, +值向内弯曲)"),
    "MFJ1": JointSpec("MFJ1", "middle", 0.0, 90.0, 0.0, "中指远节(DIP)指尖屈曲角"),
    # Ring 4 active DOFs
    "RFJ4": JointSpec("RFJ4", "ring", -20.0, 20.0, 0.0, "无名指根部侧摆角"),
    "RFJ3": JointSpec("RFJ3", "ring", -15.0, 90.0, 0.0, "无名指近节(MCP)屈曲角 (0°伸直, +值向掌心弯曲)"),
    "RFJ2": JointSpec("RFJ2", "ring", 0.0, 90.0, 0.0, "无名指中节(PIP)屈曲角"),
    "RFJ1": JointSpec("RFJ1", "ring", 0.0, 90.0, 0.0, "无名指远节(DIP)指尖屈曲角"),
    # Little 4 active DOFs
    "LFJ4": JointSpec("LFJ4", "little", -20.0, 20.0, 0.0, "小指根部侧摆角"),
    "LFJ3": JointSpec("LFJ3", "little", -15.0, 90.0, 0.0, "小指近节(MCP)屈曲角 (0°伸直, +值向掌心弯曲)"),
    "LFJ2": JointSpec("LFJ2", "little", 0.0, 90.0, 0.0, "小指中节(PIP)屈曲角"),
    "LFJ1": JointSpec("LFJ1", "little", 0.0, 90.0, 0.0, "小指远节(DIP)指尖屈曲角"),
}

VALID_STAGES = (
    "approach_pregrasp",
    "seek_contact",
    "force_closure",
    "lift_and_hold",
    "recover",
)

VALID_AFFORDANCES = (
    "top_center",
    "near_rim",
    "front_rim",
    "left_rim",
    "right_rim",
    "side_handle",
)

VALID_PALM_ADJUSTMENTS = (
    "stay",
    "to_affordance_pregrasp",
    "to_affordance_grasp",
    "lower_1_5cm",
    "lower_3cm",
    "shift_left_1cm",
    "shift_right_1cm",
    "shift_forward_1cm",
    "shift_backward_1cm",
    "lift_target",
)

THUMB_ROLES = ("pivot_oppose", "anchor_hold", "firm_clamp", "open_release")
FINGER_ROLES = ("primary_oppose", "cradle_support", "anchor_hold", "retract_avoid")
SPEED_LEVELS = ("slow", "normal")


@dataclass
class PlannerDispatch:
    stage: str
    affordance_target: str
    palm_action: str
    active_skill: str
    thumb_brief: str
    fingers_brief: str
    reasoning: str = ""
    task_skill: str = "none"
    general_skill: str = "none"
    primitive_skill: str = "grasp"
    arm: str = "right"
    target_object: str = ""
    place_target: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ThumbSDKCommand:
    role: str
    THJ5_deg: float
    THJ4_deg: float
    THJ2_deg: float
    THJ1_deg: float
    max_force_n: float = 0.35
    speed_level: str = "slow"
    message_to_fingers: str = ""
    reasoning: str = ""

    def joint_dict_deg(self) -> dict[str, float]:
        return {
            "THJ5": float(self.THJ5_deg),
            "THJ4": float(self.THJ4_deg),
            "THJ2": float(self.THJ2_deg),
            "THJ1": float(self.THJ1_deg),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class FourFingersSDKCommand:
    roles: dict[str, str]
    joint_targets_deg: dict[str, dict[str, float]]
    max_force_n: dict[str, float]
    speed_level: str = "slow"
    consensus: bool = True
    counter_request_to_thumb: str = ""
    reasoning: str = ""

    def flat_joint_dict_deg(self) -> dict[str, float]:
        flat: dict[str, float] = {}
        for finger, jnames in FOUR_FINGER_JOINTS.items():
            targets = self.joint_targets_deg.get(finger, {})
            for jname in jnames:
                flat[jname] = float(targets[jname])
        return flat

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HardwareObservation:
    step_index: int
    sim_time_s: float
    joint_pos_deg: dict[str, float]
    last_commanded_deg: dict[str, float]
    joint_limits_deg: dict[str, tuple[float, float]]
    phalange_forces_n: dict[str, dict[str, float]]
    palm_force_n: float
    palm_pose_w: list[float]  # [x, y, z, qw, qx, qy, qz] from robot FK
    fingertip_pos_w: dict[str, list[float]]  # {thumb/index/...: [x, y, z]} from robot FK
    cameras: dict[str, dict[str, Any]] = field(default_factory=dict)
    # Output of the RGB-D object localizer (center_w, half_extents_w). Used ONLY by
    # Harness to anchor the palm geometrically; never injected into LLM prompts.
    detected_object_bbox_w: dict[str, Any] = field(default_factory=dict)
    # Robot kinematic model output (as exposed by real arm controllers): 6x8 palm
    # Jacobian over [6 arm joints + WRJ2 + WRJ1], rows = [vx, vy, vz, wx, wy, wz].
    palm_jacobian: list[list[float]] = field(default_factory=list)
    # Optional bimanual (left hand) & full-scene fields (empty on single-hand tasks)
    left_phalange_forces_n: dict[str, dict[str, float]] = field(default_factory=dict)
    left_palm_force_n: float = 0.0
    left_palm_pose_w: list[float] = field(default_factory=list)
    left_fingertip_pos_w: dict[str, list[float]] = field(default_factory=dict)
    left_palm_jacobian: list[list[float]] = field(default_factory=list)
    scene_objects_w: dict[str, dict[str, Any]] = field(default_factory=dict)
    official_stage_status: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_wire(cls, payload: dict[str, Any]) -> "HardwareObservation":
        limits = {
            k: (float(v[0]), float(v[1])) for k, v in (payload.get("joint_limits_deg") or {}).items()
        }
        return cls(
            step_index=int(payload.get("step_index", 0)),
            sim_time_s=float(payload.get("sim_time_s", 0.0)),
            joint_pos_deg={k: float(v) for k, v in (payload.get("joint_pos_deg") or {}).items()},
            last_commanded_deg={k: float(v) for k, v in (payload.get("last_commanded_deg") or {}).items()},
            joint_limits_deg=limits,
            phalange_forces_n={
                f: {k: float(v) for k, v in links.items()}
                for f, links in (payload.get("phalange_forces_n") or {}).items()
            },
            palm_force_n=float(payload.get("palm_force_n", 0.0)),
            palm_pose_w=[float(v) for v in payload.get("palm_pose_w", [0.0] * 3 + [1.0, 0.0, 0.0, 0.0])],
            fingertip_pos_w={k: [float(x) for x in v] for k, v in (payload.get("fingertip_pos_w") or {}).items()},
            cameras=payload.get("cameras") or {},
            detected_object_bbox_w=payload.get("detected_object_bbox_w") or {},
            palm_jacobian=[[float(x) for x in row] for row in (payload.get("palm_jacobian") or [])],
            left_phalange_forces_n={
                f: {k: float(v) for k, v in links.items()}
                for f, links in (payload.get("left_phalange_forces_n") or {}).items()
            },
            left_palm_force_n=float(payload.get("left_palm_force_n", 0.0)),
            left_palm_pose_w=[float(v) for v in (payload.get("left_palm_pose_w") or [])],
            left_fingertip_pos_w={
                k: [float(x) for x in v] for k, v in (payload.get("left_fingertip_pos_w") or {}).items()
            },
            left_palm_jacobian=[[float(x) for x in row] for row in (payload.get("left_palm_jacobian") or [])],
            scene_objects_w=dict(payload.get("scene_objects_w") or {}),
            official_stage_status=dict(payload.get("official_stage_status") or {}),
        )


@dataclass
class ExecutionReceipt:
    executed_steps: int
    duration_s: float
    stop_reason: str  # "completed" | "new_contact" | "force_limit_reached" | "slip_warning" | "held_success"
    newly_contacted_fingers: list[str]
    force_capped_fingers: list[str]
    finger_total_forces_n: dict[str, float]
    task_success: bool = False
    # Benchmark-judge metrics (lift height, drop flag ...). Logged for evaluation,
    # NEVER shown to the agents (they only see tactile/proprioceptive feedback).
    metrics_snapshot: dict[str, Any] = field(default_factory=dict)
    ik_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_wire(cls, payload: dict[str, Any]) -> "ExecutionReceipt":
        return cls(
            executed_steps=int(payload.get("executed_steps", 0)),
            duration_s=float(payload.get("duration_s", 0.0)),
            stop_reason=str(payload.get("stop_reason", "completed")),
            newly_contacted_fingers=list(payload.get("newly_contacted_fingers") or []),
            force_capped_fingers=list(payload.get("force_capped_fingers") or []),
            finger_total_forces_n={k: float(v) for k, v in (payload.get("finger_total_forces_n") or {}).items()},
            task_success=bool(payload.get("task_success", False)),
            metrics_snapshot=dict(payload.get("metrics_snapshot") or {}),
        )

    def agent_visible_summary(self) -> str:
        reason_cn = {
            "completed": "动作块执行完毕到位",
            "new_contact": "有手指新建立接触，触发触觉中断提前停止",
            "force_limit_reached": "部分手指达到硬件力控上限，已原地保持",
            "slip_warning": "抬升/保持中接触手指数下降，疑似滑移",
            "held_success": "已稳定抬升并保持",
            "ik_unreachable": "手掌目标位姿逆运动学未收敛",
        }.get(self.stop_reason, self.stop_reason)
        parts = [f"停止原因={reason_cn}", f"执行时长={self.duration_s:.2f}s"]
        if self.newly_contacted_fingers:
            parts.append(f"新接触手指={','.join(self.newly_contacted_fingers)}")
        if self.force_capped_fingers:
            parts.append(f"达到力控上限手指={','.join(self.force_capped_fingers)}")
        if self.ik_note:
            parts.append(f"手臂IK={self.ik_note}")
        return " | ".join(parts)


def format_hardware_datasheet_markdown(
    joint_limits_deg: dict[str, tuple[float, float]] | None = None,
    group_filter: str | None = None,
) -> str:
    """Render the real hardware SDK joint manual injected into Agent prompts."""
    lines = ["### ShadowHand 右手真实硬件 SDK 主动自由度说明书（角度制 deg）"]
    for jname, spec in SHADOW_RIGHT_JOINT_SPECS.items():
        if group_filter == "thumb" and spec.group != "thumb":
            continue
        if group_filter == "four_fingers" and spec.group == "thumb":
            continue
        lo, hi = (joint_limits_deg or {}).get(jname, (spec.min_deg, spec.max_deg))
        lines.append(
            f"- `{jname}` ({spec.group}): 量程 `[{lo:.1f}°, {hi:.1f}°]`, 初始 `0.0°` — {spec.description}"
        )
    return "\n".join(lines)


THUMB_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "set_thumb_sdk_command",
        "description": "直接调用大拇指真实硬件 SDK 接口，设定 4 个主动电机目标角度(deg)、硬件力控上限(N)及给其余四指的协商信息。",
        "parameters": {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string", "description": "结合双视图和触觉卡的简短物理推理"},
                "role": {"type": "string", "enum": list(THUMB_ROLES)},
                "THJ5_deg": {"type": "number", "description": "腕掌对掌旋转角 [-60, 60]"},
                "THJ4_deg": {"type": "number", "description": "拇指根部外展合拢角 [0, 70]"},
                "THJ2_deg": {"type": "number", "description": "拇指中节屈曲角 [-40, 40]"},
                "THJ1_deg": {"type": "number", "description": "拇指远节指尖屈曲角 [-15, 90]"},
                "max_force_n": {"type": "number", "description": "硬件接触力控刹停阈值 (N)，轻触试探建议 0.15~0.35，锁紧抬升建议 0.8~1.6"},
                "speed_level": {"type": "string", "enum": list(SPEED_LEVELS)},
                "message_to_fingers": {"type": "string", "description": "发给其余四指 Agent 的支点方位与配合请求"},
            },
            "required": [
                "reasoning",
                "role",
                "THJ5_deg",
                "THJ4_deg",
                "THJ2_deg",
                "THJ1_deg",
                "max_force_n",
                "speed_level",
                "message_to_fingers",
            ],
        },
    },
}


def _finger_joint_schema(prefix: str) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            f"{prefix}J4": {"type": "number", "description": "根部侧摆角 [-20, 20]"},
            f"{prefix}J3": {"type": "number", "description": "近节 MCP 屈曲角 [-15, 90]"},
            f"{prefix}J2": {"type": "number", "description": "中节 PIP 屈曲角 [0, 90]"},
            f"{prefix}J1": {"type": "number", "description": "远节 DIP 屈曲角 [0, 90]"},
        },
        "required": [f"{prefix}J4", f"{prefix}J3", f"{prefix}J2", f"{prefix}J1"],
    }


FOUR_FINGERS_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "set_four_fingers_sdk_command",
        "description": "直接调用其余四指(食/中/无名/小指)真实硬件 SDK 接口，分配内部角色并设定 16 个主动电机目标角度(deg)与各指力控阈值(N)。",
        "parameters": {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string", "description": "针对大拇指提案与当前视觉触觉的协同推理"},
                "consensus": {
                    "type": "boolean",
                    "description": "是否与大拇指当前对掌支点达成一致；若物理受阻需大拇指改对掌角则填 false",
                },
                "counter_request_to_thumb": {
                    "type": "string",
                    "description": "当 consensus=false 时向大拇指提出的明确微调请求；一致时填空字符串",
                },
                "roles": {
                    "type": "object",
                    "properties": {
                        f: {"type": "string", "enum": list(FINGER_ROLES)} for f in FOUR_FINGER_NAMES
                    },
                    "required": list(FOUR_FINGER_NAMES),
                },
                "joint_targets_deg": {
                    "type": "object",
                    "properties": {
                        "index": _finger_joint_schema("FF"),
                        "middle": _finger_joint_schema("MF"),
                        "ring": _finger_joint_schema("RF"),
                        "little": _finger_joint_schema("LF"),
                    },
                    "required": list(FOUR_FINGER_NAMES),
                },
                "max_force_n": {
                    "type": "object",
                    "properties": {f: {"type": "number"} for f in FOUR_FINGER_NAMES},
                    "required": list(FOUR_FINGER_NAMES),
                },
                "speed_level": {"type": "string", "enum": list(SPEED_LEVELS)},
            },
            "required": [
                "reasoning",
                "consensus",
                "counter_request_to_thumb",
                "roles",
                "joint_targets_deg",
                "max_force_n",
                "speed_level",
            ],
        },
    },
}
