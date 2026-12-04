"""Layer 2: Planner + Thumb Agent <-> Four-Fingers Agent bounded negotiation.

Protocol per decision round (hard-capped to avoid chatter):
  1. Planner           -> stage / affordance / palm action / skill / briefs
  2. Thumb Agent       -> proposal (thumb SDK command + message to fingers)
  3. Four-Fingers Agent-> response (roles + 16-DOF SDK command, consensus flag)
  4. (optional, once)  -> if consensus=False, Thumb Agent revises given the counter request
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .llm_client import VLMClient
from .sdk_spec import (
    FINGER_ROLES,
    FOUR_FINGER_JOINTS,
    FOUR_FINGER_NAMES,
    FOUR_FINGERS_TOOL_SCHEMA,
    THUMB_ROLES,
    THUMB_TOOL_SCHEMA,
    VALID_AFFORDANCES,
    VALID_PALM_ADJUSTMENTS,
    VALID_STAGES,
    FourFingersSDKCommand,
    PlannerDispatch,
    ThumbSDKCommand,
    format_hardware_datasheet_markdown,
)

PLANNER_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "dispatch_hand_stage",
        "description": "自顶向下解析任务与观测：先选顶层任务 Skill、中层通用 Skill、再选本轮执行的底层控制原语 Skill，决定抓取阶段与手掌宏观移动，并给两个手指 Agent 派工。不输出关节角度。",
        "parameters": {
            "type": "object",
            "properties": {
                "reasoning": {"type": "string"},
                "task_skill": {
                    "type": "string",
                    "description": "顶层·任务专用 Skill 名称（见目录；未知新任务填 none）",
                },
                "general_skill": {
                    "type": "string",
                    "description": "中层·通用操控/协同 Skill 名称（如 spherical_wrap / rim_pinch / cylindrical_grasp / bimanual_coop，无匹配填 none）",
                },
                "primitive_skill": {
                    "type": "string",
                    "description": "底层·本轮执行的原子控制原语 Skill（如 approach / grasp / lift / place_release）",
                },
                "stage": {"type": "string", "enum": list(VALID_STAGES)},
                "affordance_target": {"type": "string", "enum": list(VALID_AFFORDANCES)},
                "palm_action": {"type": "string", "enum": list(VALID_PALM_ADJUSTMENTS)},
                "thumb_brief": {"type": "string"},
                "fingers_brief": {"type": "string"},
            },
            "required": [
                "reasoning",
                "task_skill",
                "general_skill",
                "primitive_skill",
                "stage",
                "affordance_target",
                "palm_action",
                "thumb_brief",
                "fingers_brief",
            ],
        },
    },
}

FRAME_NOTE = (
    "世界坐标约定：机器人基座位于桌子后侧，面向 +y（四指指向 +y，拇指与四指主要沿 y 轴对捏）。"
    "`near_rim`=靠近机器人的 -y 侧碗沿（最适合拇指外壁+食中指内壁正交夹持），`front_rim`=远离机器人的 +y 侧边缘，"
    "`left_rim`=-x 侧边缘，`right_rim`=+x 侧边缘，`top_center`=物体顶部中心。"
)

PLANNER_SYSTEM = f"""你是灵巧手多智能体系统中的 Planner（任务解析与层级技能调度者）。
你做三件事：① **自顶向下选择三层 Skill 链**：先看任务选 `task_skill`（未知新任务填 `none`）→ 再选通用操作 `general_skill` → 最后根据当前物理进度从下级依赖中选定本轮执行的底层原语 `primitive_skill`（接近阶段用 `approach`，寻触/夹紧用 `grasp`，抬升保持用 `lift`，放下释放用 `place_release`）；② 判断抓取阶段与手掌宏观移动（手臂与手腕由底层 IK 自动求解，绝不输出坐标或关节角）；③ 给“大拇指 Agent”和“其余四指 Agent”派发本轮子任务。

阶段说明：
- approach_pregrasp：手掌移动到语义锚点上方预抓取位，手指预成形（张开）。
- seek_contact：手掌下探到抓取高度后保持 `stay`，让手指以明显步幅（15°~25°/轮）向物体合拢寻找接触（硬件会在新接触时自动中断回报）。若已下探到抓取高度或 IK 提示接近桌面限位，应保持 `palm_action="stay"` 专心闭合手指，不要反复下压撞桌面。
- force_closure：已建立大拇指+对侧手指的双边接触，保持 `stay` 并双边同步小幅加紧形成力闭合。
- lift_and_hold：当大拇指与至少一根对侧手指稳定接触后，立即执行 `lift_target` 垂直抬升并保持 5s。
- recover：**慎用！**仅当画面明确显示物体滚出抓取范围、掉落或严重抓偏时才张开手指重新对位；绝不要仅因“单指接触短暂波动”或“IK 接近桌面未完全收敛”就抬回预抓取位清零重来。

手掌宏观指令：stay(保持) | to_affordance_pregrasp(去锚点上方预抓取位) | to_affordance_grasp(一步下探到锚点抓取高度) | lower_1_5cm | lower_3cm | shift_left_1cm(-x) | shift_right_1cm(+x) | shift_forward_1cm(+y) | shift_backward_1cm(-y) | lift_target(垂直抬升12cm并保持5s)。
{FRAME_NOTE}
判断依据只能来自：标注双视图（T/I/M/R/L 为五指尖、P 为掌心，实心带*表示该指正在接触）和本体触觉状态卡。"""

THUMB_SYSTEM_TEMPLATE = """你是灵巧手的“大拇指 Agent”（支点对掌专家），只控制大拇指 4 个真实主动电机 THJ5/THJ4/THJ2/THJ1。
你的职责：决定对掌平面朝向与支点；若你先接触物体，应切换为 anchor_hold 保持当前实测角度（固件会自动维持轻触预紧力不松脱），等待对侧合拢，绝不单侧继续推挤。
你先于其余四指发言：必须通过 message_to_fingers 告诉四指 Agent 你的支点位置与期望的配合方式。

{datasheet}

步幅与力控说明：
- 悬空寻触（当前接触力为 0N）时，硬件固件已开启“新接触自动刹停中断”与力控上限，应果断以 **15°~25°/轮** 明显推进对掌与屈曲，切忌每轮只动 1°~3° 导致长时间够不到物体。
- max_force_n 是硬件固件的接触力刹停阈值（寻触阶段建议 0.25~0.4N，力闭合/抬升阶段建议 1.2~2.2N）。
你必须调用 `set_thumb_sdk_command` 输出完整参数。角度单位为度，必须落在量程内；单轮单关节变化不超过 30°。"""

FINGERS_SYSTEM_TEMPLATE = """你是灵巧手的“其余四指 Agent”（协同包络专家），统一控制食指/中指/无名指/小指共 16 个真实主动电机。
每轮先为四根手指分配角色：primary_oppose(与拇指对向主施力) | cradle_support(托底/侧向包络防滑) | anchor_hold(已接触，原地定锚) | retract_avoid(收起避让，防碰撞干涉)，再给出每个关节目标角度与各指力控阈值。
你需要阅读大拇指 Agent 本轮的提案并与之配合；若物理上无法配合其支点（例如某指受阻、对掌轴线偏离），设 consensus=false 并在 counter_request_to_thumb 中提出一个具体微调请求（本轮仅允许一次）。

{datasheet}

步幅与关节约定：
- J4=指根侧摆；J3=近节(MCP)屈曲；J2=中节(PIP)屈曲；J1=远节(DIP)屈曲；屈曲角 0° 为伸直。
- **悬空寻触（接触力为 0N）时必须果断合拢**：硬件会在任一指新接触时自动刹停中断，因此未接触的四指（尤其在大拇指已定锚等待对侧时）应以 **15°~25°/轮** 明显增大 J3/J2/J1 屈曲角（例如从 20°→40°→60° 直至触球），切忌每轮只加 1°~4° 停在半空中！
- 已建立双边接触进入 force_closure / lift_and_hold 时，同步加紧 +8°~12° 并将力控上限提至 1.2~2.2N。
你必须调用 `set_four_fingers_sdk_command` 输出完整参数，角度单位为度，必须落在量程内；单轮单关节变化不超过 30°。"""


@dataclass
class RoundContext:
    instruction: str
    status_card: str
    images_png: list[bytes]
    history_digest: str = ""
    verify_feedback: str = ""


@dataclass
class NegotiationResult:
    planner: PlannerDispatch
    skill_text: str
    thumb: ThumbSDKCommand
    fingers: FourFingersSDKCommand
    transcript: list[dict[str, Any]] = field(default_factory=list)


class PlannerAgent:
    def __init__(self, vlm: VLMClient) -> None:
        self.vlm = vlm

    def dispatch(self, ctx: RoundContext, skill_catalog: str) -> PlannerDispatch:
        user_text = (
            f"【任务指令】{ctx.instruction}\n\n"
            f"【可选 Skill 目录】\n{skill_catalog}\n\n"
            f"【历史决策摘要】\n{ctx.history_digest or '（首轮）'}\n\n"
            f"{ctx.status_card}\n"
        )
        if ctx.verify_feedback:
            user_text += f"\n【Verify 打回意见】{ctx.verify_feedback}\n"
        args = self.vlm.call_tool(
            agent_name="planner",
            system_prompt=PLANNER_SYSTEM,
            user_text=user_text,
            images_png=ctx.images_png,
            tool_schema=PLANNER_TOOL_SCHEMA,
        )
        stage = _pick(args.get("stage"), VALID_STAGES, "approach_pregrasp")
        default_prim = {
            "approach_pregrasp": "approach",
            "seek_contact": "grasp",
            "force_closure": "grasp",
            "lift_and_hold": "lift",
            "recover": "approach",
        }.get(stage, "grasp")
        task_sk = str(args.get("task_skill") or "none").strip()
        gen_sk = str(args.get("general_skill") or args.get("active_skill") or "none").strip()
        prim_sk = str(args.get("primitive_skill") or default_prim).strip()
        return PlannerDispatch(
            stage=stage,
            affordance_target=_pick(args.get("affordance_target"), VALID_AFFORDANCES, "top_center"),
            palm_action=_pick(args.get("palm_action"), VALID_PALM_ADJUSTMENTS, "stay"),
            active_skill=f"{task_sk} -> {gen_sk} -> {prim_sk}",
            thumb_brief=str(args.get("thumb_brief", "")),
            fingers_brief=str(args.get("fingers_brief", "")),
            reasoning=str(args.get("reasoning", "")),
            task_skill=task_sk,
            general_skill=gen_sk,
            primitive_skill=prim_sk,
        )


class ThumbAgent:
    def __init__(self, vlm: VLMClient, joint_limits_deg: dict[str, tuple[float, float]] | None = None) -> None:
        self.vlm = vlm
        self.system_prompt = THUMB_SYSTEM_TEMPLATE.format(
            datasheet=format_hardware_datasheet_markdown(joint_limits_deg, group_filter="thumb")
        )

    def propose(
        self,
        ctx: RoundContext,
        plan: PlannerDispatch,
        skill_text: str,
        counter_request: str = "",
        previous: ThumbSDKCommand | None = None,
    ) -> ThumbSDKCommand:
        user_text = (
            f"【任务指令】{ctx.instruction}\n"
            f"【Planner 本轮派工】阶段={plan.stage} | 锚点={plan.affordance_target} | 手掌={plan.palm_action}\n"
            f"给你的子任务：{plan.thumb_brief}\n\n"
            f"【Skill 要领卡（不含死角度）】\n{skill_text}\n\n"
            f"{ctx.status_card}\n"
        )
        if ctx.verify_feedback:
            user_text += f"\n【Verify 打回意见，请修正】{ctx.verify_feedback}\n"
        if counter_request and previous is not None:
            user_text += (
                f"\n【四指 Agent 反提议】{counter_request}\n"
                f"你上一版提案：{previous.to_dict()}\n请据此微调并给出最终版本（本轮最后一次）。\n"
            )
        args = self.vlm.call_tool(
            agent_name="thumb_revise" if counter_request else "thumb",
            system_prompt=self.system_prompt,
            user_text=user_text,
            images_png=ctx.images_png,
            tool_schema=THUMB_TOOL_SCHEMA,
        )
        return ThumbSDKCommand(
            role=_pick(args.get("role"), THUMB_ROLES, "pivot_oppose"),
            THJ5_deg=_num(args.get("THJ5_deg")),
            THJ4_deg=_num(args.get("THJ4_deg")),
            THJ2_deg=_num(args.get("THJ2_deg")),
            THJ1_deg=_num(args.get("THJ1_deg")),
            max_force_n=_num(args.get("max_force_n"), 0.3),
            speed_level=_pick(args.get("speed_level"), ("slow", "normal"), "slow"),
            message_to_fingers=str(args.get("message_to_fingers", "")),
            reasoning=str(args.get("reasoning", "")),
        )


class FourFingersAgent:
    def __init__(self, vlm: VLMClient, joint_limits_deg: dict[str, tuple[float, float]] | None = None) -> None:
        self.vlm = vlm
        self.system_prompt = FINGERS_SYSTEM_TEMPLATE.format(
            datasheet=format_hardware_datasheet_markdown(joint_limits_deg, group_filter="four_fingers")
        )

    def respond(
        self,
        ctx: RoundContext,
        plan: PlannerDispatch,
        skill_text: str,
        thumb: ThumbSDKCommand,
        allow_counter: bool,
    ) -> FourFingersSDKCommand:
        user_text = (
            f"【任务指令】{ctx.instruction}\n"
            f"【Planner 本轮派工】阶段={plan.stage} | 锚点={plan.affordance_target} | 手掌={plan.palm_action}\n"
            f"给你的子任务：{plan.fingers_brief}\n\n"
            f"【Skill 要领卡（不含死角度）】\n{skill_text}\n\n"
            f"【大拇指 Agent 本轮提案】角色={thumb.role} | 目标角 THJ5={thumb.THJ5_deg:.1f}°, THJ4={thumb.THJ4_deg:.1f}°, "
            f"THJ2={thumb.THJ2_deg:.1f}°, THJ1={thumb.THJ1_deg:.1f}° | 力控={thumb.max_force_n:.2f}N\n"
            f"拇指给你的话：{thumb.message_to_fingers}\n\n"
            f"{ctx.status_card}\n"
        )
        if ctx.verify_feedback:
            user_text += f"\n【Verify 打回意见，请修正】{ctx.verify_feedback}\n"
        if not allow_counter:
            user_text += "\n（本轮反提议次数已用完，请直接配合大拇指最终版本，consensus 必须为 true。）\n"
        args = self.vlm.call_tool(
            agent_name="four_fingers",
            system_prompt=self.system_prompt,
            user_text=user_text,
            images_png=ctx.images_png,
            tool_schema=FOUR_FINGERS_TOOL_SCHEMA,
        )
        roles_in = args.get("roles") or {}
        targets_in = args.get("joint_targets_deg") or {}
        forces_in = args.get("max_force_n") or {}
        targets: dict[str, dict[str, float]] = {}
        for finger in FOUR_FINGER_NAMES:
            raw = targets_in.get(finger) or {}
            targets[finger] = {j: _num(raw.get(j)) for j in FOUR_FINGER_JOINTS[finger]}
        return FourFingersSDKCommand(
            roles={f: _pick(roles_in.get(f), FINGER_ROLES, "primary_oppose") for f in FOUR_FINGER_NAMES},
            joint_targets_deg=targets,
            max_force_n={f: _num(forces_in.get(f), 0.3) for f in FOUR_FINGER_NAMES},
            speed_level=_pick(args.get("speed_level"), ("slow", "normal"), "slow"),
            consensus=bool(args.get("consensus", True)) if allow_counter else True,
            counter_request_to_thumb=str(args.get("counter_request_to_thumb", "")) if allow_counter else "",
            reasoning=str(args.get("reasoning", "")),
        )


class NegotiationSession:
    """Runs Planner -> Thumb proposal -> Fingers response -> (<=1) Thumb revision."""

    def __init__(self, planner: PlannerAgent, thumb: ThumbAgent, fingers: FourFingersAgent, skills) -> None:
        self.planner = planner
        self.thumb = thumb
        self.fingers = fingers
        self.skills = skills

    def run(self, ctx: RoundContext, fixed_plan: PlannerDispatch | None = None) -> NegotiationResult:
        transcript: list[dict[str, Any]] = []
        plan = fixed_plan or self.planner.dispatch(ctx, self.skills.catalog_summary())
        skill_text, resolved = self.skills.compose_skill_stack(
            task_skill=plan.task_skill,
            general_skill=plan.general_skill,
            primitive_skill=plan.primitive_skill,
        )
        plan.task_skill = resolved["task_skill"]
        plan.general_skill = resolved["general_skill"]
        plan.primitive_skill = resolved["primitive_skill"]
        plan.active_skill = resolved["chain"]
        transcript.append({"agent": "planner", "output": plan.to_dict()})

        thumb_cmd = self.thumb.propose(ctx, plan, skill_text)
        transcript.append({"agent": "thumb", "output": thumb_cmd.to_dict()})

        fingers_cmd = self.fingers.respond(ctx, plan, skill_text, thumb_cmd, allow_counter=True)
        transcript.append({"agent": "four_fingers", "output": fingers_cmd.to_dict()})

        if not fingers_cmd.consensus and fingers_cmd.counter_request_to_thumb.strip():
            thumb_cmd = self.thumb.propose(
                ctx, plan, skill_text, counter_request=fingers_cmd.counter_request_to_thumb, previous=thumb_cmd
            )
            transcript.append({"agent": "thumb_revise", "output": thumb_cmd.to_dict()})
            fingers_cmd.consensus = True

        return NegotiationResult(plan, skill_text, thumb_cmd, fingers_cmd, transcript)


def _pick(value: Any, allowed: tuple[str, ...], default: str) -> str:
    text = str(value or "").strip()
    return text if text in allowed else default


def _num(value: Any, default: float = 0.0) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if out == out else default  # NaN guard
