#!/usr/bin/env python3
"""Zero-GPU API probe: test multimodal image input + SDK tool calling interactively.

Usage (will securely prompt you to type/paste your API key without saving it):
  /mnt/hwdata/zly/miniconda3/bin/python scripts/test_llm_api.py

  # Full 1-round multi-agent negotiation test (Planner -> Thumb -> 4-Fingers -> Verify):
  /mnt/hwdata/zly/miniconda3/bin/python scripts/test_llm_api.py --full-round

  # Cheap 5-probe upstream channel health check (detects context bloat / zero-reasoning / ALL-0 params):
  /mnt/hwdata/zly/miniconda3/bin/python scripts/test_llm_api.py --check-channel 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_hand.agents import (  # noqa: E402
    FourFingersAgent,
    NegotiationSession,
    PlannerAgent,
    PlannerDispatch,
    RoundContext,
    ThumbAgent,
)
from agentic_hand.llm_client import (  # noqa: E402
    OpenAICompatibleVLM,
    _detect_dirty_channel,
    _estimate_request_input_tokens,
    summarize_usage,
)
from agentic_hand.mock_backend import MockHardwareClient  # noqa: E402
from agentic_hand.perception import build_tactile_status_card, build_vision_images  # noqa: E402
from agentic_hand.sdk_spec import HardwareObservation  # noqa: E402
from agentic_hand.skill_manager import SkillManager  # noqa: E402
from agentic_hand.verify import Verifier  # noqa: E402


def build_probe_observation() -> HardwareObservation:
    """Create a realistic mid-grasp observation: thumb already touching (0.24N), 4 fingers open (0N)."""
    hw = MockHardwareClient()
    hw.reset_episode(seed=311, jitter_cm=0.5)
    raw = hw.get_observation()
    raw["joint_pos_deg"]["THJ5"] = 32.0
    raw["joint_pos_deg"]["THJ4"] = 48.0
    raw["joint_pos_deg"]["THJ2"] = 18.0
    raw["joint_pos_deg"]["THJ1"] = 25.0
    raw["last_commanded_deg"].update(raw["joint_pos_deg"])
    raw["last_commanded_deg"]["THJ4"] = 58.0  # blocked by ball surface
    raw["phalange_forces_n"]["thumb"] = {"thdistal": 0.18, "thmiddle": 0.06, "thproximal": 0.0}
    return HardwareObservation.from_wire(raw)


def run_channel_health_check(cfg: dict, n_probes: int) -> None:
    """Send N lightweight stateless tool-call probes to measure dirty-channel rate."""
    probe_cfg = dict(cfg["llm"])
    probe_cfg["channel_guard"] = False  # observe raw upstream behavior without masking
    probe_cfg["max_retries"] = 2
    vlm = OpenAICompatibleVLM(probe_cfg)
    obs = build_probe_observation()
    images = build_vision_images(obs, cfg.get("perception", {}))[:1]

    schema = {
        "type": "function",
        "function": {
            "name": "dispatch_bimanual_skill",
            "description": "Dispatch a bimanual placement action.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["place_object"]},
                    "arm": {"type": "string", "enum": ["right"]},
                    "object_id": {"type": "string"},
                    "target_container_id": {"type": "string"},
                    "target_x_cm": {"type": "number"},
                    "target_y_cm": {"type": "number"},
                    "target_z_cm": {"type": "number"},
                    "dx_cm": {"type": "number"},
                    "dy_cm": {"type": "number"},
                    "reasoning": {"type": "string"},
                },
                "required": [
                    "action", "arm", "object_id", "target_container_id",
                    "target_x_cm", "target_y_cm", "target_z_cm", "dx_cm", "dy_cm", "reasoning",
                ],
                "additionalProperties": False,
            },
        },
    }
    sys_prompt = "You are a precise robotic placement planner. Always fill exact numeric coordinates in the tool call."
    user_text = (
        "Right arm is holding obj_010_potted_meat_can_5. Container obj_130_tray_1 is centered at (0.0, 20.0) cm "
        "(floor z=75.5 cm). Place the object at the front-right slot (+7.5, +15.0) cm (i.e. target_x_cm=7.5, "
        "target_y_cm=15.0, or dx_cm=7.5, dy_cm=-5.0, target_z_cm=75.5). Do NOT leave all coordinates zero."
    )
    est_in = _estimate_request_input_tokens(sys_prompt, user_text, images, schema)
    print(f"\n=== 渠道体检：连续发送 {n_probes} 次轻量探测 (预估单次 input≈{est_in:,} tokens, 不占 GPU) ===")
    clean_cnt = 0
    all0_cnt = 0
    for i in range(1, n_probes + 1):
        try:
            out = vlm.call_tool(
                agent_name=f"channel_probe_{i}",
                system_prompt=sys_prompt,
                user_text=user_text,
                images_png=images,
                tool_schema=schema,
            )
            rec = vlm.history[-1]
            u = rec.usage or {}
            in_t = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
            in_d = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
            out_d = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
            ca_t = int(in_d.get("cached_tokens") or 0) if isinstance(in_d, dict) else 0
            rt = int(out_d.get("reasoning_tokens") or 0) if isinstance(out_d, dict) else 0
            tx, ty = out.get("target_x_cm", 0), out.get("target_y_cm", 0)
            dx, dy = out.get("dx_cm", 0), out.get("dy_cm", 0)
            is_all0 = (tx == 0 and ty == 0 and dx == 0 and dy == 0)
            if is_all0:
                all0_cnt += 1
            dirty = _detect_dirty_channel(u, est_in, reasoning_effort=probe_cfg.get("reasoning_effort"))
            if dirty is None and not is_all0:
                clean_cnt += 1
                tag = "CLEAN "
                extra = ""
            else:
                tag = "DIRTY!"
                extra = f" | 原因={dirty or 'all_zero_coords'}"
            print(
                f"  [{i}/{n_probes}] {tag} | in={in_t:7,d} (est≈{est_in:,}) cache={ca_t:7,d} rt={rt:4d} "
                f"| xy=({tx},{ty}) d=({dx},{dy}) | {rec.latency_s:.1f}s{extra}",
                flush=True,
            )
        except Exception as exc:
            print(f"  [{i}/{n_probes}] ERROR  | {exc}", flush=True)

    stats = summarize_usage(vlm.history, cfg["llm"].get("pricing_usd_per_1m"))
    print(f"\n--- 体检结论: {clean_cnt}/{n_probes} 干净 | 坐标全零={all0_cnt}/{n_probes} | 本次花费≈${stats['estimated_cost_usd']:.4f} ---")
    if clean_cnt == n_probes:
        print(">>> 结论: 渠道非常干净，可以放心开跑！")
    elif clean_cnt == 0:
        print(">>> 结论: 100% 脏渠道，切勿开跑！请更换干净通道/模型。")
    else:
        print(f">>> 结论: 正在混流 (脏率≈{100*(n_probes-clean_cnt)/n_probes:.0f}%)；不建议跑大批量，建议换干净渠道。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default_config.json")
    parser.add_argument("--base-url", default=None, help="Override API base_url")
    parser.add_argument("--wire-api", choices=("chat", "responses"), default=None, help="Override wire_api (chat|responses)")
    parser.add_argument("--model", default=None, help="Override model name")
    parser.add_argument("--effort", default=None, help="Override reasoning_effort (low|medium|high|xhigh)")
    parser.add_argument(
        "--check-channel",
        type=int,
        default=0,
        metavar="N",
        help="Run N lightweight probes to verify whether the upstream API channel is clean (e.g. --check-channel 5)",
    )
    parser.add_argument(
        "--full-round",
        action="store_true",
        help="Run a complete 1-round Planner -> Thumb -> Four-Fingers -> Verify negotiation",
    )
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.base_url:
        cfg["llm"]["base_url"] = args.base_url
    if args.wire_api:
        cfg["llm"]["wire_api"] = args.wire_api
    if args.model:
        cfg["llm"]["model"] = args.model
    if args.effort:
        cfg["llm"]["reasoning_effort"] = args.effort

    print(
        f"=== Agentic Hand API 连通性与多模态工具调用测试 ===\n"
        f"  Base URL : {cfg['llm'].get('base_url')}\n"
        f"  Wire API : {cfg['llm'].get('wire_api')}\n"
        f"  Model    : {cfg['llm'].get('model')}\n"
        f"  Effort   : {cfg['llm'].get('reasoning_effort')}\n"
        f"  (不占用任何 GPU，不会把输入的 Key 保存到磁盘)"
    )

    if args.check_channel > 0:
        run_channel_health_check(cfg, args.check_channel)
        return

    vlm = OpenAICompatibleVLM(cfg["llm"])
    obs = build_probe_observation()
    card = build_tactile_status_card(
        obs,
        contact_threshold_n=0.02,
        last_receipt_summary="停止原因=有手指新建立接触，触发触觉中断提前停止 | 新接触手指=thumb",
    )
    images = build_vision_images(obs, cfg.get("perception", {}))
    skills = SkillManager()
    ctx = RoundContext(
        instruction=cfg["tasks"]["tennis_ball"]["instruction"],
        status_card=card,
        images_png=images,
        history_digest="#1 阶段=seek_contact -> 大拇指率先接触网球左侧(合力0.24N)，其余四指尚为0.00N未接触。",
    )

    if not args.full_round:
        print("\n[测试模式] 单次调用大拇指 Agent（测试：图像上传 + 触觉卡理解 + 真实 SDK 工具调用）...")
        plan = PlannerDispatch(
            stage="seek_contact",
            affordance_target="top_center",
            palm_action="stay",
            active_skill="spherical_wrap",
            thumb_brief="你已率先接触网球(0.24N)且对侧四指尚未接触(0N)，请避免单侧继续推跑网球，并告知四指配合。",
            fingers_brief="大拇指已在左侧定锚，请食指中指合拢建立对向接触，无名指辅助托底。",
        )
        thumb_cmd = ThumbAgent(vlm, obs.joint_limits_deg).propose(
            ctx, plan, skills.load_skill("spherical_wrap")
        )
        rec = vlm.history[-1]
        print(f"\n[成功!] 耗时: {rec.latency_s:.2f}s | Token 用量: {rec.usage}")
        print(json.dumps(thumb_cmd.to_dict(), indent=2, ensure_ascii=False))
        if thumb_cmd.role == "anchor_hold":
            print("\n[诊断通过] 模型正确识别“单侧先接触”，主动切换为 anchor_hold 定锚防推飞！")
        else:
            print(f"\n[提示] 模型返回角色为 {thumb_cmd.role}，可检查上方 reasoning 与角度变化幅度。")
        return

    print("\n[测试模式] 完整单轮多智能体协商 (Planner -> 大拇指提案 -> 四指响应 -> Verify 校验)...")
    session = NegotiationSession(
        PlannerAgent(vlm),
        ThumbAgent(vlm, obs.joint_limits_deg),
        FourFingersAgent(vlm, obs.joint_limits_deg),
        skills,
    )
    neg = session.run(ctx)
    report = Verifier(cfg["verify"]).check(obs, neg.planner, neg.thumb, neg.fingers, palm_target_w=None)
    total_time = sum(r.latency_s for r in vlm.history)
    print(f"\n[成功!] 共调用 {len(vlm.history)} 次模型，总耗时 {total_time:.2f}s")
    print("\n--- 1. Planner 输出 ---")
    print(json.dumps(neg.planner.to_dict(), indent=2, ensure_ascii=False))
    print("\n--- 2. 大拇指 Agent 输出 ---")
    print(json.dumps(neg.thumb.to_dict(), indent=2, ensure_ascii=False))
    print("\n--- 3. 其余四指 Agent 输出 ---")
    print(json.dumps(neg.fingers.to_dict(), indent=2, ensure_ascii=False))
    print("\n--- 4. Verify 安全校验结果 ---")
    print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
