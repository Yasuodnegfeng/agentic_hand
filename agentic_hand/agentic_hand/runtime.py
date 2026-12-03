"""Agentic closed loop: perceive -> plan -> negotiate -> verify -> harness -> execute."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agents import FourFingersAgent, NegotiationSession, PlannerAgent, RoundContext, ThumbAgent
from .harness import Harness
from .llm_client import format_usage_brief, summarize_usage
from .perception import build_tactile_status_card, build_vision_images, finger_total_forces
from .primitives import PrimitiveLibrary
from .sdk_spec import HardwareObservation
from .skill_manager import SkillManager
from .verify import Verifier


@dataclass
class TrialResult:
    trial: int
    seed: int
    success: bool
    rounds: int
    termination: str
    wall_time_s: float
    llm_calls: int
    verify_rejections: int
    video_path: str = ""
    reset_info: dict[str, Any] = field(default_factory=dict)
    final_metrics: dict[str, Any] = field(default_factory=dict)
    failure_analysis: dict[str, Any] = field(default_factory=dict)
    token_usage: dict[str, Any] = field(default_factory=dict)


class AgenticHandRuntime:
    def __init__(self, cfg: dict[str, Any], task_key: str, vlm, client, output_dir: Path) -> None:
        self.cfg = cfg
        self.task = cfg["tasks"][task_key]
        self.task_key = task_key
        self.vlm = vlm
        self.client = client
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.run_meta = build_run_meta(cfg, task_key)
        (self.output_dir / "config_snapshot.json").write_text(
            json.dumps(self.run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        sk_cfg = cfg.get("skills", {})
        self.skills = SkillManager(
            cfg.get("skills_dir"),
            enable_task=bool(sk_cfg.get("enable_task", True)),
            enable_general=bool(sk_cfg.get("enable_general", True)),
        )
        self.verifier = Verifier(cfg.get("verify", {}))
        self.harness = Harness(client, cfg.get("harness", {}), cfg.get("hand", {}))
        self.max_verify_retries = int(cfg.get("verify", {}).get("max_verify_retries", 2))
        self.contact_thr = float(cfg.get("verify", {}).get("contact_active_threshold_n", 0.02))
        self.record_video = bool(cfg.get("video", {}).get("enabled", True))
        self.control_mode = str(sk_cfg.get("control_mode", "primitives")).strip().lower()
        self.primitives = PrimitiveLibrary(client, self.harness, contact_thr=self.contact_thr)
        self.pricing = cfg.get("llm", {}).get("pricing_usd_per_1m") or {}

    def run_trial(self, trial: int, seed: int) -> TrialResult:
        t_start = time.monotonic()
        trial_dir = self.output_dir / f"trial_{trial:03d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trial_dir / "trace.jsonl"

        reset_info = self.client.reset_episode(
            seed=seed,
            jitter_cm=float(self.task.get("position_jitter_cm", 0.0)),
            record_video=self.record_video,
        )
        obs = HardwareObservation.from_wire(self.client.get_observation())
        self.harness.palm_goal_w = None
        session = NegotiationSession(
            PlannerAgent(self.vlm),
            ThumbAgent(self.vlm, obs.joint_limits_deg),
            FourFingersAgent(self.vlm, obs.joint_limits_deg),
            self.skills,
        )

        history: list[str] = []
        last_receipt = ""
        verify_rejections = 0
        termination = "max_rounds"
        success = False
        final_metrics: dict[str, Any] = {}
        calls_before = len(getattr(self.vlm, "history", []))
        rnd = 0
        stage_counts: dict[str, int] = {}
        first_contact_round: int | None = None
        max_contacts = 0
        prev_contact_count = 0
        contact_loss_events = 0
        force_overshoot_events = 0
        ik_issue_events = 0
        recover_count = 0

        max_rounds = int(self.task.get("max_agent_rounds", 8))
        print(f"\n[Trial {trial + 1}] 环境已重置 (seed={seed})，开始闭环决策 (最多 {max_rounds} 轮)... 输出目录: {trial_dir}", flush=True)
        for rnd in range(1, max_rounds + 1):
            card = build_tactile_status_card(obs, self.contact_thr, last_receipt)
            images = build_vision_images(obs, self.cfg.get("perception", {}))
            for i, png in enumerate(images):
                (trial_dir / f"round_{rnd:02d}_view{i}.png").write_bytes(png)
            print(f"  [Round {rnd}/{max_rounds}] 已采样双视角图像与触觉状态卡，正在调用 Planner + 拇指⇄四指协商...", flush=True)
            ctx = RoundContext(
                instruction=self.task["instruction"],
                status_card=card,
                images_png=images,
                history_digest="\n".join(history[-4:]),
            )

            round_calls_before = len(getattr(self.vlm, "history", []))
            accepted = None
            for attempt in range(self.max_verify_retries + 1):
                neg = session.run(ctx)
                palm_target = self.harness.resolve_palm_target(obs, neg.planner)
                report = self.verifier.check(obs, neg.planner, neg.thumb, neg.fingers, palm_target)
                round_usage = summarize_usage(getattr(self.vlm, "history", [])[round_calls_before:], self.pricing)
                _append_jsonl(trace_path, {
                    "round": rnd, "attempt": attempt, "kind": "negotiation",
                    "status_card": card, "transcript": neg.transcript,
                    "palm_target_w": palm_target, "verify": report.to_dict(),
                    "usage": round_usage,
                })
                if report.ok:
                    accepted = (neg, palm_target, report)
                    break
                verify_rejections += 1
                ctx.verify_feedback = report.feedback_text()
                print(f"    [Verify 打回 #{attempt + 1}] {report.errors}", flush=True)

            round_usage = summarize_usage(getattr(self.vlm, "history", [])[round_calls_before:], self.pricing)
            cum_usage = summarize_usage(getattr(self.vlm, "history", [])[calls_before:], self.pricing)
            print(
                f"    -> Token 消耗: 本轮[{format_usage_brief(round_usage)}] | 累计[{format_usage_brief(cum_usage)}]",
                flush=True,
            )

            if accepted is None:
                last_receipt = f"上一轮提案被 Verify 连续打回，未执行任何动作：{ctx.verify_feedback}"
                history.append(f"#{rnd} Verify 连续打回：{ctx.verify_feedback}")
                continue

            neg, palm_target, report = accepted
            print(
                f"    -> 协商通过: 技能链=[{neg.planner.active_skill}] | 阶段={neg.planner.stage} | "
                f"手掌动作={neg.planner.palm_action} | 拇指={neg.thumb.role} | 四指={neg.fingers.roles}，正在下发物理执行...",
                flush=True,
            )
            if self.record_video and hasattr(self.client, "set_video_hud"):
                try:
                    self.client.set_video_hud(
                        round_idx=rnd,
                        stage=neg.planner.stage,
                        palm_action=neg.planner.palm_action,
                        thumb_role=neg.thumb.role,
                        finger_roles=neg.fingers.roles,
                        note=neg.thumb.message_to_fingers[:60],
                    )
                except Exception:
                    pass
            if self.control_mode == "primitives":
                receipt, obs = self.primitives.execute(obs, neg.planner, neg.thumb, neg.fingers, palm_target)
            else:
                receipt, obs = self.harness.execute(
                    obs, neg.planner, neg.thumb, neg.fingers, report.clamped_targets_deg, palm_target
                )
            last_receipt = receipt.agent_visible_summary()
            final_metrics = receipt.metrics_snapshot
            forces_after = finger_total_forces(obs)
            contacts = [f for f, v in forces_after.items() if v >= self.contact_thr]
            stage_counts[neg.planner.stage] = stage_counts.get(neg.planner.stage, 0) + 1
            if neg.planner.stage == "recover":
                recover_count += 1
            if contacts and first_contact_round is None:
                first_contact_round = rnd
            if len(contacts) > max_contacts:
                max_contacts = len(contacts)
            if prev_contact_count >= 1 and len(contacts) == 0:
                contact_loss_events += 1
            prev_contact_count = len(contacts)
            caps = {"thumb": float(neg.thumb.max_force_n), **{f: float(v) for f, v in neg.fingers.max_force_n.items()}}
            if any(receipt.finger_total_forces_n.get(f, 0.0) > max(caps.get(f, 0.35) * 2.0, 1.0) for f in caps):
                force_overshoot_events += 1
            if receipt.ik_note and ("中断" in receipt.ik_note or "未完全收敛" in receipt.ik_note):
                ik_issue_events += 1
            lift_cm = float(final_metrics.get("lift_m", 0.0)) * 100.0
            print(
                f"    -> 执行回执: {last_receipt} | 接触手指={contacts or '无'} | 当前抬升={lift_cm:+.1f}cm",
                flush=True,
            )
            history.append(
                f"#{rnd} 阶段={neg.planner.stage} 手掌={neg.planner.palm_action} 拇指角色={neg.thumb.role} "
                f"四指角色={neg.fingers.roles} -> {last_receipt} | 接触指={contacts or '无'}"
            )
            _append_jsonl(trace_path, {
                "round": rnd, "kind": "execution", "receipt": receipt.to_dict(),
                "verify_warnings": report.warnings,
            })
            if receipt.task_success:
                success, termination = True, "held_success"
                break
            if receipt.metrics_snapshot.get("object_dropped"):
                termination = "object_dropped"
                break

        video_saved = ""
        if self.record_video and hasattr(self.client, "export_episode_video"):
            try:
                vid_reply = self.client.export_episode_video() or {}
                mp4_bytes = vid_reply.get("mp4_bytes")
                if isinstance(mp4_bytes, (bytes, bytearray)) and len(mp4_bytes) > 0:
                    mp4_file = trial_dir / "episode.mp4"
                    mp4_file.write_bytes(bytes(mp4_bytes))
                    video_saved = str(mp4_file)
            except Exception as exc:
                _append_jsonl(trace_path, {"kind": "video_export_warning", "error": str(exc)})

        failure_analysis = _analyze_trial_failure(
            success=success,
            termination=termination,
            stage_counts=stage_counts,
            first_contact_round=first_contact_round,
            max_contacts=max_contacts,
            contact_loss_events=contact_loss_events,
            force_overshoot_events=force_overshoot_events,
            ik_issue_events=ik_issue_events,
            recover_count=recover_count,
            verify_rejections=verify_rejections,
            peak_lift_m=float(final_metrics.get("peak_lift_m", 0.0)),
        )
        trial_usage = summarize_usage(getattr(self.vlm, "history", [])[calls_before:], self.pricing)
        result = TrialResult(
            trial=trial,
            seed=seed,
            success=success,
            rounds=rnd,
            termination=termination,
            wall_time_s=time.monotonic() - t_start,
            llm_calls=len(getattr(self.vlm, "history", [])) - calls_before,
            verify_rejections=verify_rejections,
            video_path=video_saved,
            reset_info=reset_info or {},
            final_metrics=final_metrics,
            failure_analysis=failure_analysis,
            token_usage=trial_usage,
        )
        (trial_dir / "result.json").write_text(
            json.dumps({"model": self.run_meta["model"], **result.__dict__}, indent=2, ensure_ascii=False)
        )
        return result


def _analyze_trial_failure(
    *,
    success: bool,
    termination: str,
    stage_counts: dict[str, int],
    first_contact_round: int | None,
    max_contacts: int,
    contact_loss_events: int,
    force_overshoot_events: int,
    ik_issue_events: int,
    recover_count: int,
    verify_rejections: int,
    peak_lift_m: float,
) -> dict[str, Any]:
    tags: list[str] = []
    if not success:
        if max_contacts == 0:
            tags.append("no_contact_ever")
        elif max_contacts == 1:
            tags.append("single_side_contact_never_opposed")
        elif peak_lift_m < 0.02:
            tags.append("opposing_contact_but_no_lift")
        else:
            tags.append("dropped_or_insufficient_hold_during_lift")
        if contact_loss_events >= 1:
            tags.append("contact_lost_between_rounds")
        if force_overshoot_events >= 1:
            tags.append("force_cap_overshoot")
        if recover_count >= 1:
            tags.append("triggered_recover_reset")
        if termination == "max_rounds" and stage_counts.get("seek_contact", 0) >= 5:
            tags.append("budget_exhausted_in_seek_contact")
    return {
        "stage_round_counts": stage_counts,
        "first_contact_round": first_contact_round,
        "max_simultaneous_contacts": max_contacts,
        "contact_loss_events": contact_loss_events,
        "force_overshoot_events": force_overshoot_events,
        "ik_issue_events": ik_issue_events,
        "recover_count": recover_count,
        "verify_rejections": verify_rejections,
        "tags": tags,
    }


def build_run_meta(cfg: dict[str, Any], task_key: str) -> dict[str, Any]:
    """Model identity + full config snapshot for this run (API key always redacted)."""
    snapshot = json.loads(json.dumps(cfg))
    llm = snapshot.get("llm", {})
    if llm.get("api_key"):
        llm["api_key"] = "<redacted>"
    return {
        "model": llm.get("model", ""),
        "provider": llm.get("provider", ""),
        "base_url": llm.get("base_url", ""),
        "wire_api": llm.get("wire_api", ""),
        "reasoning_effort": llm.get("reasoning_effort"),
        "task": task_key,
        "max_agent_rounds": snapshot.get("tasks", {}).get(task_key, {}).get("max_agent_rounds"),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": snapshot,
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (center - half, center + half)


def write_summary(
    output_dir: Path, task_key: str, results: list[TrialResult], run_meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    n = len(results)
    k = sum(r.success for r in results)
    meta = run_meta or {}
    tag_counts: dict[str, int] = {}
    for r in results:
        for tag in (r.failure_analysis or {}).get("tags", []):
            tag_counts[tag] = tag_counts.get(tag, 0) + 1
    total_usage = {
        "input_tokens": sum(int((r.token_usage or {}).get("input_tokens", 0)) for r in results),
        "cached_tokens": sum(int((r.token_usage or {}).get("cached_tokens", 0)) for r in results),
        "output_tokens": sum(int((r.token_usage or {}).get("output_tokens", 0)) for r in results),
        "reasoning_tokens": sum(int((r.token_usage or {}).get("reasoning_tokens", 0)) for r in results),
        "total_tokens": sum(int((r.token_usage or {}).get("total_tokens", 0)) for r in results),
        "fixed_deduction_tokens": sum(int((r.token_usage or {}).get("fixed_deduction_tokens", 0)) for r in results),
        "estimated_cost_usd": round(sum(float((r.token_usage or {}).get("estimated_cost_usd", 0.0)) for r in results), 6),
    }
    summary = {
        "task": task_key,
        "model": meta.get("model", ""),
        "provider": meta.get("provider", ""),
        "reasoning_effort": meta.get("reasoning_effort"),
        "max_agent_rounds": meta.get("max_agent_rounds"),
        "completed_trials": n,
        "successes": k,
        "success_rate": k / n if n else 0.0,
        "wilson_95_interval": list(wilson_interval(k, n)),
        "mean_rounds": sum(r.rounds for r in results) / n if n else 0.0,
        "mean_llm_calls": sum(r.llm_calls for r in results) / n if n else 0.0,
        "total_token_usage": total_usage,
        "terminations": {t: sum(r.termination == t for r in results) for t in {r.termination for r in results}},
        "failure_tag_counts": tag_counts,
        "trials": [r.__dict__ for r in results],
        "config": meta.get("config"),
    }
    (Path(output_dir) / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def _append_jsonl(path: Path, record: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
