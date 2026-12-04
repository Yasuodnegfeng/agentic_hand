#!/usr/bin/env python3
"""Controller entry point: run Agentic-Hand trials against a hardware endpoint.

Examples
--------
# Real experiment (Bench2Dex sim server must already be listening):
export OPENAI_API_KEY=... OPENAI_BASE_URL=...
python scripts/run_agentic_episode.py --task tennis_ball --trials 10 --seed 311

# CPU-only plumbing dry run (mock hand + scripted fake VLM, no GPU, no API key):
python scripts/run_agentic_episode.py --task tennis_ball --trials 2 --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_hand.runtime import AgenticHandRuntime, TrialResult, write_summary  # noqa: E402


def _code_revision() -> dict[str, str]:
    """Git commit + hash of uncommitted code diffs (L1/runtime/perception/scripts) for immutable run identity."""
    rev = {"git_commit": "unknown", "code_diff_sha256": ""}
    try:
        rev["git_commit"] = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10
        ).stdout.strip() or "unknown"
        diff = subprocess.run(
            ["git", "-C", str(ROOT), "diff", "HEAD", "--", "agentic_hand", "bench2dex_server", "scripts"],
            capture_output=True, text=True, timeout=20,
        ).stdout
        rev["code_diff_sha256"] = hashlib.sha256(diff.encode("utf-8")).hexdigest() if diff else ""
    except Exception:
        pass
    return rev


def _build_run_identity(run_meta: dict, cfg: dict, task: str) -> dict:
    """Full experimental identity used to decide whether an existing trial result may be reused."""
    integ = run_meta.get("bundle_integrity") or {}
    ident = {
        "task": task,
        "perception_mode": run_meta.get("perception_mode"),
        "tactile_mode": run_meta.get("tactile_mode"),
        "model": run_meta.get("model"),
        "reasoning_effort": run_meta.get("reasoning_effort"),
        "wire_api": run_meta.get("wire_api"),
        "base_url": run_meta.get("base_url"),
        "skill_mode": run_meta.get("skill_mode"),
        "role_skills_dir": run_meta.get("role_skills_dir"),
        "bundle_content_sha256": integ.get("content_sha256"),
        "negotiation_mode": run_meta.get("negotiation_mode"),
        "tactile_handshake_probe": run_meta.get("tactile_handshake_probe"),
        "non_grasp_fast_path": run_meta.get("non_grasp_fast_path"),
        "max_agent_rounds": run_meta.get("max_agent_rounds"),
        "eval_split": run_meta.get("eval_split"),
        "server_scene_identity": run_meta.get("server_scene_identity"),
        "official_success_early_stop": run_meta.get("official_success_early_stop"),
        **(run_meta.get("code_revision") or {}),
    }
    ident["identity_sha256"] = hashlib.sha256(
        json.dumps(ident, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")
    ).hexdigest()
    return ident


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default_config.json")
    parser.add_argument("--task", default="tennis_ball", help="Key under `tasks` in the config")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--seed", type=int, default=311)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--model", default=None, help="Override llm.model")
    parser.add_argument("--max-rounds", type=int, default=None, help="Override tasks.<task>.max_agent_rounds")
    parser.add_argument("--control-mode", choices=["primitives", "raw_dof"], default=None,
                        help="Execution mode: executable L1 tactile primitives (default) or raw 20-DOF angles")
    parser.add_argument("--skill-mode", choices=["human", "compiled", "compiled_shared", "none"], default=None,
                        help="Task-skill source: human (skills/task/*.md), compiled (isolated role skills), compiled_shared (ablation), or none")
    parser.add_argument("--role-skills-dir", type=Path, default=None,
                        help="Directory containing compiled planner_skill.md / thumb_skill.md / four_finger_skill.md")
    parser.add_argument("--no-general-skills", action="store_true", help="Disable mid-layer skills/general/*.md for ablation")
    parser.add_argument("--negotiation-mode", choices=["econ_tactile_equilibrium", "serial"], default=None,
                        help="Override negotiation.mode (default from config: econ_tactile_equilibrium)")
    parser.add_argument("--no-tactile-probe", action="store_true", help="Disable Cut-3 pre-lift soft_close_and_probe tactile handshake for ablation")
    parser.add_argument("--no-fast-path", action="store_true", help="Disable non-grasp zero-LLM fast-path for ablation")
    parser.add_argument("--no-video", action="store_true", help="Disable MP4 video recording per trial")
    parser.add_argument("--perception-mode", choices=["sim_gt", "sam3_multiview"], default=None,
                        help="Perception source: sam3_multiview (zero object GT, calibrated 4-view RGB + SAM 3) or sim_gt")
    parser.add_argument("--sam3-url", default=None, help="Local SAM 3 3D perception server URL (default http://127.0.0.1:19190)")
    parser.add_argument("--eval-split", choices=["dev", "test"], default=None,
                        help="Evaluation split boundary metadata (`dev` for ep0 evolution; `test` for frozen held-out eval)")
    parser.add_argument("--require-frozen-bundle", action="store_true",
                        help="Fail fast if loaded compiled RoleSkillBundle is not marked frozen_for_test=true with valid SHA-256")
    parser.add_argument("--dry-run", action="store_true", help="Use the CPU mock hand + scripted fake VLM")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.task not in cfg["tasks"]:
        parser.error(f"Unknown task {args.task!r}; choose from {sorted(cfg['tasks'])}")
    if args.model:
        cfg["llm"]["model"] = args.model
    if args.max_rounds:
        cfg["tasks"][args.task]["max_agent_rounds"] = int(args.max_rounds)
    if args.control_mode:
        cfg.setdefault("skills", {})["control_mode"] = args.control_mode
    if args.skill_mode:
        cfg.setdefault("skills", {})["skill_mode"] = args.skill_mode
    if args.role_skills_dir is not None:
        cfg.setdefault("skills", {})["role_skills_dir"] = str(args.role_skills_dir)
    if args.no_general_skills:
        cfg.setdefault("skills", {})["enable_general"] = False
    if args.negotiation_mode:
        cfg.setdefault("negotiation", {})["mode"] = args.negotiation_mode
    if args.no_tactile_probe:
        cfg.setdefault("negotiation", {})["tactile_handshake_probe"] = False
    if args.no_fast_path:
        cfg.setdefault("negotiation", {})["non_grasp_fast_path"] = False
    if args.no_video:
        cfg.setdefault("video", {})["enabled"] = False
    if os.environ.get("AGENTIC_NO_OFFICIAL_EARLY_STOP") == "1":
        cfg["tasks"][args.task]["official_success_early_stop"] = False
    perception_mode = str(
        args.perception_mode
        or os.environ.get("AGENTIC_PERCEPTION_MODE")
        or cfg.get("perception", {}).get("mode")
        or ("sim_gt" if args.dry_run else "sam3_multiview")
    ).strip().lower()
    if perception_mode == "sim_gt" and not args.dry_run:
        print(
            "[controller] WARNING: perception_mode=sim_gt feeds PRIVILEGED simulator object geometry. "
            "Use only for explicit GT-oracle ablations; zero-GT experiments must use sam3_multiview.",
            flush=True,
        )
    sam3_url = str(
        args.sam3_url
        or os.environ.get("AGENTIC_SAM3_URL")
        or cfg.get("perception", {}).get("sam3_url", "http://127.0.0.1:19190")
    ).strip()
    cfg.setdefault("perception", {})["mode"] = perception_mode
    cfg["perception"]["sam3_url"] = sam3_url
    stamp = time.strftime("%Y%m%d-%H%M%S")
    output = args.output or ROOT / "outputs" / args.task / (("dryrun-" if args.dry_run else "") + stamp)

    if args.dry_run:
        from agentic_hand.mock_backend import MockHardwareClient, ScriptedMockVLM

        client, vlm = MockHardwareClient(), ScriptedMockVLM()
    else:
        from agentic_hand.llm_client import OpenAICompatibleVLM
        from agentic_hand.protocol import HardwareRPCClient

        rpc = cfg.get("hardware_rpc", {})
        raw_client = HardwareRPCClient(
            host=args.host or rpc.get("host", "127.0.0.1"),
            port=args.port or int(rpc.get("port", 19090)),
            timeout_s=float(rpc.get("timeout_s", 120.0)),
        )
        if perception_mode == "sam3_multiview":
            from agentic_hand.multiview_sam3_perception import SAM3PerceptionClient

            client = SAM3PerceptionClient(
                raw_client,
                cfg=cfg,
                task_name=args.task,
                sam3_url=sam3_url,
                debug_dir=output / "sam3_debug",
            )
            print(f"[controller] perception_mode=sam3_multiview (ZERO GT) | sam3_url={sam3_url}", flush=True)
            _task_objs = [str(o).lower() for o in (cfg.get("tasks", {}).get(args.task, {}).get("objects") or [])]
            _has_articulated = any(
                kw in args.task.lower() or any(kw in o for o in _task_objs)
                for kw in ("microwave", "door", "cabinet", "drawer", "oven", "fridge")
            )
            if _has_articulated:
                print(
                    f"[perception-scope] WARNING: task `{args.task}` includes an articulated appliance, but "
                    "`sam3_multiview` currently estimates rigid 3D poses/extents only and does NOT visually "
                    "estimate articulated hinge `qpos`. Door-angle telemetry (`qpos`) will be unavailable under zero-GT mode.",
                    flush=True,
                )
        else:
            client = raw_client
        client.connect()
        vlm = OpenAICompatibleVLM(cfg["llm"])

    is_bimanual = bool(cfg["tasks"][args.task].get("bimanual", False))
    if is_bimanual:
        from agentic_hand.bimanual_runtime import BimanualHarness

        bi_rt = BimanualHarness(cfg, args.task, client, vlm, output)
        run_meta = bi_rt.run_meta
    else:
        runtime = AgenticHandRuntime(cfg, args.task, vlm, client, output)
        run_meta = runtime.run_meta
    run_meta["perception_mode"] = perception_mode
    run_meta["privileged_object_geometry"] = perception_mode == "sim_gt"
    run_meta["official_success_early_stop"] = bool(
        (cfg.get("tasks", {}).get(args.task, {}) or {}).get("official_success_early_stop", True)
    )
    run_meta["code_revision"] = _code_revision()
    scene_ident: dict = {}
    get_ident = getattr(client, "get_scene_identity", None)
    if callable(get_ident):
        try:
            scene_ident = dict(get_ident() or {})
        except Exception:
            scene_ident = {}
    run_meta["server_scene_identity"] = scene_ident
    run_meta["tactile_mode"] = str(
        os.environ.get("AGENTIC_TACTILE_MODE")
        or cfg.get("sim_server", {}).get("tactile_mode", "unfiltered_net")
    ).strip().lower()
    eval_split = str(args.eval_split or os.environ.get("AGENTIC_EVAL_SPLIT") or "").strip().lower()
    if eval_split in ("dev", "test"):
        run_meta["eval_split"] = eval_split
    srv_split = str(scene_ident.get("generalization_split") or "").strip().lower()
    srv_profile = str(scene_ident.get("generalization_profile") or "").strip().lower()
    if eval_split == "dev" and srv_split == "unseen":
        raise SystemExit(
            f"[eval-boundary] REFUSING dev run: sim server reports generalization_split='unseen' (profile={srv_profile}). "
            "Dev evolution must use --generalization-split seen on the server."
        )
    if eval_split == "dev" and not scene_ident and not args.dry_run:
        print(
            "[eval-boundary] WARNING: sim server did not report its scene identity (old server?). "
            "This dev rollout cannot be certified as `seen`-split by the server.",
            flush=True,
        )
    if perception_mode == "sam3_multiview":
        run_meta["sam3_url"] = sam3_url
    require_frozen = bool(args.require_frozen_bundle or os.environ.get("AGENTIC_REQUIRE_FROZEN_BUNDLE") == "1")
    if is_bimanual and getattr(bi_rt, "role_skill_bundle", None) is not None:
        from agentic_hand.skill_manager import verify_bundle_integrity

        integrity = verify_bundle_integrity(bi_rt.role_skill_bundle, require_frozen=require_frozen)
        run_meta["bundle_integrity"] = integrity
        if eval_split == "test" and not integrity["frozen_for_test"]:
            print(
                f"[eval-boundary] NOTE: running test split on bundle `{bi_rt.role_skill_bundle.name}` "
                "(checksum recorded; pass --require-frozen-bundle or freeze via evolve_role_skills.py --freeze-bundle for strict lock).",
                flush=True,
            )
    run_identity = _build_run_identity(run_meta, cfg, args.task)
    run_meta["run_identity"] = run_identity
    output.mkdir(parents=True, exist_ok=True)
    snap_path = output / "config_snapshot.json"
    if snap_path.is_file():
        try:
            old_snap = json.loads(snap_path.read_text(encoding="utf-8"))
        except Exception:
            old_snap = {}
        old_hash = ((old_snap or {}).get("run_identity") or {}).get("identity_sha256")
        if old_hash != run_identity["identity_sha256"]:
            stale_name = f"config_snapshot.stale-{time.strftime('%Y%m%d-%H%M%S')}.json"
            snap_path.rename(output / stale_name)
            print(f"[resume-guard] Previous config snapshot has a different run identity -> preserved as {stale_name}", flush=True)
    snap_path.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    results: list[TrialResult] = []
    try:
        for trial in range(args.trials):
            trial_dir = output / f"trial_{trial:03d}"
            existing = trial_dir / "result.json"
            ident_p = trial_dir / "run_identity.json"
            if existing.is_file():
                prev_ident: dict = {}
                if ident_p.is_file():
                    try:
                        prev_ident = json.loads(ident_p.read_text(encoding="utf-8"))
                    except Exception:
                        prev_ident = {}
                same = (
                    prev_ident.get("identity_sha256") == run_identity["identity_sha256"]
                    and int(prev_ident.get("trial_seed", -1)) == int(args.seed + trial)
                )
                if same:
                    raw = json.loads(existing.read_text(encoding="utf-8"))
                    raw.pop("model", None)
                    res = TrialResult(**{k: v for k, v in raw.items() if k in TrialResult.__dataclass_fields__})
                    results.append(res)
                    print(
                        f"[trial {trial + 1}/{args.trials}] (身份一致，复用已完成结果) success={res.success} "
                        f"rounds={res.rounds} termination={res.termination}",
                        flush=True,
                    )
                    continue
                stale_dir = output / f"trial_{trial:03d}.stale-{time.strftime('%Y%m%d-%H%M%S')}"
                trial_dir.rename(stale_dir)
                print(
                    f"[resume-guard] trial_{trial:03d} result was produced under a DIFFERENT/unknown run identity "
                    f"(code/skills/model/perception/scene/seed) -> moved to {stale_dir.name}; re-running fresh.",
                    flush=True,
                )
            if is_bimanual:
                raw_res = bi_rt.run_trial(trial, args.seed + trial)
                raw_res.pop("model", None)
                res = TrialResult(**{k: v for k, v in raw_res.items() if k in TrialResult.__dataclass_fields__})
            else:
                res = runtime.run_trial(trial, args.seed + trial)
            results.append(res)
            if trial_dir.is_dir():
                ident_p.write_text(
                    json.dumps({**run_identity, "trial_seed": int(args.seed + trial)}, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
            tu = res.token_usage or {}
            p_note = ""
            if hasattr(client, "stats"):
                st = client.stats()
                p_note = f" sam3_calls={st['sam3_calls']} sam3_mean={st['sam3_mean_ms']:.0f}ms table_z={st['table_z_est_m']}"
                run_meta["last_perception_stats"] = st
            print(
                f"[trial {trial + 1}/{args.trials}] success={res.success} rounds={res.rounds} "
                f"termination={res.termination} llm_calls={res.llm_calls} verify_rejections={res.verify_rejections} "
                f"tokens={tu.get('total_tokens', 0):,} est_cost=${float(tu.get('estimated_cost_usd', 0.0)):.4f}"
                + p_note
                + (f" video={res.video_path}" if res.video_path else ""),
                flush=True,
            )
            write_summary(output, args.task, results, run_meta)
    finally:
        summary = write_summary(output, args.task, results, run_meta)
        print(json.dumps({k: v for k, v in summary.items() if k not in ("trials", "config")}, indent=2, ensure_ascii=False))
        if not args.dry_run:
            client.close()


if __name__ == "__main__":
    main()
