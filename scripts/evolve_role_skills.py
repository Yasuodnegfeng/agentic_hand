#!/usr/bin/env python3
"""Run one Cut-2 Role-Factorized Training-Free GRPO + Physical Surrogate Verifier evolution step.

Takes a parent RoleSkillBundle (e.g., `skills/compiled/<task>_v0`) plus a group of G parallel
physical rollouts (e.g., G=4 `ep0` runs from `scripts/run_dev_ep0.sh`) and outputs an immutable
next-version bundle (`v1`, `v2`, ...) with:
  - Evolved private `planner_skill.md`, `thumb_skill.md`, `four_finger_skill.md`
  - Escalated & updated `physical_rubric.json` (zero privileged sub-stage oracle leakage!)
  - Full `evolution_report.json` (surrogate verdicts, verifier escalations, A_text advantages,
    Add/Modify/Merge/Delete edit ops, and `[OCCLUDED · HYPOTHESIS]` -> `[TACTILE-ATTESTED]` log)

Examples
--------
# Evolve v0 -> v1 from a G=4 ep0 dev rollout batch:
export OPENAI_API_KEY=...
python scripts/evolve_role_skills.py \
    --task <task_name> \
    --parent-bundle skills/compiled/<task_name>_v0 \
    --rollouts outputs/<task_name>/<rollout_batch> \
    --out skills/compiled/<task_name>_v1

# Create a cold-start (no-video) v0 bundle for from-scratch evolution ablation:
python scripts/evolve_role_skills.py \
    --task <task_name> \
    --init-empty skills/compiled/<task_name>_cold_v0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_hand.skill_evolver import (  # noqa: E402
    MockSkillEvolverVLM,
    create_empty_seed_bundle,
    evolve_role_skills_from_group,
    propose_population_candidates,
    select_and_evolve_population,
)
from agentic_hand.skill_manager import freeze_role_skill_bundle  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default=None, help="Task key under `tasks` in config (required unless using --freeze-bundle)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default_config.json")
    parser.add_argument("--instruction", default=None, help="Optional task instruction override")
    parser.add_argument("--init-empty", type=Path, default=None, help="Create a cold-start (no-video) seed bundle at this path and exit")
    parser.add_argument("--freeze-bundle", type=Path, default=None, help="Freeze a dev-selected RoleSkillBundle with SHA-256 checksums for held-out test eval")
    parser.add_argument("--selection-rule", default="", help="Optional dev selection rule recorded when using --freeze-bundle")
    parser.add_argument("--parent-bundle", type=Path, default=None, help="Parent RoleSkillBundle directory (e.g., skills/compiled/<task>_v0)")
    parser.add_argument("--rollouts", type=Path, nargs="+", default=None, help="One or more rollout batch dirs or trial_XXX dirs")
    parser.add_argument("--out", type=Path, default=None, help="Output directory for the evolved next-version RoleSkillBundle (or candidates dir)")
    parser.add_argument("--ledger", type=Path, default=None, help="Optional persistent evolution_ledger.json path across epochs")
    parser.add_argument("--propose-population", type=int, default=0, help="Population mode: propose K diverse candidate bundles into --out (cand_0_elite + K-1 hypotheses)")
    parser.add_argument("--select-population", type=Path, default=None, help="Population mode: candidates dir containing cand_0_elite, cand_1_*, ... to evaluate & select/rollback")
    parser.add_argument("--candidate-rollouts", nargs="+", default=None, help="Pairs of `<cand_id>=<rollout_dir>` for --select-population")
    parser.add_argument("--no-consolidate", action="store_true", help="In --select-population, promote winning candidate directly without extra consolidation calls")
    parser.add_argument("--model", default=None, help="Override llm.model for verification & evolution")
    parser.add_argument("--max-keyframes", type=int, default=3, help="Max RGB keyframes per rollout passed to Surrogate Verifier (default: 3)")
    parser.add_argument("--max-contrast-rollouts", type=int, default=12, help="Stratified subset cap for VLM verifier & full-trace contrast when evolving from a multi-epoch dev replay pool (default: 12)")
    parser.add_argument("--no-opaque-oracle", action="store_true", help="Label-free mode: do not even read opaque 0/1 terminal success; rank purely by Surrogate Verifier")
    parser.add_argument("--no-ctde", action="store_true", help="Disable CTDE Centralized Joint Credit-Assignment Critic (ablation: independent role evolvers)")
    parser.add_argument("--allow-non-dev-debug", action="store_true", help="Bypass strict dev-only ep0 anti-leakage guardrail (DEBUG ONLY)")
    parser.add_argument("--dry-run", action="store_true", help="Use deterministic MockSkillEvolverVLM (no API key required)")
    args = parser.parse_args()

    if args.freeze_bundle is not None:
        frozen_manifest = freeze_role_skill_bundle(
            args.freeze_bundle,
            selection_rule=args.selection_rule or "dev_ep0_selection",
        )
        print(f"[skill-evolve] Frozen bundle for held-out test eval: {args.freeze_bundle}")
        print(json.dumps(frozen_manifest, indent=2, ensure_ascii=False))
        return

    if not args.task:
        parser.error("--task is required unless using --freeze-bundle.")

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.model:
        cfg["llm"]["model"] = args.model

    task_cfg = (cfg.get("tasks") or {}).get(args.task) or {}
    instruction = args.instruction or task_cfg.get("instruction")
    if not instruction:
        parser.error(f"Task {args.task!r} not found in {args.config} and --instruction was not supplied.")

    if args.init_empty is not None:
        out_p = create_empty_seed_bundle(args.init_empty, task_name=args.task, task_instruction=instruction)
        print(f"[skill-evolve] Created cold-start seed bundle at: {out_p}")
        return

    if args.propose_population > 0:
        if args.parent_bundle is None or args.out is None:
            parser.error("--propose-population requires --parent-bundle and --out.")
        vlm = MockSkillEvolverVLM() if args.dry_run else _build_vlm(cfg)
        plan = propose_population_candidates(
            parent_bundle_dir=args.parent_bundle,
            output_candidates_dir=args.out,
            task_name=args.task,
            task_instruction=instruction,
            vlm=vlm,
            num_candidates=int(args.propose_population),
            prior_rollout_dirs=args.rollouts,
            ledger_path=args.ledger,
            pricing_usd_per_1m=cfg.get("llm", {}).get("pricing_usd_per_1m"),
            allow_non_dev=args.allow_non_dev_debug,
        )
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return

    if args.select_population is not None:
        if not args.candidate_rollouts or args.out is None:
            parser.error("--select-population requires --candidate-rollouts (<cand_id>=<dir> ...) and --out.")
        cmap: dict[str, list[Path]] = {}
        for spec in args.candidate_rollouts:
            if "=" not in spec:
                parser.error(f"Expected `<cand_id>=<rollout_dir>`, got: {spec!r}")
            cid, rpath = spec.split("=", 1)
            cmap.setdefault(cid.strip(), []).append(Path(rpath.strip()))
        vlm = MockSkillEvolverVLM() if args.dry_run else _build_vlm(cfg)
        manifest = select_and_evolve_population(
            candidates_dir=args.select_population,
            candidate_rollout_dirs=cmap,
            output_bundle_dir=args.out,
            task_name=args.task,
            task_instruction=instruction,
            vlm=vlm,
            use_opaque_oracle=not args.no_opaque_oracle,
            ledger_path=args.ledger,
            pricing_usd_per_1m=cfg.get("llm", {}).get("pricing_usd_per_1m"),
            max_keyframes_per_rollout=args.max_keyframes,
            consolidate_winner=not args.no_consolidate,
            allow_non_dev=args.allow_non_dev_debug,
            use_ctde_critic=not args.no_ctde,
        )
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    if args.parent_bundle is None or not args.rollouts or args.out is None:
        parser.error("--parent-bundle, --rollouts, and --out are required (unless using --init-empty / --freeze-bundle / population flags).")

    vlm = MockSkillEvolverVLM() if args.dry_run else _build_vlm(cfg)

    manifest = evolve_role_skills_from_group(
        parent_bundle_dir=args.parent_bundle,
        rollout_dirs=args.rollouts,
        output_bundle_dir=args.out,
        task_name=args.task,
        task_instruction=instruction,
        vlm=vlm,
        use_opaque_oracle=not args.no_opaque_oracle,
        pricing_usd_per_1m=cfg.get("llm", {}).get("pricing_usd_per_1m"),
        max_keyframes_per_rollout=args.max_keyframes,
        ledger_path=args.ledger,
        allow_non_dev=args.allow_non_dev_debug,
        use_ctde_critic=not args.no_ctde,
        max_contrast_rollouts=args.max_contrast_rollouts,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


def _build_vlm(cfg: dict) -> object:
    from agentic_hand.llm_client import OpenAICompatibleVLM

    return OpenAICompatibleVLM(cfg["llm"])


if __name__ == "__main__":
    main()
