#!/usr/bin/env python3
"""Compile a demonstration video (human hand OR robot hand) into anatomically factorized private skills.

Outputs a ready-to-run RoleSkillBundle directory:
  - planner_skill.md        (Planner-private macro phases, clearances & observable milestones)
  - thumb_skill.md          (Thumb-private object-surface contact anchors, THJ5 & anti-tilt cues)
  - four_finger_skill.md    (Four-Finger-private opposing surfaces, I/M/R/L roles, J4 spread & avoidance)
  - physical_rubric.json    (VeriCUA-style observable Hard/Soft checks — zero privileged oracle)
  - consistency_report.json (Offline Thumb <-> Four-Finger force-closure compatibility audit)
  - keyframes/              (Timestamped keyframes & 2x2 storyboard sheets inspected by the 3 roles)

Examples
--------
# Real compilation from a Bench2Dex robot demo OR your own 15s human smartphone video:
export OPENAI_API_KEY=...
python scripts/compile_video_skills.py \
    --video /path/to/demo.mp4 \
    --task <task_name> \
    --out skills/compiled/<task_name>_v0

# Offline CPU dry-run (real ffmpeg extraction + deterministic mock VLM, zero API cost):
python scripts/compile_video_skills.py \
    --video /path/to/demo.mp4 \
    --task <task_name> \
    --out /tmp/test_bundle \
    --dry-run
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_hand.video_skill_compiler import (  # noqa: E402
    MockVideoCompilerVLM,
    compile_video_to_role_skills,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True, help="Path to demo MP4/MOV/AVI video OR folder of ordered PNG/JPG frames")
    parser.add_argument("--task", required=True, help="Task key under `tasks` in config (or custom task name with --instruction)")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default_config.json")
    parser.add_argument("--out", type=Path, default=None, help="Output bundle dir (default: skills/compiled/<task>_v0)")
    parser.add_argument("--bundle-name", default=None, help="Optional bundle name override")
    parser.add_argument("--instruction", default=None, help="Override task instruction text (optional for custom tasks)")
    parser.add_argument("--objects", default=None, help="Optional comma-separated tracked object IDs override")
    parser.add_argument("--model", default=None, help="Override llm.model for video compilation")
    parser.add_argument("--num-frames", type=int, default=16, help="Number of chronological keyframes to sample (default: 16)")
    parser.add_argument("--tile-cols", type=int, default=2, help="Storyboard grid columns (default: 2)")
    parser.add_argument("--tile-rows", type=int, default=2, help="Storyboard grid rows (default: 2)")
    parser.add_argument("--tile-width", type=int, default=640, help="Per-tile width in pixels (default: 640)")
    parser.add_argument("--crop-top-frac", type=float, default=0.0, help="Optional top crop fraction [0..0.4] to strip HUD headers")
    parser.add_argument("--crop-bottom-frac", type=float, default=0.0, help="Optional bottom crop fraction [0..0.4] to strip text HUD bars (use ~0.14 for sim recordings)")
    parser.add_argument("--no-cross-check", action="store_true", help="Skip offline Thumb <-> Four-Finger force-closure cross-check")
    parser.add_argument("--dry-run", action="store_true", help="Use deterministic MockVideoCompilerVLM (no API key required)")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.model:
        cfg["llm"]["model"] = args.model

    task_cfg = (cfg.get("tasks") or {}).get(args.task) or {}
    instruction = args.instruction or task_cfg.get("instruction")
    if not instruction:
        parser.error(
            f"Task {args.task!r} not found in {args.config} and --instruction was not supplied."
        )
    if args.objects is not None:
        tracked_objects = [x.strip() for x in args.objects.split(",") if x.strip()]
    else:
        tracked_objects = list(task_cfg.get("tracked_objects") or [])

    out_dir = args.out or (ROOT / "skills" / "compiled" / f"{args.task}_v0")

    if args.dry_run:
        vlm = MockVideoCompilerVLM(tracked_objects=tracked_objects)
    else:
        from agentic_hand.llm_client import OpenAICompatibleVLM

        vlm = OpenAICompatibleVLM(cfg["llm"])

    manifest = compile_video_to_role_skills(
        video_path=args.video,
        task_name=args.task,
        task_instruction=instruction,
        tracked_objects=tracked_objects,
        vlm=vlm,
        output_dir=out_dir,
        bundle_name=args.bundle_name,
        skills_dir=cfg.get("skills_dir"),
        num_frames=args.num_frames,
        tile_cols=args.tile_cols,
        tile_rows=args.tile_rows,
        tile_width=args.tile_width,
        crop_top_frac=args.crop_top_frac,
        crop_bottom_frac=args.crop_bottom_frac,
        pricing_usd_per_1m=cfg.get("llm", {}).get("pricing_usd_per_1m"),
        run_cross_check=not args.no_cross_check,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
