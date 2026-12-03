#!/usr/bin/env python3
"""Capture multi-view calibrated RGB frames + offline GT poses from Bench2Dex.

Used strictly for benchmarking zero-ground-truth 3D perception (e.g. SAM 3
multi-view triangulation / visual hull) against simulator ground truth across
official Bench2Dex generalization profiles (`none`, `spat`, `vis`, `full`).

Run via `scripts/run_multiview_capture.sh` inside the Bench2Dex Isaac Lab runtime.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

AGENTIC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENTIC_ROOT))

DEFAULT_FIXED_CAMS = ["cam_overhead", "cam_chest", "cam_stereo_left", "cam_stereo_right"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=AGENTIC_ROOT / "configs" / "default_config.json")
    parser.add_argument("--task", default="canned_food_tray_arrangement")
    parser.add_argument("--profile", default="none", choices=["none", "spat", "vis", "full"])
    parser.add_argument("--eval-seed", type=int, default=413)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--bench2dex-root", type=Path, default=AGENTIC_ROOT.parent / "Bench2Dex")
    parser.add_argument("--extra-cams", default=",".join(DEFAULT_FIXED_CAMS))

    pre_args, _ = parser.parse_known_args()
    bench_root = pre_args.bench2dex_root.resolve()
    sys.path.insert(0, str(bench_root))
    os.chdir(bench_root)

    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = True
    args.enable_cameras = True
    if not getattr(args, "experience", ""):
        args.experience = "isaaclab.python.headless.rendering.kit"

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg["_headless"] = True
    cfg["_enable_depth"] = True
    cfg["_generalization_profile"] = args.profile
    cfg["_eval_seed"] = int(args.eval_seed)
    extra_cams = [c.strip() for c in args.extra_cams.split(",") if c.strip()]
    cfg.setdefault("perception", {})["extra_cameras"] = extra_cams
    task_cfg = cfg["tasks"][args.task]

    app = AppLauncher(args).app
    try:
        from bench2dex_server.sim_hardware_server import SimHardware

        hw = SimHardware(cfg, task_cfg, bench_root, args.device)
        hw.reset_episode(seed=int(args.eval_seed), jitter_cm=0.0, record_video=False)
        obs = hw.get_observation(include_cameras=True)

        out_dir = args.output_dir.resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        cam_meta: dict = {}
        saved_cams: list[str] = []
        for cam_id, payload in (obs.get("cameras") or {}).items():
            if cam_id.startswith("__"):
                continue
            rgb_bytes = payload.get("rgb")
            if not isinstance(rgb_bytes, (bytes, bytearray)):
                continue
            png_path = out_dir / f"{cam_id}.png"
            png_path.write_bytes(bytes(rgb_bytes))
            saved_cams.append(cam_id)
            meta_entry = {
                "image_file": png_path.name,
                "camera_model": payload.get("camera_model", "pinhole"),
                "intrinsic": payload.get("intrinsic"),
                "distortion_coefficients": payload.get("distortion_coefficients"),
                "extrinsic_cam_from_w": payload.get("extrinsic_cam_from_w"),
                "width": int(payload.get("width", 640)),
                "height": int(payload.get("height", 480)),
            }
            depth_bytes = payload.get("depth_png")
            if isinstance(depth_bytes, (bytes, bytearray)):
                depth_path = out_dir / f"{cam_id}_depth.png"
                depth_path.write_bytes(bytes(depth_bytes))
                meta_entry["depth_file"] = depth_path.name
                meta_entry["depth_scale"] = float(payload.get("depth_scale", 10000.0))
            cam_meta[cam_id] = meta_entry

        (out_dir / "cameras.json").write_text(json.dumps(cam_meta, indent=2), encoding="utf-8")

        gt_objs = obs.get("scene_objects_w") or {}
        # Estimate true resting table height from tray/objects z_min for reference logging
        z_mins = [
            float(v["center_w"][2]) - float(v["half_extents_w"][2])
            for v in gt_objs.values()
            if isinstance(v, dict) and "center_w" in v and "half_extents_w" in v
        ]
        gt_bundle = {
            "task": args.task,
            "profile": args.profile,
            "eval_seed": int(args.eval_seed),
            "tracked_objects": list(task_cfg.get("tracked_objects") or []),
            "container_id": task_cfg.get("container_id"),
            "object_upright_axis": dict(task_cfg.get("object_upright_axis") or {}),
            "gt_table_z_ref_m": min(z_mins) if z_mins else 0.75,
            "scene_objects_w": gt_objs,
        }
        (out_dir / "gt_objects.json").write_text(json.dumps(gt_bundle, indent=2), encoding="utf-8")
        print(
            f"[capture] SAVED profile={args.profile} seed={args.eval_seed} -> {out_dir} "
            f"(cams={saved_cams}, gt_objs={len(gt_objs)}, table_z_ref={gt_bundle['gt_table_z_ref_m']:.4f}m)",
            flush=True,
        )
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
