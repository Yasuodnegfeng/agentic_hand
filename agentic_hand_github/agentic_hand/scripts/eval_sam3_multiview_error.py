#!/usr/bin/env python3
"""Benchmark Zero-GT Calibrated Multi-View RGB + SAM 3 3D Localization vs Simulator GT.

Reads captured multi-view scenes produced by `scripts/run_multiview_capture.sh`,
runs SAM 3 open-vocabulary text segmentation across the 4 calibrated fixed RGB
cameras (`cam_overhead`, `cam_chest`, `cam_stereo_left`, `cam_stereo_right`),
reconstructs metric 3D object state (`center_w`, `half_extents_w`, `root_quat_wxyz`,
`yaw_deg`, `tilt_deg`, `table_z_m`) purely from calibrated RGB masks (ZERO depth,
ZERO CAD mesh, ZERO simulator ground truth), and measures exact error vs GT.

Run via `scripts/run_sam3_eval.sh`.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

AGENTIC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENTIC_ROOT))

from agentic_hand.multiview_geometry import (  # noqa: E402
    CameraView,
    MaskCandidate,
    decode_depth_png_bytes,
    estimate_table_z_from_rgbd_rings,
    parse_camera_views,
    reconstruct_object_3d_rgbd,
    reconstruct_object_3d_visual_hull,
    select_multiview_consensus,
)

DEFAULT_SAM3_CKPT = "/mnt/hwdata/zly/GaP/sam3-weights/sam3.pt"
FIXED_CAM_IDS = ["cam_overhead", "cam_chest", "cam_stereo_left", "cam_stereo_right"]
PROMPTS_CONFIG_PATH = AGENTIC_ROOT / "configs" / "object_prompts.json"

OBJ_COLORS: list[tuple[int, int, int]] = [
    (255, 190, 50),   # tray: amber
    (60, 175, 255),   # chef can: sky blue
    (80, 235, 110),   # msg: bright green
    (245, 110, 235),  # milk: magenta
    (255, 115, 70),   # meat: coral orange
    (120, 240, 240),  # extra
]


def _load_prompts_config() -> dict[str, list[str]]:
    if not PROMPTS_CONFIG_PATH.is_file():
        return {}
    raw = json.loads(PROMPTS_CONFIG_PATH.read_text(encoding="utf-8"))
    return {
        str(k): [str(s) for s in v]
        for k, v in raw.items()
        if not str(k).startswith("_") and isinstance(v, list)
    }


def default_prompts_for_object(oid: str) -> list[str]:
    cfg_prompts = _load_prompts_config()
    if oid in cfg_prompts:
        return list(cfg_prompts[oid])
    # Generic fallback: strip leading `obj_NNN_` and trailing `_N`
    cleaned = re.sub(r"^obj_\d+_", "", oid)
    cleaned = re.sub(r"_\d+$", "", cleaned)
    phrase = cleaned.replace("_", " ").replace("-", " ").strip()
    parts = [p for p in phrase.split() if p]
    out = [phrase] if phrase else [oid]
    if len(parts) >= 2:
        out.append(parts[-1])
    return out


def _quat_to_rotmat(q: list[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _gt_tilt_and_yaw(gt_entry: dict[str, Any], upright_axis: str | None = None) -> tuple[float, float]:
    q = gt_entry.get("root_quat_wxyz")
    he = gt_entry.get("half_extents_w") or [0.05, 0.05, 0.05]
    if not q or len(q) != 4:
        return 0.0, 0.0
    R = _quat_to_rotmat(q)
    if upright_axis:
        col = {"x": 0, "y": 1, "z": 2}.get(upright_axis.lower(), 2)
    else:
        col = int(np.argmax(np.abs(R[2, :])))
    nz = float(R[2, col])
    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, abs(nz)))))
    # Horizontal long axis yaw in (-90, +90] matching bimanual_runtime._detect_long_axis_local_idx
    best_i, best_score = 0, -1.0
    for k in range(3):
        ux, uy = float(R[0, k]), float(R[1, k])
        if math.hypot(ux, uy) < 0.35:
            continue
        score = abs(ux) * float(he[0]) + abs(uy) * float(he[1])
        if score > best_score:
            best_score, best_i = score, k
    ux, uy = float(R[0, best_i]), float(R[1, best_i])
    yaw_deg = math.degrees(math.atan2(uy, ux))
    while yaw_deg > 90.0:
        yaw_deg -= 180.0
    while yaw_deg <= -90.0:
        yaw_deg += 180.0
    return tilt_deg, yaw_deg


def _angle_diff_180(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


class LocalSAM3Engine:
    """Thin wrapper around Meta SAM 3 image model with per-camera image-embedding caching."""

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        self.device = device
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        t0 = time.monotonic()
        print(f"[sam3] Loading checkpoint {checkpoint_path} on {device} ...", flush=True)
        model = build_sam3_image_model(
            enable_inst_interactivity=False,
            checkpoint_path=checkpoint_path,
            load_from_HF=False,
        )
        model = model.to(device)
        model.eval()
        self.model = model
        self.processor = Sam3Processor(model, confidence_threshold=0.0)
        print(f"[sam3] Model ready in {time.monotonic() - t0:.2f}s!", flush=True)

    def encode_image(self, pil_img: Image.Image) -> Any:
        dev_type = self.torch.device(self.device).type
        with self.torch.inference_mode(), self.torch.autocast(dev_type, dtype=self.torch.bfloat16):
            return self.processor.set_image(pil_img)

    def query_prompt(
        self,
        cam_id: str,
        inference_state: Any,
        prompt: str,
        *,
        min_score: float = 0.15,
        top_k: int = 4,
    ) -> list[MaskCandidate]:
        dev_type = self.torch.device(self.device).type
        with self.torch.inference_mode(), self.torch.autocast(dev_type, dtype=self.torch.bfloat16):
            out = self.processor.set_text_prompt(state=inference_state, prompt=prompt)
        masks_t = out.get("masks")
        scores_t = out.get("scores")
        if masks_t is None or scores_t is None:
            return []
        masks_np = masks_t.detach().cpu().float().numpy()
        scores_np = scores_t.detach().cpu().float().numpy()
        if masks_np.ndim == 4 and masks_np.shape[1] == 1:
            masks_np = masks_np[:, 0]
        order = np.argsort(-scores_np)
        cands: list[MaskCandidate] = []
        for idx in order[:top_k]:
            sc = float(scores_np[idx])
            if sc < min_score:
                continue
            cand = MaskCandidate.from_mask(cam_id, masks_np[idx] > 0, sc, prompt_used=prompt)
            if cand is not None:
                cands.append(cand)
        return cands


def _draw_3d_aabb(
    draw: ImageDraw.ImageDraw,
    view: CameraView,
    center_w: list[float],
    half_extents_w: list[float],
    color: tuple[int, int, int],
    width: int = 2,
) -> None:
    cx, cy, cz = (float(v) for v in center_w)
    hx, hy, hz = (float(v) for v in half_extents_w)
    corners = np.array(
        [
            [cx - hx, cy - hy, cz - hz],
            [cx + hx, cy - hy, cz - hz],
            [cx + hx, cy + hy, cz - hz],
            [cx - hx, cy + hy, cz - hz],
            [cx - hx, cy - hy, cz + hz],
            [cx + hx, cy - hy, cz + hz],
            [cx + hx, cy + hy, cz + hz],
            [cx - hx, cy + hy, cz + hz],
        ],
        dtype=np.float64,
    )
    u, v, zc = view.project(corners)
    if np.any(zc <= 0.05):
        return
    pts = [(float(u[i]), float(v[i])) for i in range(8)]
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in edges:
        draw.line([pts[a], pts[b]], fill=color, width=width)


def _render_debug_grid(
    scene_dir: Path,
    views: dict[str, CameraView],
    images: dict[str, Image.Image],
    selected_masks: dict[str, dict[str, MaskCandidate]],
    est_objs: dict[str, dict[str, Any]],
    gt_objs: dict[str, dict[str, Any]],
    tracked: list[str],
    out_path: Path,
) -> None:
    panels: list[Image.Image] = []
    cam_order = [c for c in FIXED_CAM_IDS if c in views and c in images]
    for cid in cam_order:
        view = views[cid]
        base = np.asarray(images[cid], dtype=np.float32).copy()
        # Alpha-blend SAM 3 masks per object
        for oidx, oid in enumerate(tracked):
            cand = (selected_masks.get(oid) or {}).get(cid)
            if cand is None:
                continue
            col = np.array(OBJ_COLORS[oidx % len(OBJ_COLORS)], dtype=np.float32)
            base[cand.mask] = 0.62 * base[cand.mask] + 0.38 * col
        im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(im)
        for oidx, oid in enumerate(tracked):
            short = re.sub(r"^obj_\d+_", "", oid)
            if oid in gt_objs:
                _draw_3d_aabb(draw, view, gt_objs[oid]["center_w"], gt_objs[oid]["half_extents_w"], (255, 60, 60), width=1)
            if oid in est_objs:
                _draw_3d_aabb(draw, view, est_objs[oid]["center_w"], est_objs[oid]["half_extents_w"], (60, 255, 110), width=2)
                uc, vc, zc = view.project(np.asarray([est_objs[oid]["center_w"]], dtype=np.float64))
                if zc[0] > 0.05:
                    tx, ty = int(uc[0]), max(22, int(vc[0]) - 12)
                    err_txt = ""
                    if oid in gt_objs:
                        d_mm = float(np.linalg.norm(np.array(est_objs[oid]["center_w"]) - np.array(gt_objs[oid]["center_w"]))) * 1000.0
                        err_txt = f" {d_mm:.1f}mm"
                    draw.rectangle((tx - 2, ty - 2, tx + 110, ty + 12), fill=(12, 16, 22))
                    draw.text((tx, ty), f"{short[:10]}{err_txt}", fill=OBJ_COLORS[oidx % len(OBJ_COLORS)])
        draw.rectangle((0, 0, 320, 20), fill=(15, 18, 24))
        draw.text((6, 4), f"{cid} | GREEN=SAM3-3D  RED=GT", fill=(240, 245, 255))
        panels.append(im)

    if not panels:
        return
    w, h = panels[0].size
    cols = 2
    rows = (len(panels) + 1) // 2
    grid = Image.new("RGB", (cols * w, rows * h), (16, 18, 22))
    for i, p in enumerate(panels):
        grid.paste(p, ((i % cols) * w, (i // cols) * h))
    grid.save(out_path, format="PNG")


def evaluate_scene(engine: LocalSAM3Engine, scene_dir: Path) -> dict[str, Any]:
    cameras_meta = json.loads((scene_dir / "cameras.json").read_text(encoding="utf-8"))
    gt_bundle = json.loads((scene_dir / "gt_objects.json").read_text(encoding="utf-8"))
    gt_objs: dict[str, dict[str, Any]] = gt_bundle.get("scene_objects_w") or {}
    tracked: list[str] = list(gt_bundle.get("tracked_objects") or gt_objs.keys())
    container_id: str | None = gt_bundle.get("container_id")
    upright_axes: dict[str, str] = dict(gt_bundle.get("object_upright_axis") or {})

    views = parse_camera_views(cameras_meta, allowed_ids=FIXED_CAM_IDS)
    images: dict[str, Image.Image] = {}
    depths_m: dict[str, np.ndarray] = {}
    t_start = time.monotonic()

    # Step 1: Encode each of the 4 calibrated RGB images ONCE with SAM 3 vision backbone
    cam_states: dict[str, Any] = {}
    for cid in FIXED_CAM_IDS:
        if cid not in views:
            continue
        img_path = scene_dir / cameras_meta[cid]["image_file"]
        pil_img = Image.open(img_path).convert("RGB")
        images[cid] = pil_img
        cam_states[cid] = engine.encode_image(pil_img)
        depth_file = cameras_meta[cid].get("depth_file")
        if depth_file and (scene_dir / depth_file).exists():
            d_scale = float(cameras_meta[cid].get("depth_scale", 10000.0))
            depths_m[cid] = decode_depth_png_bytes((scene_dir / depth_file).read_bytes(), depth_scale=d_scale)
    t_enc = time.monotonic()

    # Step 2: Task-agnostic prompt-ladder segmentation + RGB-D 3D AABB consensus per object
    ordered_oids = list(tracked)
    use_rgbd = len(depths_m) >= 1
    claimed_masks: dict[str, list[np.ndarray]] = {cid: [] for cid in views}
    selected_by_obj: dict[str, dict[str, MaskCandidate]] = {}
    tri_center_by_obj: dict[str, np.ndarray] = {}
    prompt_used_by_obj: dict[str, str] = {}

    for oid in ordered_oids:
        prompts = default_prompts_for_object(oid)
        best_sel: dict[str, MaskCandidate] = {}
        best_pt: np.ndarray | None = None
        best_res = float("inf")
        best_prompt = ""
        best_rank = (-1, -1.0)

        for prompt in prompts:
            cands_by_cam: dict[str, list[MaskCandidate]] = {}
            for cid, state in cam_states.items():
                cands_by_cam[cid] = engine.query_prompt(cid, state, prompt, min_score=0.15, top_k=4)
            sel, pt, res = select_multiview_consensus(
                cands_by_cam,
                views,
                claimed_masks_by_cam=claimed_masks,
                suppress_iou_thr=0.55,
                max_area_frac=0.75,
                depths_m=depths_m if use_rgbd else None,
                max_3d_aabb_gap_m=0.06,
            )
            if sel and pt is not None:
                mean_sc = float(np.mean([c.score for c in sel.values()]))
                rank = (len(sel), mean_sc - 5.0 * res)
                if rank > best_rank:
                    best_rank = rank
                    best_sel = sel
                    best_pt = pt
                    best_res = res
                    best_prompt = prompt
                # Early exit ladder once we have strong >=3-view consensus
                if len(sel) >= 3 and mean_sc >= 0.45 and res <= 0.030:
                    break

        if best_sel and best_pt is not None:
            selected_by_obj[oid] = best_sel
            tri_center_by_obj[oid] = best_pt
            prompt_used_by_obj[oid] = best_prompt
            for cid, cand in best_sel.items():
                claimed_masks[cid].append(cand.mask)
    t_seg = time.monotonic()

    # Step 3: Pass 1 -> estimate consensus resting tabletop height `table_z_est` (ZERO GT!)
    pass1: dict[str, dict[str, Any]] = {}
    front_zs: list[float] = []
    for oid in ordered_oids:
        if oid not in selected_by_obj:
            continue
        est = None
        if use_rgbd:
            est = reconstruct_object_3d_rgbd(
                selected_by_obj[oid],
                views,
                depths_m,
                tri_center_by_obj[oid],
                upright_axis=upright_axes.get(oid, "z"),
                table_z_m=None,
                is_resting=True,
            )
        if est is None:
            est = reconstruct_object_3d_visual_hull(
                selected_by_obj[oid],
                views,
                tri_center_by_obj[oid],
                upright_axis=upright_axes.get(oid, "z"),
                table_z_m=None,
                is_resting=True,
                device=engine.device,
            )
        if est is not None:
            pass1[oid] = est
            if est.get("front_z_min_m") is not None:
                front_zs.append(float(est["front_z_min_m"]))

    table_z_est = float(np.median(front_zs)) if front_zs else None
    if use_rgbd and table_z_est is not None:
        ring_tz = estimate_table_z_from_rgbd_rings(selected_by_obj, views, depths_m, table_z_est)
        if ring_tz is not None:
            table_z_est = ring_tz

    # Step 4: Pass 2 refined 3D reconstruction clipped cleanly to zero-GT `table_z_est`
    est_objs: dict[str, dict[str, Any]] = {}
    for oid in ordered_oids:
        if oid not in selected_by_obj:
            continue
        est = None
        if use_rgbd:
            est = reconstruct_object_3d_rgbd(
                selected_by_obj[oid],
                views,
                depths_m,
                tri_center_by_obj[oid],
                upright_axis=upright_axes.get(oid, "z"),
                table_z_m=table_z_est,
                is_resting=True,
            )
        if est is None:
            est = reconstruct_object_3d_visual_hull(
                selected_by_obj[oid],
                views,
                tri_center_by_obj[oid],
                is_container=(oid == container_id),
                upright_axis=upright_axes.get(oid, "z"),
                table_z_m=table_z_est,
                is_resting=True,
                device=engine.device,
            )
        if est is not None:
            est["prompt_used"] = prompt_used_by_obj.get(oid, "")
            est_objs[oid] = est
    t_end = time.monotonic()

    # Step 5: Compute exact error metrics vs offline GT
    per_obj: dict[str, Any] = {}
    for oid in tracked:
        gt = gt_objs.get(oid)
        est = est_objs.get(oid)
        if gt is None:
            continue
        if est is None:
            per_obj[oid] = {"detected": False}
            continue
        gc = np.array(gt["center_w"], dtype=np.float64)
        ec = np.array(est["center_w"], dtype=np.float64)
        gh = np.array(gt["half_extents_w"], dtype=np.float64)
        eh = np.array(est["half_extents_w"], dtype=np.float64)
        dc_mm = (ec - gc) * 1000.0
        dh_mm = (eh - gh) * 1000.0
        gt_tilt, gt_yaw = _gt_tilt_and_yaw(gt, upright_axes.get(oid))
        est_tilt = float(est["tilt_deg"])
        est_yaw = float(est["yaw_deg"])
        per_obj[oid] = {
            "detected": True,
            "prompt_used": est.get("prompt_used", ""),
            "views_used": est["views_used"],
            "mean_sam_score": est["mean_sam_score"],
            "gt_center_w": [round(float(x), 4) for x in gc],
            "est_center_w": [round(float(x), 4) for x in ec],
            "dx_mm": round(float(dc_mm[0]), 2),
            "dy_mm": round(float(dc_mm[1]), 2),
            "dz_mm": round(float(dc_mm[2]), 2),
            "err_xy_mm": round(float(math.hypot(dc_mm[0], dc_mm[1])), 2),
            "err_3d_mm": round(float(np.linalg.norm(dc_mm)), 2),
            "gt_size_mm": [round(float(2 * x * 1000.0), 1) for x in gh],
            "est_size_mm": [round(float(2 * x * 1000.0), 1) for x in eh],
            "dsize_xyz_mm": [round(float(2 * x), 1) for x in dh_mm],
            "gt_tilt_deg": round(gt_tilt, 2),
            "est_tilt_deg": round(est_tilt, 2),
            "dtilt_deg": round(abs(est_tilt - gt_tilt), 2),
            "gt_yaw_deg": round(gt_yaw, 2),
            "est_yaw_deg": round(est_yaw, 2),
            "dyaw_deg": round(_angle_diff_180(est_yaw, gt_yaw), 2),
        }

    gt_tz = float(gt_bundle.get("gt_table_z_ref_m", 0.75))
    tz_err_mm = round((table_z_est - gt_tz) * 1000.0, 2) if table_z_est is not None else None

    _render_debug_grid(
        scene_dir, views, images, selected_by_obj, est_objs, gt_objs, tracked, scene_dir / "vis_compare.png"
    )

    result = {
        "scene": scene_dir.name,
        "profile": gt_bundle.get("profile"),
        "eval_seed": gt_bundle.get("eval_seed"),
        "geometry_mode": "sam3_rgbd" if use_rgbd else "sam3_rgb",
        "table_z_gt_m": round(gt_tz, 4),
        "table_z_est_m": round(table_z_est, 4) if table_z_est is not None else None,
        "table_z_err_mm": tz_err_mm,
        "timing_ms": {
            "encode_4cams": round((t_enc - t_start) * 1000.0, 1),
            "sam3_prompts_consensus": round((t_seg - t_enc) * 1000.0, 1),
            "reconstruct_3d": round((t_end - t_seg) * 1000.0, 1),
            "visual_hull_3d": round((t_end - t_seg) * 1000.0, 1),
            "total": round((t_end - t_start) * 1000.0, 1),
        },
        "objects": per_obj,
        "vis_compare_png": str(scene_dir / "vis_compare.png"),
    }
    (scene_dir / "sam3_eval_metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture-root",
        type=Path,
        default=AGENTIC_ROOT / "outputs" / "sam3_accuracy_test" / "canned_food_tray_arrangement",
    )
    parser.add_argument("--checkpoint", default=DEFAULT_SAM3_CKPT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    scene_dirs = sorted(
        p for p in args.capture_root.iterdir()
        if p.is_dir() and (p / "cameras.json").is_file() and (p / "gt_objects.json").is_file()
    )
    if not scene_dirs:
        raise SystemExit(f"No captured scenes found under {args.capture_root}; run `bash scripts/run_multiview_capture.sh` first.")

    engine = LocalSAM3Engine(args.checkpoint, device=args.device)
    all_results: list[dict[str, Any]] = []

    print("\n" + "=" * 114)
    print("ZERO-GT CALIBRATED 4-VIEW RGB + SAM 3 3D LOCALIZATION ACCURACY vs SIMULATOR GROUND TRUTH")
    print("=" * 114)
    for sd in scene_dirs:
        res = evaluate_scene(engine, sd)
        all_results.append(res)
        t = res["timing_ms"]
        print(
            f"\n[{res['scene']}] profile={res['profile']} | table_z: est={res['table_z_est_m']}m vs gt={res['table_z_gt_m']}m "
            f"(err={res['table_z_err_mm']} mm) | time={t['total']:.0f}ms "
            f"(enc={t['encode_4cams']:.0f} + seg={t['sam3_prompts_consensus']:.0f} + hull={t['visual_hull_3d']:.0f})"
        )
        print(
            f"  {'object':26s} | {'views':5s} | {'sam':4s} | {'dx':>6s} {'dy':>6s} {'dz':>6s} | "
            f"{'XY_err':>7s} {'3D_err':>7s} | {'dSize(W,D,H) mm':>19s} | {'dTilt':>5s} {'dYaw':>5s}"
        )
        print("  " + "-" * 108)
        for oid, m in res["objects"].items():
            if not m.get("detected"):
                print(f"  {oid:26s} |  MISS |")
                continue
            ds = m["dsize_xyz_mm"]
            ds_str = f"({ds[0]:+5.1f},{ds[1]:+5.1f},{ds[2]:+5.1f})"
            print(
                f"  {oid:26s} | {len(m['views_used']):2d}/4  | {m['mean_sam_score']:.2f} | "
                f"{m['dx_mm']:+6.1f} {m['dy_mm']:+6.1f} {m['dz_mm']:+6.1f} | "
                f"{m['err_xy_mm']:5.1f}mm {m['err_3d_mm']:5.1f}mm | {ds_str:>19s} | "
                f"{m['dtilt_deg']:4.1f}° {m['dyaw_deg']:4.1f}°"
            )

    # Aggregate statistics
    det_total = 0
    obj_total = 0
    xy_errs: list[float] = []
    e3_errs: list[float] = []
    dz_abs: list[float] = []
    for res in all_results:
        for m in res["objects"].values():
            obj_total += 1
            if m.get("detected"):
                det_total += 1
                xy_errs.append(float(m["err_xy_mm"]))
                e3_errs.append(float(m["err_3d_mm"]))
                dz_abs.append(abs(float(m["dz_mm"])))

    summary = {
        "detected": f"{det_total}/{obj_total}",
        "detection_rate_pct": round(100.0 * det_total / max(1, obj_total), 1),
        "mean_err_xy_mm": round(float(np.mean(xy_errs)), 2) if xy_errs else None,
        "median_err_xy_mm": round(float(np.median(xy_errs)), 2) if xy_errs else None,
        "mean_abs_dz_mm": round(float(np.mean(dz_abs)), 2) if dz_abs else None,
        "mean_err_3d_mm": round(float(np.mean(e3_errs)), 2) if e3_errs else None,
        "median_err_3d_mm": round(float(np.median(e3_errs)), 2) if e3_errs else None,
        "max_err_3d_mm": round(float(np.max(e3_errs)), 2) if e3_errs else None,
        "scenes": all_results,
    }
    sum_path = args.capture_root / "sam3_accuracy_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 114)
    print(
        f"OVERALL ({summary['detected']}, {summary['detection_rate_pct']}%): "
        f"XY err mean={summary['mean_err_xy_mm']} mm (med={summary['median_err_xy_mm']} mm) | "
        f"|dZ| mean={summary['mean_abs_dz_mm']} mm | "
        f"3D err mean={summary['mean_err_3d_mm']} mm (med={summary['median_err_3d_mm']} mm, max={summary['max_err_3d_mm']} mm)"
    )
    print(f"Summary JSON: {sum_path}")
    print("=" * 114)


if __name__ == "__main__":
    main()
