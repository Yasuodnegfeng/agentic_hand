#!/usr/bin/env python3
"""Standalone Zero-GT Multi-View Calibrated RGB + SAM 3 3D Perception HTTP Server.

Runs inside the local SAM 3 PyTorch/CUDA venv (default `/mnt/hwdata/zly/GaP/open-robot-skills/tools/sam3/.venv`)
using the local SAM 3 checkpoint (`/mnt/hwdata/zly/GaP/sam3-weights/sam3.pt`).

Exposes a thread-safe localhost JSON-HTTP API so multiple parallel Bench2Dex
controllers (Python 3.14, pure stdlib) can share one warm SAM 3 GPU worker:
  - GET  /health    -> server readiness and counters
  - POST /localize  -> calibrated 4-view RGB PNGs + prompts -> 3D `scene_objects_w`

STRICTLY ZERO GROUND TRUTH: accepts ONLY raw RGB images, calibrated camera matrices,
open-vocabulary prompts, and optional temporal/FK priors.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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
DEFAULT_FIXED_CAMS = ["cam_overhead", "cam_chest", "cam_stereo_left", "cam_stereo_right"]
DEFAULT_WORKSPACE_BOUNDS = ((-1.50, 1.50), (-1.20, 1.50), (0.00, 2.20))

OBJ_COLORS: list[tuple[int, int, int]] = [
    (255, 190, 50),
    (60, 175, 255),
    (80, 235, 110),
    (245, 110, 235),
    (255, 115, 70),
    (120, 240, 240),
]


def default_prompts_for_object(oid: str) -> list[str]:
    """Pure task-agnostic fallback: derive open-vocabulary noun phrase from object ID."""
    cleaned = re.sub(r"^obj_\d+_", "", oid)
    cleaned = re.sub(r"_\d+$", "", cleaned)
    phrase = cleaned.replace("_", " ").replace("-", " ").strip()
    parts = [p for p in phrase.split() if p]
    out = [phrase] if phrase else [oid]
    if len(parts) >= 2:
        out.append(parts[-1])
    return out


class SAM3PerceptionService:
    """Thread-safe SAM 3 + GPU multi-view visual-hull localizer."""

    def __init__(self, checkpoint_path: str, device: str = "cuda") -> None:
        import torch
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.torch = torch
        self.device = device
        self.checkpoint_path = checkpoint_path
        self._gpu_lock = threading.Lock()
        self.requests_served = 0

        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        t0 = time.monotonic()
        print(f"[sam3-server] Loading SAM 3 checkpoint {checkpoint_path} on {device} ...", flush=True)
        model = build_sam3_image_model(
            enable_inst_interactivity=False,
            checkpoint_path=checkpoint_path,
            load_from_HF=False,
        )
        model = model.to(device)
        model.eval()
        self.model = model
        self.processor = Sam3Processor(model, confidence_threshold=0.0)
        print(f"[sam3-server] SAM 3 ready in {time.monotonic() - t0:.2f}s!", flush=True)

    def _encode_image(self, pil_img: Image.Image) -> Any:
        dev_type = self.torch.device(self.device).type
        with self.torch.inference_mode(), self.torch.autocast(dev_type, dtype=self.torch.bfloat16):
            return self.processor.set_image(pil_img)

    def _query_prompt(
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

    def localize(self, req: dict[str, Any]) -> dict[str, Any]:
        t0 = time.monotonic()
        raw_cams: dict[str, Any] = req.get("cameras") or {}
        tracked: list[str] = list(req.get("tracked_objects") or [])
        req_prompts: dict[str, list[str]] = dict(req.get("object_prompts") or {})
        upright_axes: dict[str, str] = dict(req.get("object_upright_axis") or {})
        prev_objects: dict[str, dict[str, Any]] = dict(req.get("prev_objects") or {})
        table_z_prior = req.get("table_z_prior_m")
        debug_save_path = req.get("debug_save_path")
        raw_ws = req.get("workspace_bounds")
        if (
            isinstance(raw_ws, (list, tuple))
            and len(raw_ws) == 3
            and all(isinstance(ax, (list, tuple)) and len(ax) == 2 for ax in raw_ws)
        ):
            ws_bounds = tuple((float(ax[0]), float(ax[1])) for ax in raw_ws)
        else:
            ws_bounds = DEFAULT_WORKSPACE_BOUNDS

        # Use all calibrated non-wrist pinhole views dynamically (task/rig agnostic)
        fixed_ids = [
            cid for cid, m in raw_cams.items()
            if not cid.startswith("__")
            and not cid.startswith("cam_wrist")
            and str(m.get("camera_model", "pinhole")).lower() == "pinhole"
        ]
        if len(fixed_ids) < 2:
            fixed_ids = [
                cid for cid, m in raw_cams.items()
                if not cid.startswith("__") and str(m.get("camera_model", "pinhole")).lower() == "pinhole"
            ]
        views = parse_camera_views(raw_cams, allowed_ids=fixed_ids)
        if len(views) < 1:
            return {"ok": False, "error": f"Need >=1 calibrated pinhole view, got {sorted(views.keys())}"}

        # Decode RGB + optional 16-bit metric depth PNGs outside GPU lock to maximize concurrency
        images: dict[str, Image.Image] = {}
        depths_m: dict[str, np.ndarray] = {}
        for cid in views:
            b64 = raw_cams[cid].get("rgb_png_b64")
            if not b64:
                continue
            images[cid] = Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
            db64 = raw_cams[cid].get("depth_png_b64")
            if db64:
                d_scale = float(raw_cams[cid].get("depth_scale", 10000.0))
                depths_m[cid] = decode_depth_png_bytes(base64.b64decode(db64), depth_scale=d_scale)
        views = {cid: v for cid, v in views.items() if cid in images}
        use_rgbd = len(depths_m) >= 1
        if len(views) < 2 and not use_rgbd:
            return {"ok": False, "error": "Need >=2 calibrated RGB views (or >=1 RGB-D view)"}

        t_dec = time.monotonic()

        with self._gpu_lock:
            self.requests_served += 1
            # Step 1: Encode each calibrated camera image ONCE
            cam_states: dict[str, Any] = {cid: self._encode_image(images[cid]) for cid in views}
            t_enc = time.monotonic()

            # Step 2: Pure task-agnostic 3-tier interaction order (zero container_id special cases):
            #   1) UNTOUCHED resting objects FIRST (strictly gated within 14 cm of prev),
            #   2) TOUCHED / JUST-RELEASED resting objects SECOND (e.g. just placed/nudged),
            #   3) HELD objects LAST (strictly gated within 18 cm of live palm FK).
            untouched_resting = [
                o for o in tracked
                if not bool((prev_objects.get(o) or {}).get("is_held", False))
                and not bool((prev_objects.get(o) or {}).get("near_any_hand", True))
                and bool((prev_objects.get(o) or {}).get("center_w"))
            ]
            touched_resting = [
                o for o in tracked
                if not bool((prev_objects.get(o) or {}).get("is_held", False))
                and o not in untouched_resting
            ]
            held_oids = [
                o for o in tracked
                if bool((prev_objects.get(o) or {}).get("is_held", False))
            ]
            ordered_oids = untouched_resting + touched_resting + held_oids
            claimed_masks: dict[str, list[np.ndarray]] = {cid: [] for cid in views}
            selected_by_obj: dict[str, dict[str, MaskCandidate]] = {}
            tri_center_by_obj: dict[str, np.ndarray] = {}
            prompt_used_by_obj: dict[str, str] = {}
            held_flags: dict[str, bool] = {}

            for oid in ordered_oids:
                prev = prev_objects.get(oid) or {}
                is_held = bool(prev.get("is_held", False))
                held_flags[oid] = is_held
                prev_c_raw = prev.get("center_w")
                prev_c = np.asarray(prev_c_raw, dtype=np.float64) if (prev_c_raw and len(prev_c_raw) == 3) else None
                near_hand = bool(prev.get("near_any_hand", True))

                # Pure interaction-based spatial gate (no task/container hardcoding)
                max_prev_d: float | None = None
                if prev_c is not None:
                    if is_held:
                        max_prev_d = 0.18
                    elif not near_hand:
                        max_prev_d = 0.14
                    else:
                        max_prev_d = 0.45

                # Build prompt ladder with last winning prompt first for fast 1-shot hits
                base_ladder = list(req_prompts.get(oid) or default_prompts_for_object(oid))
                win_p = prev.get("winning_prompt")
                prompts: list[str] = []
                if isinstance(win_p, str) and win_p:
                    prompts.append(win_p)
                for p in base_ladder:
                    if p not in prompts:
                        prompts.append(p)

                best_sel: dict[str, MaskCandidate] = {}
                best_pt: np.ndarray | None = None
                best_res = float("inf")
                best_prompt = ""
                best_rank = (-1, -1.0)

                max_pair_r = 0.065 if is_held else 0.055
                max_rec_r = 0.075 if is_held else 0.065
                ref_he = prev.get("rest_half_extents")

                for prompt in prompts:
                    cands_by_cam: dict[str, list[MaskCandidate]] = {}
                    for cid, state in cam_states.items():
                        cands_by_cam[cid] = self._query_prompt(cid, state, prompt, min_score=0.14, top_k=4)
                    sel, pt, res = select_multiview_consensus(
                        cands_by_cam,
                        views,
                        workspace_bounds=ws_bounds,
                        max_pair_residual_m=max_pair_r,
                        max_recruit_residual_m=max_rec_r,
                        claimed_masks_by_cam=claimed_masks,
                        suppress_iou_thr=0.55,
                        prev_center_w=prev_c,
                        max_prev_dist_m=max_prev_d,
                        max_area_frac=0.75,
                        depths_m=depths_m if use_rgbd else None,
                        max_3d_aabb_gap_m=0.06,
                        allow_single_view_rgbd=bool(use_rgbd and (is_held or near_hand)),
                        ref_half_extents=ref_he,
                        strict_size_gate=(not is_held),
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
                        if len(sel) >= 3 and mean_sc >= 0.42 and res <= 0.035:
                            break
                        if is_held and len(sel) >= 2 and mean_sc >= 0.45 and res <= 0.045:
                            break

                if best_sel and best_pt is not None:
                    selected_by_obj[oid] = best_sel
                    tri_center_by_obj[oid] = best_pt
                    prompt_used_by_obj[oid] = best_prompt
                    for cid, cand in best_sel.items():
                        claimed_masks[cid].append(cand.mask)
            t_seg = time.monotonic()

            # Step 3: Multi-view RGB-D point-cloud 3D reconstruction (preferred when depth maps
            # are provided; automatic fallback to pure-RGB visual hull + silhouette fitting).
            table_z_est: float | None = float(table_z_prior) if table_z_prior is not None else None
            if table_z_est is None:
                front_zs: list[float] = []
                for oid in ordered_oids:
                    if oid not in selected_by_obj or held_flags.get(oid, False):
                        continue
                    ref_he = (prev_objects.get(oid) or {}).get("rest_half_extents")
                    est1 = None
                    if use_rgbd:
                        est1 = reconstruct_object_3d_rgbd(
                            selected_by_obj[oid],
                            views,
                            depths_m,
                            tri_center_by_obj[oid],
                            upright_axis=upright_axes.get(oid, "z"),
                            table_z_m=None,
                            is_resting=True,
                            ref_half_extents=ref_he,
                        )
                    if est1 is None:
                        est1 = reconstruct_object_3d_visual_hull(
                            selected_by_obj[oid],
                            views,
                            tri_center_by_obj[oid],
                            upright_axis=upright_axes.get(oid, "z"),
                            table_z_m=None,
                            is_resting=True,
                            device=self.device,
                        )
                    if est1 is not None and est1.get("front_z_min_m") is not None:
                        front_zs.append(float(est1["front_z_min_m"]))
                if front_zs:
                    table_z_est = float(np.median(front_zs))
                    if use_rgbd:
                        resting_sel = {
                            oid: selected_by_obj[oid]
                            for oid in ordered_oids
                            if oid in selected_by_obj and not held_flags.get(oid, False)
                        }
                        ring_tz = estimate_table_z_from_rgbd_rings(resting_sel, views, depths_m, table_z_est)
                        if ring_tz is not None:
                            table_z_est = ring_tz

            scene_objs: dict[str, dict[str, Any]] = {}
            for oid in ordered_oids:
                if oid not in selected_by_obj:
                    continue
                is_held = held_flags.get(oid, False)
                ref_he = (prev_objects.get(oid) or {}).get("rest_half_extents")
                est = None
                if use_rgbd:
                    est = reconstruct_object_3d_rgbd(
                        selected_by_obj[oid],
                        views,
                        depths_m,
                        tri_center_by_obj[oid],
                        upright_axis=upright_axes.get(oid, "z"),
                        table_z_m=None if is_held else table_z_est,
                        is_resting=not is_held,
                        ref_half_extents=ref_he,
                    )
                if est is None:
                    est = reconstruct_object_3d_visual_hull(
                        selected_by_obj[oid],
                        views,
                        tri_center_by_obj[oid],
                        upright_axis=upright_axes.get(oid, "z"),
                        table_z_m=None if is_held else table_z_est,
                        is_resting=not is_held,
                        device=self.device,
                    )
                if est is not None:
                    est["prompt_used"] = prompt_used_by_obj.get(oid, "")
                    est["is_held_vis"] = is_held
                    scene_objs[oid] = est
            t_end = time.monotonic()
            if str(self.device).startswith("cuda") and self.torch.cuda.is_available():
                self.torch.cuda.empty_cache()

        if debug_save_path:
            try:
                _save_debug_overlay(views, images, selected_by_obj, scene_objs, tracked, Path(debug_save_path))
            except Exception:
                pass

        return {
            "ok": True,
            "geometry_mode": "sam3_rgbd" if use_rgbd else "sam3_rgb",
            "scene_objects_w": scene_objs,
            "table_z_m": round(table_z_est, 5) if table_z_est is not None else None,
            "timing_ms": {
                "decode": round((t_dec - t0) * 1000.0, 1),
                "encode_cams": round((t_enc - t_dec) * 1000.0, 1),
                "sam3_prompts": round((t_seg - t_enc) * 1000.0, 1),
                "reconstruct_3d": round((t_end - t_seg) * 1000.0, 1),
                "visual_hull_gpu": round((t_end - t_seg) * 1000.0, 1),
                "total": round((t_end - t0) * 1000.0, 1),
            },
        }


def _save_debug_overlay(
    views: dict[str, CameraView],
    images: dict[str, Image.Image],
    selected_masks: dict[str, dict[str, MaskCandidate]],
    est_objs: dict[str, dict[str, Any]],
    tracked: list[str],
    out_path: Path,
) -> None:
    panels: list[Image.Image] = []
    cam_order = [c for c in DEFAULT_FIXED_CAMS if c in views and c in images]
    for cid in cam_order:
        view = views[cid]
        base = np.asarray(images[cid], dtype=np.float32).copy()
        for oidx, oid in enumerate(tracked):
            cand = (selected_masks.get(oid) or {}).get(cid)
            if cand is None:
                continue
            col = np.array(OBJ_COLORS[oidx % len(OBJ_COLORS)], dtype=np.float32)
            base[cand.mask] = 0.62 * base[cand.mask] + 0.38 * col
        im = Image.fromarray(np.clip(base, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(im)
        for oidx, oid in enumerate(tracked):
            if oid not in est_objs:
                continue
            est = est_objs[oid]
            cx, cy, cz = est["center_w"]
            hx, hy, hz = est["half_extents_w"]
            corners = np.array(
                [
                    [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
                    [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
                    [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
                    [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
                ],
                dtype=np.float64,
            )
            u, v, zc = view.project(corners)
            if not np.any(zc <= 0.05):
                pts = [(float(u[i]), float(v[i])) for i in range(8)]
                col = OBJ_COLORS[oidx % len(OBJ_COLORS)]
                for a, b in ((0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)):
                    draw.line([pts[a], pts[b]], fill=col, width=2)
                uc, vc, zcc = view.project(np.array([[cx, cy, cz]], dtype=np.float64))
                if zcc[0] > 0.05:
                    short = re.sub(r"^obj_\d+_", "", oid)[:12]
                    draw.text((int(uc[0]), max(20, int(vc[0]) - 10)), short, fill=col)
        draw.rectangle((0, 0, 220, 18), fill=(15, 18, 24))
        draw.text((6, 3), f"{cid} | SAM3-3D (Zero-GT)", fill=(240, 245, 255))
        panels.append(im)
    if not panels:
        return
    w, h = panels[0].size
    grid = Image.new("RGB", (2 * w, ((len(panels) + 1) // 2) * h), (16, 18, 22))
    for i, p in enumerate(panels):
        grid.paste(p, ((i % 2) * w, (i // 2) * h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path, format="PNG")


def make_handler(service: SAM3PerceptionService):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, code: int, obj: dict[str, Any]) -> None:
            raw = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path.rstrip("/") == "/health":
                self._send_json(
                    200,
                    {
                        "ok": True,
                        "model": "sam3",
                        "device": service.device,
                        "checkpoint": service.checkpoint_path,
                        "requests_served": service.requests_served,
                    },
                )
            else:
                self._send_json(404, {"ok": False, "error": "not found"})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/localize":
                self._send_json(404, {"ok": False, "error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                req = json.loads(body.decode("utf-8"))
                resp = service.localize(req)
                self._send_json(200 if resp.get("ok") else 400, resp)
            except Exception as exc:
                traceback.print_exc()
                self._send_json(500, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19190)
    parser.add_argument("--checkpoint", default=DEFAULT_SAM3_CKPT)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    service = SAM3PerceptionService(args.checkpoint, device=args.device)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    print(f"[sam3-server] Listening on http://{args.host}:{args.port} (endpoints: /health, /localize)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("[sam3-server] Shutting down.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
