#!/usr/bin/env python3
"""Bench2Dex Isaac Sim "hardware endpoint" for the Agentic Hand controller.

This process plays the role of the physical UR5 + ShadowHand. It only exposes
what a real robot exposes over its SDK:
  * encoder joint angles / limits, last commanded targets
  * 15 phalange + palm contact forces (PhysX ContactSensor, same as vt_magic)
  * robot-FK palm pose, fingertip positions, palm Jacobian (kinematic model)
  * wrist + chest/stereo camera RGB with calibrated intrinsics/extrinsics
  * an RGB-D object-localizer stub (object AABB) used ONLY by the Harness
and accepts hardware SDK frames (active-DOF position targets + per-finger
firmware force limits). Benchmark judging (lift >= 10 cm held 5 s, same as
vt_magic ``update_lift_hold``) happens here and is reported in receipts.

Must run inside the Bench2Dex Isaac Lab runtime, see ``scripts/launch_sim_server.sh``.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import traceback
import zlib
from pathlib import Path

AGENTIC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENTIC_ROOT))

from agentic_hand.perception import compose_annotated_dual_view_png  # noqa: E402
from agentic_hand.protocol import HardwareRPCServer  # noqa: E402
from agentic_hand.sdk_spec import (  # noqa: E402
    CONTACT_PHALANGES,
    FOUR_FINGER_JOINTS,
    HardwareObservation,
    LEFT_ARM_WRIST_JOINTS,
    LEFT_CONTACT_PHALANGES,
    LEFT_FOUR_FINGER_JOINTS,
    LEFT_HAND_ACTIVE_JOINTS,
    LEFT_THUMB_JOINTS,
    RIGHT_ARM_WRIST_JOINTS,
    RIGHT_HAND_ACTIVE_JOINTS,
    THUMB_JOINTS,
)

FINGER_JOINTS = {"thumb": THUMB_JOINTS, **FOUR_FINGER_JOINTS}
LEFT_FINGER_JOINTS = {"thumb": LEFT_THUMB_JOINTS, **LEFT_FOUR_FINGER_JOINTS}
FINGERTIP_LINKS = {"thumb": "thdistal", "index": "ffdistal", "middle": "mfdistal", "ring": "rfdistal", "little": "lfdistal"}
LEFT_FINGERTIP_LINKS = {k: f"l_{v}" for k, v in FINGERTIP_LINKS.items()}
FINGERTIP_OFFSETS_M = {"thumb": (0.0, 0.0, 0.0275), "index": (0.0, 0.0, 0.026), "middle": (0.0, 0.0, 0.026),
                       "ring": (0.0, 0.0, 0.026), "little": (0.0, 0.0, 0.026)}
PASSIVE_ZERO_JOINTS = ("THJ3", "LFJ5")
LEFT_PASSIVE_ZERO_JOINTS = ("l_THJ3", "l_LFJ5")
ROBOT_KEY = "multi_ur5_shadow_hand_with_flange"


def encode_png(rgb) -> bytes:
    """Encode an HxWx3 uint8 array as PNG (Pillow if present, zlib fallback)."""
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb[..., :3]).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        h, w = rgb.shape[:2]
        raw = b"".join(b"\x00" + rgb[y, :, :3].tobytes() for y in range(h))

        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def encode_depth_png(depth_m, scale: float = 10000.0) -> bytes:
    """Encode an HxW float32 metric depth map (meters) as a lossless 16-bit PNG.

    Default `scale=10000.0` stores 0.1 mm units covering (0, 6.5535 m]; invalid /
    non-finite / out-of-range pixels are stored as 0.
    """
    import numpy as np

    d = np.asarray(depth_m, dtype=np.float32)
    if d.ndim == 3 and d.shape[-1] == 1:
        d = d[..., 0]
    valid = np.isfinite(d) & (d > 0.0) & (d < (65534.5 / float(scale)))
    u16 = np.zeros(d.shape, dtype=np.uint16)
    u16[valid] = np.clip(np.rint(d[valid] * float(scale)), 1.0, 65535.0).astype(np.uint16)
    try:
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(u16, mode="I;16").save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        h, w = u16.shape[:2]
        be = u16.astype(">u2")
        raw = b"".join(b"\x00" + be[y].tobytes() for y in range(h))

        def chunk(tag, data):
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 0, 0, 0, 0))
                + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


class SimHardware:
    def __init__(self, cfg: dict, task_cfg: dict, bench_root: Path, device: str) -> None:
        import numpy as np
        import torch
        import isaaclab.sim as sim_utils
        from isaaclab.sensors import ContactSensor, ContactSensorCfg
        from pxr import Usd, UsdPhysics

        from build.scene_builder import build_scene
        from collector.cameras import CameraRig
        from collector.config import load_collect_config
        from policy.vt_magic.selection import single_object_scene
        from utils.episode_runtime import initialize_scene_runtime_state
        from utils.runtime_helpers import write_articulation_targets
        from utils.usd_prims import get_current_stage_compat

        self.np, self.torch = np, torch
        self._write_articulation_targets = write_articulation_targets
        self.cfg = cfg
        srv = cfg.get("sim_server", {})
        self.dt = float(srv.get("physics_dt_s", 0.01))
        self.contact_thr = float(cfg.get("verify", {}).get("contact_active_threshold_n", 0.02))
        self.perception_cfg = cfg.get("perception", {})
        self.perception_mode = str(
            cfg.get("_perception_mode")
            or os.environ.get("AGENTIC_PERCEPTION_MODE")
            or self.perception_cfg.get("mode", "sim_gt")
        ).strip().lower()
        if self.perception_mode not in ("sim_gt", "sam3_multiview"):
            raise ValueError(f"Unsupported perception_mode={self.perception_mode!r}; expected 'sim_gt' or 'sam3_multiview'")
        self.tactile_mode = str(
            cfg.get("_tactile_mode")
            or os.environ.get("AGENTIC_TACTILE_MODE")
            or srv.get("tactile_mode", "unfiltered_net")
        ).strip().lower()
        if self.tactile_mode not in ("unfiltered_net", "filtered_objects"):
            raise ValueError(f"Unsupported tactile_mode={self.tactile_mode!r}; expected 'unfiltered_net' or 'filtered_objects'")
        self.step_index = 0
        self.sim_time = 0.0
        vid_cfg = cfg.get("video", {})
        self.full_scene = bool(task_cfg.get("full_scene", False))
        override_fps = int(cfg.get("_video_fps") or 0)
        self.video_fps = override_fps if override_fps > 0 else int(vid_cfg.get("fps", 20))
        override_stride = int(cfg.get("_video_stride") or 0)
        default_stride = 25 if self.full_scene else max(1, int(vid_cfg.get("step_stride", max(1, round(1.0 / (self.video_fps * self.dt))))))
        self.video_stride = override_stride if override_stride > 0 else max(1, default_stride)
        self._video_step_counter = 0
        self._record_video = False
        self._video_frames_rgb: list[bytes] = []
        self._video_size: tuple[int, int] = (968, 560)
        self._hud: dict = {"round_idx": 0, "stage": "init", "palm_action": "stay", "thumb_role": "-", "finger_roles": {}}

        physx = sim_utils.PhysxCfg(
            gpu_max_rigid_contact_count=2**16, gpu_max_rigid_patch_count=2**14,
            gpu_found_lost_pairs_capacity=2**16, gpu_found_lost_aggregate_pairs_capacity=2**16,
            gpu_total_aggregate_pairs_capacity=2**16, gpu_collision_stack_size=2**22,
            gpu_heap_capacity=2**24, gpu_temp_buffer_capacity=2**22,
        )
        # Keep render_interval large so pure physics substeps do not trigger RTX
        # raytracing; _capture_cameras() explicitly calls sim.render() when needed.
        self.sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=self.dt, render_interval=100000, device=device, physx=physx)
        )
        if not cfg.get("_headless", True):
            self.sim.set_camera_view([0.0, 0.0, 2.20], [0.0, 0.0, 0.82])

        self.full_scene = bool(task_cfg.get("full_scene", False))
        self.bimanual = bool(task_cfg.get("bimanual", False))
        self.official_evaluator_name = str(task_cfg.get("official_evaluator") or "")
        self.tracked_object_ids: list[str] = list(task_cfg.get("tracked_objects") or [task_cfg["object_id"]])

        if self.full_scene:
            import yaml

            scene_path = (bench_root / task_cfg["scene_yaml"]).resolve()
            with scene_path.open("r", encoding="utf-8") as fh:
                scene = yaml.safe_load(fh)
            self.obj_id = task_cfg["object_id"]
            task_dir = scene_path.parent
        else:
            # Same single-object tabletop isolation as the vt_magic reproduction.
            scene_selector: dict = {"object": {"scene": task_cfg["scene_yaml"], "id": task_cfg["object_id"]}}
            if task_cfg.get("object_position_m") is not None:
                scene_selector["object_position_m"] = list(task_cfg["object_position_m"])
            scene, self.obj_id, task_dir = single_object_scene(scene_selector)
        anchor_hdf5 = cfg.get("_anchor_hdf5")
        gen_profile_raw = str(cfg.get("_generalization_profile") or "").strip().lower()
        profile_map = {
            "": "",
            "none": "none",
            "spat": "cov_only",
            "cov": "cov_only",
            "cov_only": "cov_only",
            "vis": "inv_only",
            "inv": "inv_only",
            "inv_only": "inv_only",
            "full": "inv_cov",
            "inv_cov": "inv_cov",
            "inv+cov": "inv_cov",
        }
        if gen_profile_raw not in profile_map:
            raise ValueError(f"Unsupported --generalization-profile: {gen_profile_raw!r}")
        gen_profile = profile_map[gen_profile_raw] or ("none" if anchor_hdf5 else "")
        eval_seed = int(cfg.get("_eval_seed", 413))
        # Server-authoritative scene identity (actual profile/split/seed), reported to controllers via RPC so that
        # dev/test isolation is certified from the simulator itself rather than controller labels or directory names.
        self.scene_identity: dict = {
            "generalization_profile": gen_profile or "none",
            "generalization_split": None,
            "requested_split": str(cfg.get("_generalization_split") or "auto").strip().lower(),
            "eval_seed": eval_seed,
            "anchor_hdf5": Path(anchor_hdf5).name if anchor_hdf5 else None,
            "tactile_mode": str(cfg.get("_tactile_mode") or ""),
        }
        cam_gen_sample: dict | None = None
        if self.full_scene and gen_profile:
            import copy
            import h5py
            import yaml as _yaml
            from build import (
                collect_task_asset_codes,
                dict_to_generalization_sample,
                merge_generalization_samples,
                merge_scene_generalization_overrides,
                parse_scene_generalization_config,
                sample_scene_generalization,
                scene_generalization_sample_to_dict,
            )
            from build.generalization import _find_dataset_root, resolve_sample_paths
            from utils.seed_policy import seed_everything

            # Build official generalization_cfg matching Bench2Dex/run_policy.py L235-290 & L1735-1748
            gen_cfg_path = (bench_root / "configs/scene/generalization.yaml").resolve()
            with gen_cfg_path.open("r", encoding="utf-8") as fh:
                raw_gen_base = _yaml.safe_load(fh) or {}

            def _mp(root_d: dict, *ks: str) -> dict:
                c = root_d
                for k in ks:
                    nxt = c.get(k)
                    if not isinstance(nxt, dict):
                        nxt = {}
                        c[k] = nxt
                    c = nxt
                return c

            overrides = scene.get("generalization") or scene.get("generalization_overrides")

            def _build_profile_gen_cfg(
                *, enable_inv: bool, enable_cov: bool, split: str
            ) -> object:
                rg_copy = copy.deepcopy(raw_gen_base)
                bg_m = _mp(rg_copy, "appearance", "background")
                ts_m = _mp(rg_copy, "appearance", "table_surface")
                lt_m = _mp(rg_copy, "appearance", "light")
                op_m = _mp(rg_copy, "spatial", "object_pose")
                th_m = _mp(rg_copy, "spatial", "table_height")
                cm_m = _mp(rg_copy, "spatial", "camera")
                cl_m = _mp(rg_copy, "clutter", "tabletop")
                inv_axes = [bg_m, ts_m, lt_m, cl_m, cm_m]
                cov_axes = [op_m, th_m]
                rg_copy["asset_split"] = split
                for m in inv_axes:
                    m["enabled"] = bool(enable_inv)
                    if enable_inv:
                        m["asset_split"] = split
                for m in cov_axes:
                    m["enabled"] = bool(enable_cov)
                if enable_cov:
                    op_m["position_jitter_cm"] = 2.0
                    op_m["yaw_jitter_deg"] = 10.0
                    th_m["offset_m_range"] = [-0.05, 0.05]
                if overrides:
                    rg_copy = merge_scene_generalization_overrides(rg_copy, overrides)
                return parse_scene_generalization_config(rg_copy, config_path=str(gen_cfg_path))

            req_split = str(cfg.get("_generalization_split") or "auto").strip().lower()
            if req_split in ("seen", "unseen"):
                active_split = req_split
            else:
                active_split = "unseen" if gen_profile in ("inv_only", "cov_only", "inv_cov") else "seen"
            self.scene_identity["generalization_split"] = active_split
            gen_cfg = _build_profile_gen_cfg(
                enable_inv=gen_profile in ("inv_only", "inv_cov"),
                enable_cov=gen_profile in ("cov_only", "inv_cov"),
                split=active_split,
            )

            anchor_sample = None
            if anchor_hdf5:
                with h5py.File(str(anchor_hdf5), "r") as hf:
                    raw_s = hf["meta/scene_generalization_sample"][()]
                    anchor_json = json.loads(raw_s.decode() if isinstance(raw_s, bytes) else str(raw_s))
                anchor_json = resolve_sample_paths(anchor_json, _find_dataset_root(str(bench_root)))
                anchor_sample = dict_to_generalization_sample(anchor_json)

            seed_everything(eval_seed, torch_enabled=False)
            task_codes = collect_task_asset_codes(scene)
            if anchor_sample is not None:
                if gen_profile == "none":
                    final_sample = copy.deepcopy(anchor_sample)
                elif gen_profile in ("cov_only", "inv_only"):
                    fresh = sample_scene_generalization(
                        gen_cfg,
                        enabled=True,
                        task_asset_codes=task_codes,
                        asset_split=active_split,
                        available_robot_keys=[ROBOT_KEY],
                    )
                    rg = {"object_pose", "table_height"} if gen_profile == "cov_only" else {
                        "background", "table_surface", "light", "clutter", "camera"
                    }
                    final_sample = merge_generalization_samples(copy.deepcopy(anchor_sample), fresh, rg)
                else:
                    final_sample = sample_scene_generalization(
                        gen_cfg,
                        enabled=True,
                        task_asset_codes=task_codes,
                        asset_split=active_split,
                        available_robot_keys=[ROBOT_KEY],
                    )
            else:
                # No local anchor HDF5 for this task: synthesize a deterministic `seen`-split visual
                # scene for `none` / `cov_only` (matching Bench2Dex's anchor visual distribution so
                # tabletop textures, iTHOR rooms, lighting, and clutter vary across episodes), and
                # use `active_split` (`unseen` for test, `seen` for dev evolution) for `vis` / `full`.
                if gen_profile in ("none", "cov_only"):
                    seen_vis_cfg = _build_profile_gen_cfg(enable_inv=True, enable_cov=False, split="seen")
                    synth_anchor = sample_scene_generalization(
                        seen_vis_cfg,
                        enabled=True,
                        task_asset_codes=task_codes,
                        asset_split="seen",
                        available_robot_keys=[ROBOT_KEY],
                    )
                    if gen_profile == "none":
                        final_sample = synth_anchor
                        gen_cfg = seen_vis_cfg
                    else:
                        seed_everything(eval_seed + 100000, torch_enabled=False)
                        fresh_cov = sample_scene_generalization(
                            gen_cfg,
                            enabled=True,
                            task_asset_codes=task_codes,
                            asset_split=active_split,
                            available_robot_keys=[ROBOT_KEY],
                        )
                        final_sample = merge_generalization_samples(
                            copy.deepcopy(synth_anchor), fresh_cov, {"object_pose", "table_height"}
                        )
                else:
                    final_sample = sample_scene_generalization(
                        gen_cfg,
                        enabled=True,
                        task_asset_codes=task_codes,
                        asset_split=active_split,
                        available_robot_keys=[ROBOT_KEY],
                    )
            final_sample.robot_key = ROBOT_KEY
            sample_json = scene_generalization_sample_to_dict(final_sample)
            sample_json = resolve_sample_paths(sample_json, _find_dataset_root(str(bench_root)))
            # Strip legacy HDR light when usd_scene_light is active (matches run_policy.py L2075)
            if isinstance(sample_json.get("appearance"), dict):
                sample_json["appearance"].pop("light", None)

            # Gracefully disable any visual/clutter assets not installed on disk while keeping all physical axes active
            skipped_assets: list[str] = []
            app_s = sample_json.get("appearance") or {}
            bg_s = app_s.get("background") or {}
            if bg_s.get("enabled") and bg_s.get("asset_uri") and not os.path.exists(str(bg_s["asset_uri"])):
                bg_s["enabled"] = False
                if isinstance(app_s.get("usd_scene_light"), dict):
                    app_s["usd_scene_light"]["enabled"] = False
                skipped_assets.append(f"bg:{bg_s.get('asset_id')}")
            ts_s = app_s.get("table_surface") or {}
            if ts_s.get("enabled") and ts_s.get("asset_uri") and not os.path.exists(str(ts_s["asset_uri"])):
                ts_s["enabled"] = False
                skipped_assets.append(f"surf:{ts_s.get('asset_id')}")
            cl_s = (sample_json.get("clutter") or {}).get("tabletop") or {}
            if cl_s.get("enabled") and isinstance(cl_s.get("assets"), list):
                kept = [a for a in cl_s["assets"] if a.get("uri") and os.path.exists(str(a["uri"]))]
                if len(kept) < len(cl_s["assets"]):
                    skipped_assets.append(f"clutter({len(cl_s['assets'])-len(kept)} missing)")
                cl_s["assets"] = kept
                cl_s["count"] = len(kept)
                if not kept:
                    cl_s["enabled"] = False

            final_sample = dict_to_generalization_sample(sample_json)
            final_sample.robot_key = ROBOT_KEY
            cam_gen_sample = sample_json
            bg_id = bg_s.get("asset_id")
            surf_id = ts_s.get("asset_id")
            th_off = ((sample_json.get("spatial") or {}).get("table_height") or {}).get("height_offset_m", 0.0)
            cl_names = [a.get("name") for a in (cl_s.get("assets") or [])]
            self.scene_identity.update({
                "table_height_offset_m": float(th_off),
                "background_asset": bg_id,
                "surface_asset": surf_id,
                "clutter_assets": cl_names,
            })
            print(
                f"[sim-init] Official Bench2Dex profile={gen_profile} seed={eval_seed} "
                f"anchor={Path(anchor_hdf5).name if anchor_hdf5 else 'none'} "
                f"(table_h={float(th_off)*100:+.2f}cm, bg={bg_id}, surf={surf_id}, clutter={cl_names}"
                + (f", skipped_uninstalled={skipped_assets}" if skipped_assets else "")
                + ")",
                flush=True,
            )
            self.runtime = build_scene(
                scene,
                str(task_dir),
                generalization_enabled=True,
                generalization_cfg=gen_cfg,
                generalization_sample=final_sample,
                robot_key=ROBOT_KEY,
            )
        else:
            self.runtime = build_scene(scene, str(task_dir), robot_key=ROBOT_KEY)
        self.objects = self.runtime["interactive_objects"]
        stage = get_current_stage_compat()
        robot_root = self.runtime["robot_pose"]["prim_path"]
        robot_bodies: dict[str, list[str]] = {}
        for prim in Usd.PrimRange(stage.GetPrimAtPath(robot_root)):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                robot_bodies.setdefault(prim.GetName(), []).append(str(prim.GetPath()))

        # Optional object-body whitelist (used ONLY in legacy `filtered_objects` baseline mode).
        # Default `unfiltered_net` reads true full physical contact force (`net_forces_w`) with ZERO
        # simulator object-identity filtering.
        filter_bodies: list[str] = []
        if self.tactile_mode == "filtered_objects":
            if self.full_scene:
                for oid, oroot in self.runtime["object_prim_paths"].items():
                    for p in Usd.PrimRange(stage.GetPrimAtPath(oroot)):
                        if p.HasAPI(UsdPhysics.RigidBodyAPI):
                            filter_bodies.append(str(p.GetPath()))
            else:
                obj_root = self.runtime["object_prim_paths"][self.obj_id]
                filter_bodies = [str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath(obj_root))
                                 if p.HasAPI(UsdPhysics.RigidBodyAPI)]

        wanted = {
            self.perception_cfg.get("wrist_camera_id", "cam_wrist_right"),
            self.perception_cfg.get("external_camera_id", "cam_stereo_left"),
        }
        if self.bimanual:
            wanted.add("cam_wrist_left")
        if self.perception_mode == "sam3_multiview":
            mv_cams = self.perception_cfg.get(
                "multiview_cameras",
                ["cam_overhead", "cam_chest", "cam_stereo_left", "cam_stereo_right"],
            )
            for mc in mv_cams:
                wanted.add(str(mc))
        for extra_cam in self.perception_cfg.get("extra_cameras") or []:
            wanted.add(str(extra_cam))
        collect_cfg = load_collect_config(str(bench_root / "configs/collect/default.yaml"), robot_key=ROBOT_KEY)
        cams = [c for c in collect_cfg.cameras if c.camera_id in wanted]
        self.enable_depth = bool(
            self.perception_mode == "sam3_multiview"
            or cfg.get("_enable_depth")
            or self.perception_cfg.get("enable_depth", False)
        )
        print(
            f"[sim-init] perception_mode={self.perception_mode} | enable_depth={self.enable_depth} "
            f"| spawning cameras: {[c.camera_id for c in cams]}"
            + (" (STRICT ZERO OBJECT GT ON WIRE)" if self.perception_mode == "sam3_multiview" else ""),
            flush=True,
        )
        self.camera_rig = CameraRig(self.sim, cams, enable_rgb=True, enable_depth=self.enable_depth,
                                    robot_articulation=self.objects["global_robot"],
                                    camera_generalization_sample=cam_gen_sample)

        self.sensors = {}
        sensor_links = [l for links in CONTACT_PHALANGES.values() for l in links] + ["palm"]
        if self.bimanual:
            sensor_links += [l for links in LEFT_CONTACT_PHALANGES.values() for l in links] + ["l_palm"]
        print(
            f"[sim-init] tactile_mode={self.tactile_mode}"
            + (
                " (UNFILTERED physical net_forces_w — ZERO object-identity whitelist)"
                if self.tactile_mode == "unfiltered_net"
                else f" (legacy filtered_objects: {len(filter_bodies)} rigid bodies)"
            ),
            flush=True,
        )
        for link in sensor_links:
            paths = robot_bodies.get(link, [])
            if len(paths) != 1:
                raise RuntimeError(f"Expected one rigid body for {link}, found {paths}")
            sim_utils.activate_contact_sensors(paths[0], stage=stage)
            if self.tactile_mode == "unfiltered_net":
                self.sensors[link] = ContactSensor(ContactSensorCfg(prim_path=paths[0]))
            else:
                self.sensors[link] = ContactSensor(ContactSensorCfg(prim_path=paths[0], filter_prim_paths_expr=filter_bodies))

        print("[sim-init] resetting scene runtime state...", flush=True)
        groups, self.controlled, _, _, self.hold_targets = initialize_scene_runtime_state(
            sim=self.sim, physics_dt=self.dt, interactive_objects=self.objects,
            object_prim_paths=self.runtime.get("object_prim_paths", {}),
            object_display_colors=self.runtime.get("object_display_colors", {}),
            collector=None, app_running_state_fn=lambda: True,
        )
        self.robot = groups.robot_articulation
        self.obj = self.objects[self.obj_id]
        for sensor in self.sensors.values():
            sensor.reset()
        self.camera_rig.set_robot_articulation(self.robot)
        self.camera_rig.initialize_after_reset()
        print("[sim-init] warming up camera rig...", flush=True)
        for _ in range(5):
            self.sim.render()
        print("[sim-init] camera rig ready!", flush=True)

        names = list(self.robot.data.joint_names)
        self.joint_names = list(RIGHT_HAND_ACTIVE_JOINTS) + (list(LEFT_HAND_ACTIVE_JOINTS) if self.bimanual else [])
        self.ids = [names.index(n) for n in self.joint_names]
        self.col = {n: i for i, n in enumerate(self.joint_names)}
        passive_list = list(PASSIVE_ZERO_JOINTS) + (list(LEFT_PASSIVE_ZERO_JOINTS) if self.bimanual else [])
        self.passive_ids = [names.index(n) for n in passive_list if n in names]
        self.arm_ids = [names.index(n) for n in RIGHT_ARM_WRIST_JOINTS]
        self.left_arm_ids = [names.index(n) for n in LEFT_ARM_WRIST_JOINTS] if self.bimanual else []
        body_names = list(self.robot.data.body_names)
        self.palm_body = body_names.index("palm")
        self.tip_bodies = {f: body_names.index(l) for f, l in FINGERTIP_LINKS.items()}
        self.left_palm_body = body_names.index("l_palm") if self.bimanual else -1
        self.left_tip_bodies = {f: body_names.index(l) for f, l in LEFT_FINGERTIP_LINKS.items()} if self.bimanual else {}

        print("[sim-init] configuring finger drives...", flush=True)
        finger_ids = [names.index(j) for joints in FINGER_JOINTS.values() for j in joints]
        if self.bimanual:
            finger_ids += [names.index(j) for joints in LEFT_FINGER_JOINTS.values() for j in joints]
        n_f = len(finger_ids)
        dev = self.robot.data.joint_pos.device
        self.finger_ids = list(finger_ids)
        self.lock_thumb_j5 = False
        # Finger PD drives: by default keep Bench2Dex native ShadowHand actuators
        # (robots/multi_ur5_shadow_hand_with_flange.py: stiffness=800, damping=40, effort=400).
        # Only override when finger_kp/kd/effort are explicitly set (non-null) in the config.
        if srv.get("finger_kp") is not None:
            self.robot.write_joint_stiffness_to_sim(torch.full((1, n_f), float(srv["finger_kp"]), device=dev), joint_ids=finger_ids)
        if srv.get("finger_kd") is not None:
            self.robot.write_joint_damping_to_sim(torch.full((1, n_f), float(srv["finger_kd"]), device=dev), joint_ids=finger_ids)
        if srv.get("finger_effort_nm") is not None:
            self.robot.write_joint_effort_limit_to_sim(torch.full((1, n_f), float(srv["finger_effort_nm"]), device=dev), joint_ids=finger_ids)

        self.default_q = self.robot.data.default_joint_pos.clone()
        ready = srv.get("ready_arm_joint_pos_rad") or {}
        for n, v in ready.items():
            self.default_q[0, names.index(n)] = float(v)
        if self.bimanual:
            left_ready = srv.get("left_ready_arm_joint_pos_rad") or {}
            for n, v in left_ready.items():
                if n in names:
                    self.default_q[0, names.index(n)] = float(v)
        self.robot.write_joint_state_to_sim(self.default_q, torch.zeros_like(self.default_q))
        self.hold_targets[id(self.robot)] = self.default_q.clone()
        self.cmd = self.default_q[0, self.ids].clone()

        n_settle = max(1, round(self.runtime.get("settle_steps", 60) * 0.01 / self.dt))
        print(f"[sim-init] running {n_settle} settle steps...", flush=True)
        for s_idx in range(n_settle):
            self._step(trace_first=(s_idx == 0))
        print("[sim-init] physics settle done!", flush=True)
        self.obj_nominal_pose = self.obj.data.root_pose_w.clone()
        self.nominal_object_poses = {
            oid: o.data.root_pose_w.clone()
            for oid, o in self.objects.items() if oid != "global_robot"
        }
        self.nominal_object_joints = {
            oid: o.data.joint_pos.clone()
            for oid, o in self.objects.items() if oid != "global_robot" and hasattr(o.data, "joint_pos")
        }
        self.obj_z0 = float(self.obj.data.root_com_pos_w[0, 2])
        self.step_index = 0
        self.sim_time = 0.0
        lo, hi = (np.asarray(v, dtype=np.float64) for v in self.runtime["asset_local_bbox"][self.obj_id])
        self.bbox_local = (lo, hi)
        self.all_bboxes_local = {
            oid: tuple(np.asarray(v, dtype=np.float64) for v in b)
            for oid, b in (self.runtime.get("asset_local_bbox") or {}).items()
        }

    # ------------------------------------------------------------------ physics
    def _step(self, *, trace_first: bool = False) -> None:
        if not self.sim.is_playing():
            self.sim.play()
        for hook in self.runtime["robot_runtime"]["pre_step_hooks"]:
            hook()
        target = self.hold_targets.get(id(self.robot))
        if target is None:
            target = self.default_q.clone()
            self.hold_targets[id(self.robot)] = target
        target[0, self.ids] = self.cmd
        if self.passive_ids:
            target[0, self.passive_ids] = 0.0
        self._write_articulation_targets(self.controlled, self.hold_targets)
        if trace_first:
            print(f"[sim-init] calling first sim.step (is_playing={self.sim.is_playing()})...", flush=True)
        self.sim.step(render=False)
        if trace_first:
            print(f"[sim-init] updating objects & sensors (is_playing={self.sim.is_playing()})...", flush=True)
        for obj in self.objects.values():
            obj.update(self.dt)
        for sensor in self.sensors.values():
            sensor.update(self.dt)
        if trace_first:
            print("[sim-init] first physics step complete!", flush=True)
        self.sim_time += self.dt
        if self._record_video:
            self._video_step_counter += 1
            if self.full_scene and (self._video_step_counter % self.video_stride == 0):
                self._record_hud_frame()

    def _link_force(self, link: str) -> float:
        sensor = self.sensors.get(link)
        if sensor is None:
            return 0.0
        if self.tactile_mode == "unfiltered_net":
            nf = getattr(sensor.data, "net_forces_w", None)
            if nf is None:
                return 0.0
            # Total physical net contact force norm on this phalange (objects, tray, clutter, table)
            return float(nf[0].norm(dim=-1).sum())
        f = sensor.data.force_matrix_w
        if f is None:
            return 0.0
        # Legacy filtered mode: sum contact force magnitudes across whitelisted scene bodies
        return float(f[0, 0].norm(dim=-1).sum())

    def _finger_totals(self, arm: str = "right") -> dict[str, float]:
        cmap = LEFT_CONTACT_PHALANGES if arm == "left" else CONTACT_PHALANGES
        return {f: sum(self._link_force(l) for l in links) for f, links in cmap.items()}

    def _lift(self) -> float:
        return float(self.obj.data.root_com_pos_w[0, 2]) - self.obj_z0

    def _build_official_states(self) -> dict:
        """Build Bench2Dex official `states` dict (pose_world in XYZW, velocities, articulation qpos)."""
        states: dict = {}
        for oid, o in self.objects.items():
            if oid == "global_robot":
                continue
            rp = o.data.root_pose_w[0].detach().cpu().tolist()  # [x, y, z, qw, qx, qy, qz]
            pose_xyzw = [rp[0], rp[1], rp[2], rp[4], rp[5], rp[6], rp[3]]
            lv = o.data.root_lin_vel_w[0].detach().cpu().tolist()
            av = o.data.root_ang_vel_w[0].detach().cpu().tolist()
            entry: dict = {"pose_world": pose_xyzw, "lin_vel_world": lv, "ang_vel_world": av}
            if hasattr(o.data, "joint_pos") and hasattr(o.data, "joint_names"):
                jnames = list(o.data.joint_names)
                jpos = o.data.joint_pos[0].detach().cpu().tolist()
                jlim = o.data.joint_pos_limits[0].detach().cpu().tolist()
                entry["qpos"] = {n: float(v) for n, v in zip(jnames, jpos)}
                entry["joint_limits"] = {n: [float(lo), float(hi)] for n, (lo, hi) in zip(jnames, jlim)}
            states[oid] = entry
        return states

    def _evaluate_official_task(self) -> dict:
        """Evaluate Bench2Dex official task + per-stage progress (multi-task)."""
        if not self.official_evaluator_name:
            return {}
        import importlib

        states = self._build_official_states()
        mod = importlib.import_module(self.official_evaluator_name)
        official_ok = bool(mod.check_success(states, {}, {}))

        if "task_44_microwave_bowl_loading" in self.official_evaluator_name:
            from success.condition_evaluator import (
                _check_joint_state,
                _check_object_in_container_zone,
                _check_object_inside,
                _check_object_static,
                _check_object_upright,
            )

            mw = states.get("obj_104_microwave_2", {})
            door_q = float((mw.get("qpos") or {}).get("joint_0", 0.0))
            door_lim = (mw.get("joint_limits") or {}).get("joint_0", [0.0, 1.57])
            door_open = door_q >= (float(door_lim[0]) + 0.55 * (float(door_lim[1]) - float(door_lim[0])))
            door_closed = bool(_check_joint_state(
                {"object": "obj_104_microwave_2", "joint": "joint_0", "target": "closed", "tolerance": 0.2}, states
            ))
            bag_in_bowl = bool(_check_object_inside(
                {"object": "obj_163_baguette_1", "container": "obj_024_bowl_3",
                 "object_center_offset": [3.67e-05, 0.0225, -2e-06],
                 "container_center_offset": [-0.02225925, -0.0655335, 0.0],
                 "tolerance": 0.125},
                states,
            ))
            bag_static = bool(_check_object_static(
                {"object": "obj_163_baguette_1", "threshold": 0.05, "check_angular": False}, states
            ))
            bowl_in_mw = bool(_check_object_in_container_zone(
                {"object": "obj_024_bowl_3", "container": "obj_104_microwave_2",
                 "zone_lo": [-0.1428254, -0.1083366, -0.1677036],
                 "zone_hi": [0.1571746, 0.2316634, 0.0922964],
                 "object_center_offset": [-0.0222592, -0.0655335, 0.0404617],
                 "container_center_offset": [-0.0071746, -0.0116634, 0.0077036],
                 "container_frame": True},
                states,
            ))
            bowl_upright = bool(_check_object_upright(
                {"object": "obj_024_bowl_3", "tolerance_deg": 30}, states
            ))
            return {
                "door_joint_0_rad": round(door_q, 3),
                "door_limits_rad": [round(float(door_lim[0]), 3), round(float(door_lim[1]), 3)],
                "door_open": door_open,
                "baguette_in_bowl": bag_in_bowl,
                "baguette_static": bag_static,
                "bowl_in_microwave": bowl_in_mw,
                "bowl_upright": bowl_upright,
                "door_closed": door_closed,
                "official_success": official_ok,
            }

        if "task_26_canned_food_tray_line_arrangement" in self.official_evaluator_name:
            from success.condition_evaluator import _check_object_upright

            obj_axes = {
                "obj_002_master_chef_can_2": "z",
                "obj_171_msg_3": "y",
                "obj_151_milk_box_4": "y",
                "obj_010_potted_meat_can_5": "z",
            }
            per_obj: dict[str, dict[str, bool]] = {}
            done_count = 0
            on_tray_count = 0
            for oid, axis in obj_axes.items():
                on_tray = bool(mod.check_success(states, {}, {"phase": "placed", "object": oid}))
                stage_ok = bool(mod.check_success(states, {}, {"phase": "stage", "object": oid}))
                upright = bool(_check_object_upright(
                    {"object": oid, "tolerance_deg": 25.0, "local_axis": axis}, states
                ))
                per_obj[oid] = {"on_tray": on_tray, "upright": upright, "done": stage_ok}
                if on_tray:
                    on_tray_count += 1
                if stage_ok:
                    done_count += 1
            return {
                "objects": per_obj,
                "on_tray_count": on_tray_count,
                "done_count": done_count,
                "total_objects": len(obj_axes),
                "official_success": official_ok,
            }

        return {"official_success": official_ok}

    # ------------------------------------------------------------------ RPC API
    def reset_episode(self, seed: int = 0, jitter_cm: float = 0.0, record_video: bool = True) -> dict:
        rng = random.Random(seed)
        off = [rng.uniform(-jitter_cm, jitter_cm) / 100.0 for _ in range(2)]
        self.robot.reset()
        q = self.default_q.clone()
        self.robot.write_joint_state_to_sim(q, self.torch.zeros_like(q))
        self.hold_targets[id(self.robot)] = q.clone()
        self.cmd = q[0, self.ids].clone()
        if self.full_scene:
            for oid, o in self.objects.items():
                if oid == "global_robot":
                    continue
                o.reset()
                pose = self.nominal_object_poses[oid].clone()
                if oid == self.obj_id and jitter_cm > 0.0:
                    pose[0, 0] += off[0]
                    pose[0, 1] += off[1]
                o.write_root_pose_to_sim(pose)
                o.write_root_velocity_to_sim(self.torch.zeros((1, 6), device=pose.device))
                if oid in self.nominal_object_joints:
                    jq = self.nominal_object_joints[oid].clone()
                    o.write_joint_state_to_sim(jq, self.torch.zeros_like(jq))
                    if id(o) in self.hold_targets:
                        self.hold_targets[id(o)] = jq.clone()
        else:
            self.obj.reset()
            pose = self.obj_nominal_pose.clone()
            pose[0, 0] += off[0]
            pose[0, 1] += off[1]
            self.obj.write_root_pose_to_sim(pose)
            self.obj.write_root_velocity_to_sim(self.torch.zeros((1, 6), device=pose.device))
        for sensor in self.sensors.values():
            sensor.reset()
        self.sim_time = 0.0
        self.step_index = 0
        for _ in range(round(0.5 / self.dt)):
            self._step()
        self.obj_z0 = float(self.obj.data.root_com_pos_w[0, 2])
        self._record_video = bool(record_video)
        self._video_step_counter = 0
        self._video_frames_rgb = []
        self._hud = {"round_idx": 0, "stage": "reset", "palm_action": "stay", "thumb_role": "-", "finger_roles": {}}
        if self._record_video:
            self._record_hud_frame()
        return {"ok": True, "seed": seed, "object_xy_offset_m": off}

    def set_finger_drive(self, kp: float, kd: float, effort_nm: float) -> dict:
        """Runtime finger PD drive override (for controlled ablations without restarting the server)."""
        torch = self.torch
        n_f = len(self.finger_ids)
        dev = self.robot.data.joint_pos.device
        self.robot.write_joint_stiffness_to_sim(torch.full((1, n_f), float(kp), device=dev), joint_ids=self.finger_ids)
        self.robot.write_joint_damping_to_sim(torch.full((1, n_f), float(kd), device=dev), joint_ids=self.finger_ids)
        self.robot.write_joint_effort_limit_to_sim(torch.full((1, n_f), float(effort_nm), device=dev), joint_ids=self.finger_ids)
        return {"ok": True, "kp": kp, "kd": kd, "effort_nm": effort_nm}

    def set_grasp_options(self, lock_thumb_j5: bool = True) -> dict:
        self.lock_thumb_j5 = bool(lock_thumb_j5)
        return {"ok": True, "lock_thumb_j5": self.lock_thumb_j5}

    def set_video_hud(self, round_idx: int = 0, stage: str = "", palm_action: str = "",
                      thumb_role: str = "", finger_roles: dict | None = None, note: str = "") -> dict:
        self._hud = {
            "round_idx": round_idx,
            "stage": stage,
            "palm_action": palm_action,
            "thumb_role": thumb_role,
            "finger_roles": dict(finger_roles or {}),
            "note": note,
        }
        return {"ok": True}

    def _fk_palm_and_tips(self, arm: str = "right") -> tuple[list[float], dict[str, list[float]]]:
        from isaaclab.utils.math import quat_apply

        data = self.robot.data
        p_body = self.left_palm_body if arm == "left" else self.palm_body
        t_bodies = self.left_tip_bodies if arm == "left" else self.tip_bodies
        palm_pos = data.body_link_pos_w[0, p_body]
        palm_quat = data.body_link_quat_w[0, p_body]
        tips = {}
        for f, b in t_bodies.items():
            off = self.torch.tensor(FINGERTIP_OFFSETS_M[f], device=palm_pos.device, dtype=palm_pos.dtype)
            p = data.body_link_pos_w[0, b] + quat_apply(data.body_link_quat_w[0, b].unsqueeze(0), off.unsqueeze(0))[0]
            tips[f] = p.cpu().tolist()
        return palm_pos.cpu().tolist() + palm_quat.cpu().tolist(), tips

    def _scene_objects_localizer(self) -> dict:
        """World AABBs + poses + articulation qpos for all tracked scene objects."""
        np = self.np
        from isaaclab.utils.math import matrix_from_quat

        out: dict = {}
        for oid in self.tracked_object_ids:
            o = self.objects.get(oid)
            if o is None:
                continue
            pos = o.data.root_pos_w[0].cpu().numpy()
            quat_wxyz = o.data.root_quat_w[0].cpu().tolist()
            entry: dict = {"root_pos_w": pos.tolist(), "root_quat_wxyz": quat_wxyz}
            if oid in self.all_bboxes_local:
                lo, hi = self.all_bboxes_local[oid]
                rot = matrix_from_quat(o.data.root_quat_w)[0].cpu().numpy()
                corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
                world = corners @ rot.T + pos
                mn, mx = world.min(axis=0), world.max(axis=0)
                entry["center_w"] = ((mn + mx) / 2).tolist()
                entry["half_extents_w"] = ((mx - mn) / 2).tolist()
            if hasattr(o.data, "joint_pos") and hasattr(o.data, "joint_names"):
                jnames = list(o.data.joint_names)
                jpos = o.data.joint_pos[0].detach().cpu().tolist()
                entry["qpos"] = {n: float(v) for n, v in zip(jnames, jpos)}
            out[oid] = entry
        return out

    def evaluate_benchmark(self) -> dict:
        """Dedicated benchmark-judge RPC strictly separated from robot sensor observations."""
        if not self.official_evaluator_name:
            return {}
        return self._evaluate_official_task()

    def get_observation(
        self,
        include_cameras: bool = True,
        focus_point_w: list[float] | None = None,
        include_official_eval: bool = False,
    ) -> dict:
        if include_cameras:
            self.step_index += 1
        data = self.robot.data
        q = data.joint_pos[0, self.ids].detach().cpu().numpy()
        lim = data.joint_pos_limits[0, self.ids].detach().cpu().numpy()
        cmd = self.cmd.detach().cpu().numpy()
        palm_pose, tips = self._fk_palm_and_tips("right")
        jac_all = self.robot.root_physx_view.get_jacobians()
        jrow = self.palm_body - (1 if self.robot.is_fixed_base else 0)
        jac = jac_all[0, jrow][:, self.arm_ids].detach().cpu().numpy()

        payload = {
            "step_index": self.step_index,
            "sim_time_s": self.sim_time,
            "joint_pos_deg": {n: math.degrees(float(q[i])) for i, n in enumerate(self.joint_names)},
            "last_commanded_deg": {n: math.degrees(float(cmd[i])) for i, n in enumerate(self.joint_names)},
            "joint_limits_deg": {n: [math.degrees(float(lim[i, 0])), math.degrees(float(lim[i, 1]))]
                                 for i, n in enumerate(self.joint_names)},
            "phalange_forces_n": {f: {l: self._link_force(l) for l in links} for f, links in CONTACT_PHALANGES.items()},
            "palm_force_n": self._link_force("palm"),
            "palm_pose_w": palm_pose,
            "fingertip_pos_w": tips,
            "palm_jacobian": jac.tolist(),
            "cameras": self._capture_cameras() if include_cameras else {},
            "detected_object_bbox_w": {} if self.perception_mode == "sam3_multiview" else self._object_localizer(),
        }
        if self.bimanual:
            l_palm_pose, l_tips = self._fk_palm_and_tips("left")
            l_jrow = self.left_palm_body - (1 if self.robot.is_fixed_base else 0)
            l_jac = jac_all[0, l_jrow][:, self.left_arm_ids].detach().cpu().numpy()
            payload["left_phalange_forces_n"] = {
                f: {l: self._link_force(l) for l in links} for f, links in LEFT_CONTACT_PHALANGES.items()
            }
            payload["left_palm_force_n"] = self._link_force("l_palm")
            payload["left_palm_pose_w"] = l_palm_pose
            payload["left_fingertip_pos_w"] = l_tips
            payload["left_palm_jacobian"] = l_jac.tolist()
        if self.full_scene:
            # Strict zero-ground-truth gate: in sam3_multiview mode the simulator NEVER
            # transmits object 3D poses, bboxes, or quaternions over the RPC wire.
            payload["scene_objects_w"] = {} if self.perception_mode == "sam3_multiview" else self._scene_objects_localizer()
        if self.official_evaluator_name and include_official_eval:
            payload["official_stage_status"] = self._evaluate_official_task()
        if include_cameras:
            try:
                p_cfg = self.perception_cfg
                obs_wire = HardwareObservation.from_wire(payload)
                common_dv_kw = dict(
                    external_cam_id=p_cfg.get("external_camera_id", "cam_chest"),
                    fallback_external_cam_id=p_cfg.get("fallback_external_camera_id", "cam_stereo_left"),
                    crop_half_size_px=int(p_cfg.get("crop_half_size_px", 170)),
                    panel_size_px=tuple(p_cfg.get("panel_size_px", (480, 480))),
                    contact_threshold_n=self.contact_thr,
                    focus_point_w=focus_point_w,
                )
                r_wrist = p_cfg.get("wrist_camera_id", "cam_wrist_right")
                payload["cameras"]["__annotated_dual_view__"] = {
                    "rgb": compose_annotated_dual_view_png(obs_wire, arm="right", wrist_cam_id=r_wrist, **common_dv_kw)
                }
                payload["cameras"]["__annotated_dual_view_thumb__"] = {
                    "rgb": compose_annotated_dual_view_png(
                        obs_wire, arm="right", wrist_cam_id=r_wrist, tactile_fingers={"thumb"}, **common_dv_kw
                    )
                }
                payload["cameras"]["__annotated_dual_view_4f__"] = {
                    "rgb": compose_annotated_dual_view_png(
                        obs_wire, arm="right", wrist_cam_id=r_wrist, tactile_fingers=set(FOUR_FINGER_NAMES), **common_dv_kw
                    )
                }
                if self.bimanual and "cam_wrist_left" in payload["cameras"]:
                    payload["cameras"]["__annotated_dual_view_left__"] = {
                        "rgb": compose_annotated_dual_view_png(
                            obs_wire, arm="left", wrist_cam_id="cam_wrist_left", **common_dv_kw
                        )
                    }
                    payload["cameras"]["__annotated_dual_view_left_thumb__"] = {
                        "rgb": compose_annotated_dual_view_png(
                            obs_wire, arm="left", wrist_cam_id="cam_wrist_left", tactile_fingers={"thumb"}, **common_dv_kw
                        )
                    }
                    payload["cameras"]["__annotated_dual_view_left_4f__"] = {
                        "rgb": compose_annotated_dual_view_png(
                            obs_wire, arm="left", wrist_cam_id="cam_wrist_left", tactile_fingers=set(FOUR_FINGER_NAMES), **common_dv_kw
                        )
                    }
                # Single compact triple-view for Planner (left: global overview, top-right: L-WRIST, bottom-right: R-WRIST)
                if self.bimanual and "cam_stereo_left" in payload["cameras"]:
                    from PIL import Image, ImageDraw
                    ov_b = (payload["cameras"].get("cam_stereo_left") or {}).get("rgb")
                    lw_b = (payload["cameras"].get("cam_wrist_left") or {}).get("rgb")
                    rw_b = (payload["cameras"].get("cam_wrist_right") or {}).get("rgb")
                    if isinstance(ov_b, (bytes, bytearray)):
                        ov_im = Image.open(io.BytesIO(ov_b)).convert("RGB")
                        w, h = ov_im.size
                        sw, sh = w // 2, h // 2
                        tri = Image.new("RGB", (w + sw, h), (18, 20, 26))
                        tri.paste(ov_im, (0, 0))
                        dr = ImageDraw.Draw(tri)
                        dr.rectangle((0, 0, 96, 18), fill=(15, 18, 24))
                        dr.text((6, 3), "OVERVIEW", fill=(240, 245, 255))
                        for idx_w, (wb, lbl) in enumerate(((lw_b, "L-WRIST"), (rw_b, "R-WRIST"))):
                            y0 = idx_w * sh
                            if isinstance(wb, (bytes, bytearray)):
                                sub = Image.open(io.BytesIO(wb)).convert("RGB").resize((sw, sh))
                                tri.paste(sub, (w, y0))
                            dr.rectangle((w, y0, w + 76, y0 + 18), fill=(15, 18, 24))
                            dr.text((w + 6, y0 + 3), lbl, fill=(240, 245, 255))
                        tbuf = io.BytesIO()
                        tri.save(tbuf, format="PNG")
                        payload["cameras"]["__planner_triple_view__"] = {"rgb": tbuf.getvalue()}
            except Exception:
                pass
        return payload

    def _capture_cameras(self) -> dict:
        np = self.np
        self.camera_rig.sync_mounted_camera_poses()
        self.sim.render()
        frames = {}
        for _ in range(3):
            frames = self.camera_rig.capture(dt=self.dt)
            if frames and all(
                fr is not None and fr.rgb is not None and (not self.enable_depth or fr.depth_m is not None)
                for fr in frames.values()
            ):
                break
            self.sim.render()
        optical = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
        out = {}
        for cam_id, fr in frames.items():
            if fr.rgb is None:
                continue
            w_from_c = np.asarray(fr.extrinsic_world_from_cam, dtype=np.float64)
            rot = optical @ w_from_c[:3, :3].T
            trans = -rot @ w_from_c[:3, 3]
            fisheye = fr.camera_model == "fisheye"
            intr = fr.fisheye_camera_matrix if fisheye and fr.fisheye_camera_matrix is not None else fr.intrinsic
            cam_entry = {
                "rgb": encode_png(np.ascontiguousarray(fr.rgb[..., :3]).astype(np.uint8)),
                "camera_model": fr.camera_model,
                "intrinsic": np.asarray(intr, dtype=np.float64).tolist(),
                "distortion_coefficients": (np.asarray(fr.distortion_coefficients).tolist()
                                            if fr.distortion_coefficients is not None else None),
                "extrinsic_cam_from_w": np.hstack([rot, trans[:, None]]).tolist(),
                "width": int(fr.image_shape[1]),
                "height": int(fr.image_shape[0]),
            }
            if self.enable_depth and (not fisheye) and fr.depth_m is not None:
                cam_entry["depth_png"] = encode_depth_png(fr.depth_m, scale=10000.0)
                cam_entry["depth_scale"] = 10000.0
            out[cam_id] = cam_entry
        return out

    def _object_localizer(self) -> dict:
        """RGB-D detector stub: world AABB of the target (Harness palm anchoring only)."""
        np = self.np
        from isaaclab.utils.math import matrix_from_quat

        lo, hi = self.bbox_local
        rot = matrix_from_quat(self.obj.data.root_quat_w)[0].cpu().numpy()
        pos = self.obj.data.root_pos_w[0].cpu().numpy()
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        world = corners @ rot.T + pos
        mn, mx = world.min(axis=0), world.max(axis=0)
        return {"center_w": ((mn + mx) / 2).tolist(), "half_extents_w": ((mx - mn) / 2).tolist(),
                "source": "sim_detector_stub"}

    def execute_sdk_frame(self, active_joint_targets_deg: dict, finger_max_force_n: dict, duration_s: float,
                          speed_level: str = "slow", check_lift_hold: bool = False, hold_duration_s: float = 5.0,
                          arm: str = "right") -> dict:
        torch = self.torch
        fjoints = LEFT_FINGER_JOINTS if (arm == "left" and self.bimanual) else FINGER_JOINTS
        n = max(1, round(float(duration_s) / self.dt))
        ramp = n if speed_level == "slow" else max(1, n // 2)
        lim = self.robot.data.joint_pos_limits[0, self.ids]
        start = self.cmd.clone()
        goal = start.clone()
        for name, deg in active_joint_targets_deg.items():
            if name in self.col:
                c = self.col[name]
                goal[c] = torch.clamp(torch.tensor(math.radians(float(deg)), device=goal.device), lim[c, 0], lim[c, 1])

        initial = {f for f, v in self._finger_totals(arm).items() if v >= self.contact_thr}
        start_contacts = len(initial)
        q_init = self.robot.data.joint_pos[0, self.ids]
        # Direction-aware release detection: never freeze or anchor-hold a finger whose commanded
        # goal is actively OPENING (reducing closing flexion), otherwise a low release force cap
        # latches the finger closed at step 0 instead of releasing the held object.
        thj2_sign = -1.0 if (arm == "left" and self.bimanual) else 1.0

        def _flex_sum(vec, finger_name: str, cols: list[int]) -> float:
            if finger_name == "thumb":
                return float(vec[cols[1]]) + thj2_sign * float(vec[cols[2]]) + float(vec[cols[3]])
            return float(vec[cols[1]]) + float(vec[cols[2]]) + float(vec[cols[3]])

        opening_fingers: set[str] = set()
        open_eps = math.radians(1.5)
        for f, jlist in fjoints.items():
            f_cols = [self.col[j] for j in jlist]
            g_flex = _flex_sum(goal, f, f_cols)
            s_flex = _flex_sum(start, f, f_cols)
            q_flex = _flex_sum(q_init, f, f_cols)
            if (g_flex < s_flex - open_eps) or (g_flex < q_flex - open_eps):
                opening_fingers.add(f)

        # Impedance anchor-hold preservation: if a finger is already in contact
        # and the controller commands its current measured angle (|goal - q| <= 2.5 deg),
        # keep the existing PD preload `start` so contact force does not collapse to 0N.
        for f in initial:
            if f in opening_fingers:
                continue
            f_cols = [self.col[j] for j in fjoints[f]]
            if float((goal[f_cols] - q_init[f_cols]).abs().max()) <= math.radians(2.5):
                goal[f_cols] = start[f_cols]

        frozen: dict[str, torch.Tensor] = {}
        newly: list[str] = []
        stop_reason = "completed"
        hold = 0
        peak = self._lift()
        dropped = success = False
        min_steps = 1
        k = 0
        prev_cmd = start.clone()
        for k in range(n):
            alpha = min(1.0, (k + 1) / ramp)
            cmd = start + (goal - start) * alpha
            for f, val in frozen.items():
                for j, jn in enumerate(fjoints[f]):
                    cmd[self.col[jn]] = val[j]
            self.cmd = cmd
            self._step()
            if self._record_video and (not self.full_scene) and ((k + 1) % self.video_stride == 0):
                self._record_hud_frame()

            totals = self._finger_totals(arm)
            for f, force in totals.items():
                if f in opening_fingers:
                    continue
                cap = float(finger_max_force_n.get(f, 0.35))
                f_cols = [self.col[j] for j in fjoints[f]]
                if force >= cap:
                    q_cur = self.robot.data.joint_pos[0, [self.ids[c] for c in f_cols]]
                    if f not in frozen:
                        # Latch at the last command before overshoot to preserve preload
                        base_c = prev_cmd[f_cols].clone() if force > cap * 1.5 else cmd[f_cols].clone()
                        frozen[f] = base_c
                    elif force > max(cap * 1.6, 0.25):
                        # Gently bleed excess overshoot (5% per step) without collapsing preload to 0N
                        frozen[f] = 0.95 * frozen[f] + 0.05 * q_cur
            prev_cmd = cmd.clone()
            new = [f for f, v in totals.items() if v >= self.contact_thr and f not in initial and f not in newly]
            newly.extend(new)
            contacts = sum(v >= self.contact_thr for v in totals.values())
            lift = self._lift()
            peak = max(peak, lift)
            if check_lift_hold and not self.official_evaluator_name:
                hold = hold + 1 if (lift >= 0.10 and contacts >= 2) else 0
                if hold * self.dt >= float(hold_duration_s) - 1e-9:
                    success, stop_reason = True, "held_success"
                    break
                if lift < -0.05:
                    dropped, stop_reason = True, "slip_warning"
                    break
                if start_contacts >= 2 and contacts < 2 and k * self.dt > 0.3:
                    stop_reason = "slip_warning"
                    break
            elif new and k + 1 >= min_steps and not self.official_evaluator_name:
                stop_reason = "new_contact"
                break
        if stop_reason == "completed" and frozen:
            stop_reason = "force_limit_reached"
        if self._record_video and (not self.full_scene) and ((k + 1) % self.video_stride != 0):
            self._record_hud_frame()
        totals = self._finger_totals(arm)
        metrics: dict = {"lift_m": self._lift(), "peak_lift_m": peak, "object_dropped": dropped,
                         "longest_hold_s": hold * self.dt,
                         "contact_fingers": sum(v >= self.contact_thr for v in totals.values())}
        return {
            "executed_steps": k + 1,
            "duration_s": (k + 1) * self.dt,
            "stop_reason": stop_reason,
            "newly_contacted_fingers": newly,
            "force_capped_fingers": sorted(frozen),
            "finger_total_forces_n": totals,
            "task_success": success,
            "metrics_snapshot": metrics,
        }

    def execute_tactile_grasp(
        self,
        thumb_opposition_deg: float = 42.0,
        finger_roles: dict | None = None,
        contact_force_n: float = 0.3,
        clamp_force_n: float = 1.8,
        max_seek_s: float = 1.8,
        closure_s: float = 0.45,
        arm: str = "right",
        finger_clamp_forces_n: dict | None = None,
        finger_spread_deg: float | None = None,
    ) -> dict:
        """100Hz tactile closed-loop L1 grasp primitive: anti-push anchor + bilateral force closure.

        Supports independent per-finger clamp force ceilings (`finger_clamp_forces_n`) and
        Four-Finger Agent J4 abduction spread (`finger_spread_deg`) for bilateral Thumb <-> 4F control.
        """
        torch = self.torch
        fjoints = LEFT_FINGER_JOINTS if (arm == "left" and self.bimanual) else FINGER_JOINTS
        roles = dict(finger_roles or {})
        per_f_clamp = dict(finger_clamp_forces_n or {})
        s_deg = max(-12.0, min(15.0, float(finger_spread_deg))) if finger_spread_deg is not None else 0.0
        # ShadowHand URDF: negative J4 abducts outward away from palm midline, positive adducts inward.
        j4_target_rad = {
            "index": math.radians(-s_deg),
            "middle": math.radians(-0.35 * s_deg),
            "ring": math.radians(-0.35 * s_deg),
            "little": math.radians(-s_deg),
        }
        lim = self.robot.data.joint_pos_limits[0, self.ids]
        cmd = self.cmd.clone()
        initial = {f for f, v in self._finger_totals(arm).items() if v >= self.contact_thr}
        anchored: set[str] = set(initial)
        newly: list[str] = []
        capped: set[str] = set()

        # Target flexion ceiling per active finger (anatomical limits, zero object-specific pose).
        # Note: ShadowHand left-hand URDF mirrors THJ2 axis relative to right hand (-38 deg curls downward/inward).
        opp_rad = math.radians(max(15.0, min(58.0, float(thumb_opposition_deg))))
        thj2_sign = -1.0 if (arm == "left" and self.bimanual) else 1.0
        max_flex_rad: dict[str, list[float]] = {
            "thumb": [math.radians(58.0), math.radians(68.0), thj2_sign * math.radians(38.0), math.radians(85.0)],
        }
        seek_thumb_j5 = opp_rad
        active_fingers = ["thumb"]
        for f in ("index", "middle", "ring", "little"):
            r = roles.get(f, "primary_oppose")
            j4_r = j4_target_rad[f]
            if r == "retract_avoid":
                max_flex_rad[f] = [j4_r, math.radians(78.0), math.radians(78.0), math.radians(68.0)]
            else:
                active_fingers.append(f)
                max_flex_rad[f] = [j4_r, math.radians(84.0), math.radians(84.0), math.radians(76.0)]

        step_rate_rad = math.radians(0.60)  # 60 deg/s smooth seek rate
        seek_steps = max(1, round(float(max_seek_s) / self.dt))
        extra_wrap_steps = round(0.45 / self.dt)  # allow remaining active fingers to conform fully
        active_opposing = [f for f in ("index", "middle", "ring", "little") if f in active_fingers]
        min_opp_contacts = min(2, len(active_opposing)) if active_opposing else 1
        bilateral_countdown: int | None = None
        total_steps = 0
        peak = self._lift()

        # Phase A: 100Hz tactile contact seeking with instant anti-push anchor
        for k in range(seek_steps):
            prev_cmd = cmd.clone()
            for f in ("thumb", "index", "middle", "ring", "little"):
                f_cols = [self.col[j] for j in fjoints[f]]
                if f in anchored:
                    continue
                for idx_j, c in enumerate(f_cols):
                    tgt = seek_thumb_j5 if (f == "thumb" and idx_j == 0) else max_flex_rad[f][idx_j]
                    cur_v = float(cmd[c])
                    delta = max(-step_rate_rad, min(step_rate_rad, tgt - cur_v))
                    cmd[c] = torch.clamp(torch.tensor(cur_v + delta, device=cmd.device), lim[c, 0], lim[c, 1])
            self.cmd = cmd
            self._step()
            total_steps += 1
            if self._record_video and (not self.full_scene) and (total_steps % self.video_stride == 0):
                self._record_hud_frame()

            totals = self._finger_totals(arm)
            peak = max(peak, self._lift())
            for f in active_fingers:
                force = totals[f]
                if force >= self.contact_thr:
                    if f not in initial and f not in newly:
                        newly.append(f)
                    if f not in anchored:
                        anchored.add(f)
                        if force > float(contact_force_n) * 1.5:
                            f_cols = [self.col[j] for j in fjoints[f]]
                            cmd[f_cols] = prev_cmd[f_cols]
                    elif force > max(float(contact_force_n) * 1.8, 0.3):
                        f_cols = [self.col[j] for j in fjoints[f]]
                        q_cur = self.robot.data.joint_pos[0, [self.ids[c] for c in f_cols]]
                        cmd[f_cols] = 0.95 * cmd[f_cols] + 0.05 * q_cur

            opp_hits = [f for f in active_opposing if f in anchored]
            if "thumb" in anchored and len(opp_hits) >= min_opp_contacts:
                if len(opp_hits) >= len(active_opposing):
                    if bilateral_countdown is None or bilateral_countdown > round(0.15 / self.dt):
                        bilateral_countdown = round(0.15 / self.dt)
                elif bilateral_countdown is None:
                    bilateral_countdown = extra_wrap_steps
                bilateral_countdown -= 1
                if bilateral_countdown <= 0:
                    break

        # Phase B: Synchronized bilateral force closure (re-engages any finger whose contact dropped)
        opp_hits = [f for f in active_opposing if f in anchored]
        bilateral_ok = ("thumb" in anchored) and (len(opp_hits) >= 1)
        if bilateral_ok:
            close_steps = max(1, round(max(float(closure_s), 0.75) / self.dt))
            close_rate = math.radians(0.55)  # smooth synchronized preload ramp until clamp_force_n
            for _ in range(close_steps):
                totals = self._finger_totals(arm)
                for f in active_fingers:
                    force = totals[f]
                    f_cap = max(0.2, min(4.0, float(per_f_clamp.get(f, clamp_force_n))))
                    f_cols = [self.col[j] for j in fjoints[f]]
                    if force >= f_cap:
                        capped.add(f)
                        if force > f_cap * 1.6:
                            q_cur = self.robot.data.joint_pos[0, [self.ids[c] for c in f_cols]]
                            cmd[f_cols] = 0.96 * cmd[f_cols] + 0.04 * q_cur
                        continue
                    for idx_j, c in enumerate(f_cols):
                        if idx_j == 0 and (f != "thumb" or self.lock_thumb_j5):
                            # Keep four-finger J4 abduction AND thumb THJ5 opposition fixed at the negotiated
                            # value during force closure (previously THJ5 was driven to 58 deg, twisting objects out)
                            continue
                        tgt = max_flex_rad[f][idx_j]
                        cur_v = float(cmd[c])
                        delta = max(-close_rate, min(close_rate, tgt - cur_v))
                        cmd[c] = torch.clamp(torch.tensor(cur_v + delta, device=cmd.device), lim[c, 0], lim[c, 1])
                self.cmd = cmd
                self._step()
                total_steps += 1
                peak = max(peak, self._lift())
                if self._record_video and (total_steps % self.video_stride == 0):
                    self._record_hud_frame()

        if self._record_video and (not self.full_scene) and (total_steps % self.video_stride != 0):
            self._record_hud_frame()
        totals = self._finger_totals(arm)
        n_contacts = sum(v >= self.contact_thr for v in totals.values())
        stop_reason = "force_limit_reached" if capped else ("new_contact" if newly else "completed")
        metrics: dict = {
            "lift_m": self._lift(),
            "peak_lift_m": peak,
            "object_dropped": False,
            "longest_hold_s": 0.0,
            "contact_fingers": n_contacts,
            "bilateral_closure": bilateral_ok and n_contacts >= 2,
        }
        return {
            "executed_steps": total_steps,
            "duration_s": total_steps * self.dt,
            "stop_reason": stop_reason,
            "newly_contacted_fingers": newly,
            "force_capped_fingers": sorted(capped),
            "finger_total_forces_n": totals,
            "task_success": False,
            "metrics_snapshot": metrics,
        }

    def _record_hud_frame(self) -> None:
        from PIL import Image, ImageDraw

        if self.full_scene:
            # Triple-view bimanual frame: Overview (left) + Left Wrist (top-right) & Right Wrist (bottom-right)
            self.sim.render()
            frames = self.camera_rig.capture(dt=self.dt)
            fr = frames.get("cam_stereo_left") or next((v for v in frames.values() if v is not None and v.rgb is not None), None)
            if fr is None or fr.rgb is None:
                return
            top = Image.fromarray(self.np.ascontiguousarray(fr.rgb[..., :3]).astype(self.np.uint8)).convert("RGB")
            w, h = top.size
            lw_fr = frames.get("cam_wrist_left")
            rw_fr = frames.get("cam_wrist_right")
            side_w = (w // 2) if (self.bimanual and (lw_fr is not None or rw_fr is not None)) else 0
            total_w = w + side_w
            hud_h = 64
            canvas = Image.new("RGB", (total_w + (total_w % 2), h + hud_h + ((h + hud_h) % 2)), (18, 20, 26))
            canvas.paste(top, (0, 0))
            draw = ImageDraw.Draw(canvas)
            if side_w > 0:
                sub_h = h // 2
                for idx_w, (w_fr, label) in enumerate(((lw_fr, "L-WRIST"), (rw_fr, "R-WRIST"))):
                    y0 = idx_w * sub_h
                    if w_fr is not None and w_fr.rgb is not None:
                        sub = Image.fromarray(self.np.ascontiguousarray(w_fr.rgb[..., :3]).astype(self.np.uint8)).convert("RGB")
                        sub = sub.resize((side_w, sub_h))
                        canvas.paste(sub, (w, y0))
                    draw.rectangle((w, y0, w + 76, y0 + 18), fill=(15, 18, 24))
                    draw.text((w + 6, y0 + 3), label, fill=(240, 245, 255))
            hud = self._hud
            rf = self._finger_totals("right")
            lf = self._finger_totals("left") if self.bimanual else {}
            r_sum = sum(rf.values())
            l_sum = sum(lf.values())
            line1 = f"R#{hud.get('round_idx', 0)} | {hud.get('stage', '-')} | {hud.get('palm_action', '-')} | t={self.sim_time:.1f}s"
            line2 = f"R-Hand: {r_sum:.1f}N  |  L-Hand: {l_sum:.1f}N  |  {hud.get('note', '')[:65]}"
            draw.text((10, h + 8), line1, fill=(240, 245, 255))
            draw.text((10, h + 34), line2, fill=(160, 230, 185))
            self._video_size = canvas.size
            self._video_frames_rgb.append(self.np.asarray(canvas, dtype=self.np.uint8).tobytes())
            return

        palm_pose, tips = self._fk_palm_and_tips()
        cams = self._capture_cameras()
        obs_stub = HardwareObservation(
            step_index=self.step_index,
            sim_time_s=self.sim_time,
            joint_pos_deg={},
            last_commanded_deg={},
            joint_limits_deg={},
            phalange_forces_n={f: {l: self._link_force(l) for l in links} for f, links in CONTACT_PHALANGES.items()},
            palm_force_n=self._link_force("palm"),
            palm_pose_w=palm_pose,
            fingertip_pos_w=tips,
            cameras=cams,
        )
        p_cfg = self.perception_cfg
        dual_png = compose_annotated_dual_view_png(
            obs_stub,
            wrist_cam_id=p_cfg.get("wrist_camera_id", "cam_wrist_right"),
            external_cam_id=p_cfg.get("external_camera_id", "cam_chest"),
            fallback_external_cam_id=p_cfg.get("fallback_external_camera_id", "cam_stereo_left"),
            crop_half_size_px=int(p_cfg.get("crop_half_size_px", 170)),
            panel_size_px=tuple(p_cfg.get("panel_size_px", (480, 480))),
            contact_threshold_n=self.contact_thr,
        )
        top = Image.open(io.BytesIO(dual_png)).convert("RGB")
        w, h = top.size
        hud_h = 80
        canvas = Image.new("RGB", (w + (w % 2), h + hud_h + ((h + hud_h) % 2)), (18, 20, 26))
        canvas.paste(top, (0, 0))
        draw = ImageDraw.Draw(canvas)
        totals = self._finger_totals()
        lift_cm = self._lift() * 100.0
        hud = self._hud
        f_roles = hud.get("finger_roles") or {}
        line1 = (
            f"Round #{hud.get('round_idx', 0)} | Stage: {hud.get('stage', '-')} | "
            f"Palm: {hud.get('palm_action', '-')} | Time: {self.sim_time:.2f}s | Lift: {lift_cm:+.1f} cm"
        )
        line2 = (
            f"T({hud.get('thumb_role', '-')[:6]}):{totals['thumb']:.2f}N  "
            f"I({f_roles.get('index', '-')[:6]}):{totals['index']:.2f}N  "
            f"M({f_roles.get('middle', '-')[:6]}):{totals['middle']:.2f}N  "
            f"R({f_roles.get('ring', '-')[:6]}):{totals['ring']:.2f}N  "
            f"L({f_roles.get('little', '-')[:6]}):{totals['little']:.2f}N"
        )
        draw.text((12, h + 10), line1, fill=(240, 245, 255))
        draw.text((12, h + 34), line2, fill=(160, 230, 185))
        if hud.get("note"):
            draw.text((12, h + 56), f"Thumb->4F: {hud['note']}", fill=(235, 200, 120))
        self._video_size = canvas.size
        self._video_frames_rgb.append(self.np.asarray(canvas, dtype=self.np.uint8).tobytes())

    def export_episode_video(self) -> dict:
        if not self._video_frames_rgb:
            return {"mp4_bytes": b"", "frames": 0}
        import tempfile

        ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        if not Path(ffmpeg).exists():
            try:
                import imageio_ffmpeg

                ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                return {"mp4_bytes": b"", "frames": len(self._video_frames_rgb)}
        w, h = self._video_size
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
                tmp_path = Path(tf.name)
            cmd = [
                ffmpeg, "-y", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(self.video_fps), "-i", "pipe:0",
                "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(tmp_path),
            ]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            assert proc.stdin is not None
            try:
                for frame in self._video_frames_rgb:
                    proc.stdin.write(frame)
            finally:
                proc.stdin.close()
            err = proc.stderr.read() if proc.stderr is not None else b""
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"ffmpeg failed: {err.decode('utf-8', 'replace')[:300]}")
            return {"mp4_bytes": tmp_path.read_bytes(), "frames": len(self._video_frames_rgb)}
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=AGENTIC_ROOT / "configs" / "default_config.json")
    parser.add_argument("--task", default="tennis_ball")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--gui", action="store_true", help="Open interactive Isaac Sim viewer window instead of headless")
    parser.add_argument("--anchor-hdf5", type=Path, default=None, help="Official Bench2Dex replay HDF5 anchor")
    parser.add_argument("--generalization-profile", type=str, default="", help="Official Bench2Dex profile: none | spat | vis | full")
    parser.add_argument("--generalization-split", choices=["auto", "seen", "unseen"], default="auto",
                        help="Bench2Dex generalization asset split: seen (for dev evolution) | unseen (for held-out test) | auto (default)")
    parser.add_argument("--eval-seed", type=int, default=413, help="Episode seed for spat/vis/full perturbation sampling")
    parser.add_argument("--video-stride", type=int, default=0, help="Override physics steps per recorded video frame (e.g. 5 for 20fps 1x realtime)")
    parser.add_argument("--video-fps", type=int, default=0, help="Override exported MP4 frame rate (default 20)")
    parser.add_argument("--perception-mode", choices=["sim_gt", "sam3_multiview"], default="",
                        help="Perception backend: sam3_multiview (strict zero object GT on wire + 4 calibrated fixed RGB cams) or sim_gt")
    parser.add_argument("--tactile-mode", choices=["unfiltered_net", "filtered_objects"], default="",
                        help="Tactile sensor mode: unfiltered_net (default, true physical net_forces_w with zero object-ID filter) or filtered_objects (legacy)")
    parser.add_argument("--bench2dex-root", type=Path, default=AGENTIC_ROOT.parent / "Bench2Dex")

    # Resolve bench2dex root early so AppLauncher and rendering parity helper can be imported
    pre_args, _ = parser.parse_known_args()
    bench_root = pre_args.bench2dex_root.resolve()
    sys.path.insert(0, str(bench_root))
    import os

    os.chdir(bench_root)

    from isaaclab.app import AppLauncher

    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.headless = not args.gui
    args.enable_cameras = True
    if args.headless and not getattr(args, "experience", ""):
        args.experience = "isaaclab.python.headless.rendering.kit"

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg["_headless"] = bool(args.headless)
    if args.anchor_hdf5 is not None:
        cfg["_anchor_hdf5"] = str(args.anchor_hdf5.resolve())
    if args.generalization_profile:
        cfg["_generalization_profile"] = args.generalization_profile
    if args.generalization_split and args.generalization_split != "auto":
        cfg["_generalization_split"] = args.generalization_split
    cfg["_eval_seed"] = int(args.eval_seed)
    if args.video_stride > 0:
        cfg["_video_stride"] = int(args.video_stride)
    if args.video_fps > 0:
        cfg["_video_fps"] = int(args.video_fps)
    if args.perception_mode:
        cfg["_perception_mode"] = args.perception_mode
    if args.tactile_mode:
        cfg["_tactile_mode"] = args.tactile_mode
    task_cfg = cfg["tasks"][args.task]

    app = AppLauncher(args).app
    try:
        hw = SimHardware(cfg, task_cfg, bench_root, args.device)
        rpc_cfg = cfg.get("hardware_rpc", {})
        server = HardwareRPCServer(
            args.host or rpc_cfg.get("host", "127.0.0.1"),
            args.port or int(rpc_cfg.get("port", 19090)),
            {
                "reset_episode": hw.reset_episode,
                "get_observation": hw.get_observation,
                "evaluate_benchmark": hw.evaluate_benchmark,
                "execute_sdk_frame": hw.execute_sdk_frame,
                "execute_tactile_grasp": hw.execute_tactile_grasp,
                "set_video_hud": hw.set_video_hud,
                "set_finger_drive": hw.set_finger_drive,
                "set_grasp_options": hw.set_grasp_options,
                "export_episode_video": hw.export_episode_video,
                "get_scene_identity": lambda: dict(getattr(hw, "scene_identity", {}) or {}),
            },
        )
        print(f"[agentic-hand sim server] task={args.task} listening on port {server.bound_port}", flush=True)
        server.serve_forever()
        print("[agentic-hand sim server] shutdown requested, exiting.", flush=True)
    except BaseException:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    # Kit teardown can hang indefinitely in headless mode; exit hard.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
