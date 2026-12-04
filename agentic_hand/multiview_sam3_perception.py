"""Zero-Ground-Truth Client-Side Perception Proxy (Calibrated 4-View RGB + SAM 3).

Wraps `HardwareRPCClient` transparently so `BimanualHarness` and frozen L1
(`BimanualPrimitives`) receive `scene_objects_w` and `detected_object_bbox_w`
computed STRICTLY from:
  1. Calibrated fixed RGB cameras (`cam_overhead`, `cam_chest`, `cam_stereo_left`,
     `cam_stereo_right`) segmented & triangulated by the local SAM 3 perception
     server (`scripts/sam3_perception_server.py`),
  2. Robot's own FK palm pose and 15-phalange tactile contact sensors (for
     tactile-gated rigid-body tracking during tight `include_cameras=False` IK
     loops and partial hand occlusion while held).

ZERO simulator object poses, AABBs, or velocities are ever read or used.
ZERO changes required in frozen L1 (`bimanual_primitives.py`, `bilateral_negotiation.py`,
`l1_contract.py`). Pure Python stdlib (zero third-party deps in controller env).
"""

from __future__ import annotations

import base64
import copy
import json
import math
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from .kinematics import quat_to_rotmat

FIXED_CAM_IDS = ("cam_overhead", "cam_chest", "cam_stereo_left", "cam_stereo_right")


def _mat_t(R: list[list[float]]) -> list[list[float]]:
    return [[R[0][0], R[1][0], R[2][0]], [R[0][1], R[1][1], R[2][1]], [R[0][2], R[1][2], R[2][2]]]


def _mat_mul(A: list[list[float]], B: list[list[float]]) -> list[list[float]]:
    return [
        [sum(A[i][k] * B[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def _mat_vec(R: list[list[float]], v: list[float]) -> list[float]:
    return [sum(R[i][k] * v[k] for k in range(3)) for i in range(3)]


def _vec_sub(a: list[float], b: list[float]) -> list[float]:
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def _vec_add(a: list[float], b: list[float]) -> list[float]:
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def _dist3(a: list[float], b: list[float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _dist2(a: list[float], b: list[float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _rotmat_to_quat_wxyz(R: list[list[float]]) -> list[float]:
    tr = R[0][0] + R[1][1] + R[2][2]
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2][1] - R[1][2]) / s
        y = (R[0][2] - R[2][0]) / s
        z = (R[1][0] - R[0][1]) / s
    elif R[0][0] > R[1][1] and R[0][0] > R[2][2]:
        s = 2.0 * math.sqrt(1.0 + R[0][0] - R[1][1] - R[2][2])
        w = (R[2][1] - R[1][2]) / s
        x = 0.25 * s
        y = (R[0][1] + R[1][0]) / s
        z = (R[0][2] + R[2][0]) / s
    elif R[1][1] > R[2][2]:
        s = 2.0 * math.sqrt(1.0 + R[1][1] - R[0][0] - R[2][2])
        w = (R[0][2] - R[2][0]) / s
        x = (R[0][1] + R[1][0]) / s
        y = 0.25 * s
        z = (R[1][2] + R[2][1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2][2] - R[0][0] - R[1][1])
        w = (R[1][0] - R[0][1]) / s
        x = (R[0][2] + R[2][0]) / s
        y = (R[1][2] + R[2][1]) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    return [w / n, x / n, y / n, z / n]


def _arm_tactile_summary(payload: dict[str, Any], arm: str) -> tuple[float, float, int]:
    """Return `(thumb_force_n, opp_sum_n, engaged_opp_count)` from real tactile sensors."""
    fmap = payload.get("left_phalange_forces_n") if arm == "left" else payload.get("phalange_forces_n")
    if not isinstance(fmap, dict):
        return 0.0, 0.0, 0
    thumb_f = sum(max(0.0, float(v)) for v in (fmap.get("thumb") or {}).values())
    opp_sum = 0.0
    engaged = 0
    for f in ("index", "middle", "ring", "little"):
        ff = sum(max(0.0, float(v)) for v in (fmap.get(f) or {}).values())
        opp_sum += ff
        if ff >= 0.20:
            engaged += 1
    return thumb_f, opp_sum, engaged


def _arm_palm_and_grasp_pt(
    payload: dict[str, Any],
    arm: str,
    palm_grasp_offset_m: list[float],
) -> tuple[list[float], list[list[float]], list[float]] | None:
    pose = payload.get("left_palm_pose_w") if arm == "left" else payload.get("palm_pose_w")
    if not pose or len(pose) < 7:
        return None
    p = [float(pose[0]), float(pose[1]), float(pose[2])]
    R = quat_to_rotmat([float(pose[3]), float(pose[4]), float(pose[5]), float(pose[6])])
    off = list(palm_grasp_offset_m)
    if arm == "left":
        off[0] = -off[0]
    gp = _vec_add(p, _mat_vec(R, off))
    return p, R, gp


DEFAULT_PROMPTS_FILE = Path(__file__).resolve().parents[1] / "configs" / "object_prompts.json"


def _load_default_object_prompts(prompts_path: Path = DEFAULT_PROMPTS_FILE) -> dict[str, list[str]]:
    """Load optional data-only open-vocabulary prompt ladders from `configs/object_prompts.json`."""
    if not prompts_path.is_file():
        return {}
    try:
        raw = json.loads(prompts_path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, list[str]] = {}
    for k, v in raw.items():
        if str(k).startswith("_") or not isinstance(v, list):
            continue
        items = [str(s).strip() for s in v if str(s).strip()]
        if items:
            out[str(k)] = items
    return out


class SAM3PerceptionClient:
    """Drop-in zero-GT, task-agnostic wrapper around `HardwareRPCClient` backed by local SAM 3 server."""

    def __init__(
        self,
        base_client: Any,
        *,
        cfg: dict[str, Any],
        task_name: str,
        sam3_url: str = "http://127.0.0.1:19190",
        timeout_s: float = 180.0,
        debug_dir: Path | None = None,
    ) -> None:
        self._base = base_client
        self.cfg = cfg
        self.task_name = task_name
        self.task_cfg = cfg["tasks"][task_name]
        self.sam3_url = sam3_url.rstrip("/")
        self.timeout_s = float(timeout_s)
        self.debug_dir = debug_dir

        self.tracked_objects: list[str] = list(
            self.task_cfg.get("tracked_objects") or [self.task_cfg["object_id"]]
        )
        self.primary_obj_id: str = str(self.task_cfg.get("object_id") or self.tracked_objects[0])
        self.container_id: str | None = self.task_cfg.get("container_id")
        # Merge data-only default open-vocabulary queries with any task-cfg overrides
        default_prompts = _load_default_object_prompts()
        task_prompts = dict(self.task_cfg.get("object_prompts") or {})
        self.object_prompts: dict[str, list[str]] = {}
        for oid in self.tracked_objects:
            if oid in task_prompts:
                self.object_prompts[oid] = list(task_prompts[oid])
            elif oid in default_prompts:
                self.object_prompts[oid] = list(default_prompts[oid])
        self.object_upright_axis: dict[str, str] = dict(self.task_cfg.get("object_upright_axis") or {})
        self.palm_grasp_offset_m: list[float] = list(
            (cfg.get("hand") or {}).get("palm_grasp_offset_m", [0.015, -0.04, 0.105])
        )
        self.bimanual: bool = bool(self.task_cfg.get("bimanual", False))

        # Per-episode visual & FK tracking state (100% zero GT, 100% task-agnostic)
        self._tracks: dict[str, dict[str, Any]] = {}
        self._rest_half_extents: dict[str, list[float]] = {}
        self._clean_view_count: dict[str, int] = {}
        self._winning_prompts: dict[str, str] = {}
        self._table_z_m: float | None = None
        self._held_state: dict[str, dict[str, Any] | None] = {"left": None, "right": None}
        self._arm_home_gp: dict[str, list[float]] = {}
        self._arm_prev_gp: dict[str, list[float]] = {}
        self._touched_since_cam: set[str] = set()
        self._sam3_calls = 0
        self._sam3_total_ms = 0.0
        self._last_sam3_step_index: int | None = None
        self._warned_gt_strip = False
        # Observation-validity metadata per track (observation age, visibility, consecutive SAM3 misses)
        self._track_meta: dict[str, dict[str, Any]] = {}
        self._confirmed_this_call: set[str] = set()
        self.stale_after_misses = 1
        self.expire_after_misses = 3
        self.stale_after_age_s = 120.0

    # ------------------------------------------------------------------ lifecycle & passthrough
    def check_sam3_health(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.sam3_url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=10.0) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def connect(self) -> None:
        health = self.check_sam3_health()
        if not health.get("ok"):
            raise RuntimeError(f"SAM 3 perception server unhealthy at {self.sam3_url}: {health}")
        self._base.connect()

    def close(self) -> None:
        self._base.close()

    def set_video_hud(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._base.set_video_hud(*args, **kwargs)

    def set_finger_drive(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._base.set_finger_drive(*args, **kwargs)

    def set_grasp_options(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._base.set_grasp_options(*args, **kwargs)

    def export_episode_video(self) -> dict[str, Any]:
        return self._base.export_episode_video()

    def execute_sdk_frame(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._base.execute_sdk_frame(*args, **kwargs)

    def execute_tactile_grasp(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return self._base.execute_tactile_grasp(*args, **kwargs)

    def evaluate_benchmark(self) -> dict[str, Any]:
        return self._base.evaluate_benchmark()

    def get_scene_identity(self) -> dict[str, Any]:
        fn = getattr(self._base, "get_scene_identity", None)
        return fn() if callable(fn) else {}

    def reset_episode(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        self._tracks.clear()
        self._rest_half_extents.clear()
        self._clean_view_count.clear()
        self._winning_prompts.clear()
        self._table_z_m = None
        self._held_state = {"left": None, "right": None}
        self._arm_home_gp.clear()
        self._arm_prev_gp.clear()
        self._touched_since_cam.clear()
        self._sam3_calls = 0
        self._sam3_total_ms = 0.0
        self._last_sam3_step_index = None
        self._track_meta.clear()
        self._confirmed_this_call.clear()
        return self._base.reset_episode(*args, **kwargs)

    def stats(self) -> dict[str, Any]:
        return {
            "perception_mode": "sam3_multiview",
            "sam3_url": self.sam3_url,
            "sam3_calls": self._sam3_calls,
            "sam3_total_ms": round(self._sam3_total_ms, 1),
            "sam3_mean_ms": round(self._sam3_total_ms / max(1, self._sam3_calls), 1),
            "table_z_est_m": round(self._table_z_m, 4) if self._table_z_m is not None else None,
            "winning_prompts": dict(self._winning_prompts),
        }

    # ------------------------------------------------------------------ tactile-gated FK tracking
    def _update_held_fk_tracking(self, payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
        """Update tactile-gated rigid hand-attachment tracking purely from FK + tactile sensors.

        Returns `fk_predictions`: dict[oid -> {center_w, root_quat_wxyz, arm}].
        """
        arms = ("left", "right") if self.bimanual else ("right",)
        fk_preds: dict[str, dict[str, Any]] = {}

        # Step 1: Validate existing held tracks & disengage if bilateral tactile contact dropped
        for arm in arms:
            thumb_f, opp_sum, engaged = _arm_tactile_summary(payload, arm)
            bilateral = (thumb_f >= 0.25) and (opp_sum >= 0.35 or engaged >= 1)
            hs = self._held_state.get(arm)
            if hs is not None and not bilateral:
                self._touched_since_cam.add(hs["oid"])
                self._held_state[arm] = None

        # Step 2: Engage new held track if bilateral tactile force activates near an untracked object
        currently_held_oids = {hs["oid"] for hs in self._held_state.values() if hs is not None}
        for arm in arms:
            if self._held_state.get(arm) is not None:
                continue
            thumb_f, opp_sum, engaged = _arm_tactile_summary(payload, arm)
            if not (thumb_f >= 0.30 and opp_sum >= 0.45 and engaged >= 1):
                continue
            fk = _arm_palm_and_grasp_pt(payload, arm, self.palm_grasp_offset_m)
            if fk is None:
                continue
            p_palm, R_palm, gp = fk
            # Pure geometric nearest-object latch (works for movable bowls/containers too;
            # prefers compact manipulable items over huge background surfaces >= 28 cm wide
            # when both are within reach of the grasp point).
            best_oid = None
            best_key = (2, 0.165)
            for oid, tr in self._tracks.items():
                if oid in currently_held_oids:
                    continue
                c = tr.get("center_w")
                if not c or len(c) < 3:
                    continue
                d = _dist3(gp, c)
                if d >= 0.165:
                    continue
                he = self._rest_half_extents.get(oid) or tr.get("half_extents_w") or [0.05, 0.05, 0.05]
                is_large_fixture = max(float(he[0]), float(he[1])) >= 0.14
                key = (1 if is_large_fixture else 0, d)
                if key < best_key:
                    best_key = key
                    best_oid = oid
            if best_oid is not None:
                tr = self._tracks[best_oid]
                R_pt = _mat_t(R_palm)
                off_in_palm = _mat_vec(R_pt, _vec_sub(tr["center_w"], p_palm))
                q_obj = tr.get("root_quat_wxyz") or [1.0, 0.0, 0.0, 0.0]
                R_obj_in_palm = _mat_mul(R_pt, quat_to_rotmat(q_obj))
                self._held_state[arm] = {
                    "oid": best_oid,
                    "offset_in_palm": off_in_palm,
                    "R_obj_in_palm": R_obj_in_palm,
                    "half_extents_w": list(tr.get("half_extents_w") or self._rest_half_extents.get(best_oid) or [0.04, 0.04, 0.04]),
                }
                currently_held_oids.add(best_oid)

        # Step 3: Propagate held objects forward with exact FK palm delta
        for arm in arms:
            hs = self._held_state.get(arm)
            if hs is None:
                continue
            fk = _arm_palm_and_grasp_pt(payload, arm, self.palm_grasp_offset_m)
            if fk is None:
                continue
            p_palm, R_palm, _ = fk
            oid = hs["oid"]
            c_fk = _vec_add(p_palm, _mat_vec(R_palm, hs["offset_in_palm"]))
            R_fk = _mat_mul(R_palm, hs["R_obj_in_palm"])
            q_fk = _rotmat_to_quat_wxyz(R_fk)
            fk_preds[oid] = {"center_w": c_fk, "root_quat_wxyz": q_fk, "arm": arm}
            if oid in self._tracks:
                self._tracks[oid]["center_w"] = list(c_fk)
                self._tracks[oid]["root_pos_w"] = list(c_fk)
                self._tracks[oid]["root_quat_wxyz"] = list(q_fk)
                if hs.get("half_extents_w"):
                    self._tracks[oid]["half_extents_w"] = list(hs["half_extents_w"])
                elif oid in self._rest_half_extents:
                    self._tracks[oid]["half_extents_w"] = list(self._rest_half_extents[oid])
                self._tracks[oid]["source"] = "sam3_fk_held"

        return fk_preds

    def _record_active_arm_interactions(self, payload: dict[str, Any]) -> list[list[float]]:
        """Track which resting objects were approached by an ACTIVE (non-parked-home) arm.

        Prevents a motionless arm parked at its episode-start home pose near a tabletop
        object from falsely triggering `near_any_hand` and disarming the anti-swap spatial gate.

        Returns `active_palm_pts`: current grasp points of arms that moved, left home, or
        have active tactile contact.
        """
        arms = ("left", "right") if self.bimanual else ("right",)
        active_palm_pts: list[list[float]] = []
        for arm in arms:
            fk = _arm_palm_and_grasp_pt(payload, arm, self.palm_grasp_offset_m)
            if fk is None:
                continue
            gp = fk[2]
            if arm not in self._arm_home_gp:
                self._arm_home_gp[arm] = list(gp)
            prev_gp = self._arm_prev_gp.get(arm)
            arm_moved = (prev_gp is not None) and (_dist3(gp, prev_gp) >= 0.008)
            away_from_home = _dist3(gp, self._arm_home_gp[arm]) >= 0.04
            thumb_f, opp_sum, _ = _arm_tactile_summary(payload, arm)
            has_contact = (thumb_f >= 0.20) or (opp_sum >= 0.25)
            self._arm_prev_gp[arm] = list(gp)

            if arm_moved or has_contact:
                prox_thr = 0.20
                active_palm_pts.append(gp)
            elif away_from_home:
                prox_thr = 0.14
                active_palm_pts.append(gp)
            else:
                # Motionless arm parked at initial home pose with zero tactile force
                prox_thr = 0.0

            if prox_thr > 0.0:
                for oid, tr in self._tracks.items():
                    c = tr.get("center_w")
                    if c and len(c) >= 3 and _dist3(gp, c) <= prox_thr:
                        self._touched_since_cam.add(oid)
        return active_palm_pts

    # ------------------------------------------------------------------ SAM 3 HTTP call
    def _call_sam3_server(
        self,
        payload: dict[str, Any],
        fk_preds: dict[str, dict[str, Any]],
    ) -> dict[str, Any] | None:
        cams = payload.get("cameras") or {}
        req_cams: dict[str, Any] = {}
        # Dynamically include all calibrated non-wrist pinhole cameras (preferred FIXED_CAM_IDS first)
        cand_cids = [cid for cid in FIXED_CAM_IDS if cid in cams] + [
            cid for cid in sorted(cams.keys())
            if cid not in FIXED_CAM_IDS and not cid.startswith("__") and not cid.startswith("cam_wrist")
        ]
        for cid in cand_cids:
            c = cams.get(cid)
            if not isinstance(c, dict):
                continue
            if str(c.get("camera_model", "pinhole")).lower() != "pinhole":
                continue
            rgb = c.get("rgb")
            if not isinstance(rgb, (bytes, bytearray)):
                continue
            if c.get("intrinsic") is None or c.get("extrinsic_cam_from_w") is None:
                continue
            cam_req = {
                "rgb_png_b64": base64.b64encode(bytes(rgb)).decode("ascii"),
                "intrinsic": c["intrinsic"],
                "extrinsic_cam_from_w": c["extrinsic_cam_from_w"],
                "width": int(c.get("width", 640)),
                "height": int(c.get("height", 480)),
                "camera_model": c.get("camera_model", "pinhole"),
            }
            depth_png = c.get("depth_png")
            if isinstance(depth_png, (bytes, bytearray)):
                cam_req["depth_png_b64"] = base64.b64encode(bytes(depth_png)).decode("ascii")
                cam_req["depth_scale"] = float(c.get("depth_scale", 10000.0))
            req_cams[cid] = cam_req
        has_any_depth = any("depth_png_b64" in cr for cr in req_cams.values())
        if len(req_cams) < 2 and not (has_any_depth and len(req_cams) >= 1):
            return None

        prev_objects: dict[str, Any] = {}
        for oid in self.tracked_objects:
            entry: dict[str, Any] = {"is_held": oid in fk_preds}
            if oid in fk_preds:
                entry["center_w"] = fk_preds[oid]["center_w"]
                entry["near_any_hand"] = True
            elif oid in self._tracks:
                pc = self._tracks[oid]["center_w"]
                entry["center_w"] = pc
                # Only mark near_any_hand if an ACTIVE (moved / non-home) arm actually
                # approached this object since the previous camera frame, or it was just released!
                was_held = self._tracks[oid].get("source") in (
                    "sam3_fk_held",
                    "sam3_rgbd_held",
                    "sam3_midair_fused",
                )
                entry["near_any_hand"] = bool((oid in self._touched_since_cam) or was_held)
            if oid in self._rest_half_extents:
                entry["rest_half_extents"] = list(self._rest_half_extents[oid])
            if oid in self._winning_prompts:
                entry["winning_prompt"] = self._winning_prompts[oid]
            prev_objects[oid] = entry

        debug_path = None
        if self.debug_dir is not None and self._sam3_calls < 25:
            debug_path = str(self.debug_dir / f"sam3_obs_{self._sam3_calls:03d}.png")

        body = {
            "cameras": req_cams,
            "tracked_objects": self.tracked_objects,
            "object_prompts": self.object_prompts,
            "object_upright_axis": self.object_upright_axis,
            "prev_objects": prev_objects,
            "table_z_prior_m": self._table_z_m,
            "debug_save_path": debug_path,
        }
        raw = json.dumps(body).encode("utf-8")
        req = urllib.request.Request(
            f"{self.sam3_url}/localize",
            data=raw,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        out: dict[str, Any] | None = None
        t0 = time.monotonic()
        last_err: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    out = json.loads(resp.read().decode("utf-8"))
                break
            except (TimeoutError, OSError, urllib.error.URLError) as exc:
                last_err = exc
                if attempt < 2:
                    wait_s = 1.5 * (attempt + 1)
                    print(
                        f"    [SAM3 感知重试 {attempt + 1}/2] /localize 超时或连接异常 ({exc})，{wait_s:.1f}s 后重试...",
                        flush=True,
                    )
                    time.sleep(wait_s)
        if out is None:
            print(f"    [SAM3 感知警告] /localize 连续失败，沿用上一帧/FK 追踪: {last_err}", flush=True)
            return None
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        self._sam3_calls += 1
        self._sam3_total_ms += elapsed_ms
        if not out.get("ok"):
            print(f"    [SAM3 感知警告] /localize 返回失败: {out.get('error')}", flush=True)
            return None
        return out

    def _merge_sam3_results(
        self,
        sam3_out: dict[str, Any],
        payload: dict[str, Any],
        fk_preds: dict[str, dict[str, Any]],
        active_palm_pts: list[list[float]] | None = None,
    ) -> None:
        if self._table_z_m is None and sam3_out.get("table_z_m") is not None:
            self._table_z_m = float(sam3_out["table_z_m"])

        # Collect active palm positions (excluding motionless home-parked arms)
        if active_palm_pts is None:
            active_palm_pts = []
            for arm in (("left", "right") if self.bimanual else ("right",)):
                fk = _arm_palm_and_grasp_pt(payload, arm, self.palm_grasp_offset_m)
                if fk is None:
                    continue
                gp = fk[2]
                home_gp = self._arm_home_gp.get(arm)
                if home_gp is None or _dist3(gp, home_gp) >= 0.04:
                    active_palm_pts.append(gp)

        vis_objs: dict[str, dict[str, Any]] = sam3_out.get("scene_objects_w") or {}
        touched_snapshot = set(self._touched_since_cam)

        for oid, vis in vis_objs.items():
            if vis.get("prompt_used"):
                self._winning_prompts[oid] = str(vis["prompt_used"])

            # 1. Held object in midair (including movable bowls/containers):
            #    - With calibrated RGB-D (`source == "sam3_rgbd"`): fuse live metric 3D
            #      position (capturing real 1.5-4 cm gravity sag & lateral shift while
            #      anchoring the unoccluded bottom/top extreme against finger occlusion)
            #      and live 3D orientation (for elongated/planar bodies), then re-anchor
            #      the FK palm offset so subsequent `include_cameras=False` IK/place steps
            #      propagate the exact sagged + tilted pose!
            #    - With legacy pure-RGB (`source != "sam3_rgbd"`): keep strict FK propagation
            #      to avoid oblique camera-ray bevel tilt artifacts.
            if oid in fk_preds:
                fk_p = fk_preds[oid]
                arm = fk_p["arm"]
                hs = self._held_state.get(arm)
                rest_he = self._rest_half_extents.get(oid) or list(vis["half_extents_w"])
                vis_he = list(vis.get("half_extents_w") or rest_he)
                n_views = len(vis.get("views_used") or [])
                is_rgbd = vis.get("source") == "sam3_rgbd"
                num_pts = int(vis.get("num_voxels") or 0)
                d_fk = _dist3(vis["center_w"], fk_p["center_w"])

                if is_rgbd and num_pts >= 20 and d_fk <= 0.16:
                    fk_arm = _arm_palm_and_grasp_pt(payload, arm, self.palm_grasp_offset_m)
                    p_palm = fk_arm[0] if fk_arm is not None else None
                    R_palm = fk_arm[1] if fk_arm is not None else None

                    z_lo_vis = float(vis["center_w"][2]) - float(vis_he[2])
                    z_hi_vis = float(vis["center_w"][2]) + float(vis_he[2])
                    h_vis = max(0.0, z_hi_vis - z_lo_vis)
                    rest_h = 2.0 * float(rest_he[2])
                    rest_d = 2.0 * max(float(rest_he[0]), float(rest_he[1]))
                    ref_aspect_z = float(rest_he[2]) / max(float(rest_he[0]), float(rest_he[1]), 1e-4)

                    use_vis_ori = (
                        n_views >= 2
                        and (ref_aspect_z >= 1.15 or ref_aspect_z <= 0.35)
                        and h_vis >= 0.45 * rest_h
                        and vis.get("root_quat_wxyz") is not None
                    )
                    if use_vis_ori:
                        q_fused = list(vis["root_quat_wxyz"])
                        tilt_fused = float(vis.get("tilt_deg") or 0.0)
                    else:
                        q_fused = list(fk_p["root_quat_wxyz"])
                        R_f = quat_to_rotmat(q_fused)
                        ua = str(self.object_upright_axis.get(oid, "z")).lower()
                        col = {"x": 0, "y": 1, "z": 2}.get(ua, 2)
                        tilt_fused = math.degrees(math.acos(max(-1.0, min(1.0, abs(float(R_f[2][col]))))))

                    th = math.radians(tilt_fused)
                    h_rot = rest_h * abs(math.cos(th)) + rest_d * abs(math.sin(th))
                    out_hz = 0.5 * max(h_vis, h_rot)
                    out_he = [
                        max(float(vis_he[0]), float(rest_he[0])),
                        max(float(vis_he[1]), float(rest_he[1])),
                        out_hz,
                    ]

                    # Anchor the unoccluded extreme (bottom for top-down/side grasp, top only
                    # when the palm is physically underneath the object supporting from below)
                    # so `cz - out_hz == z_lo_vis` is invariant to fingers occluding the upper
                    # 20-40% of the object.
                    fk_z_lo = float(fk_p["center_w"][2]) - float(rest_he[2])
                    gp_arm = fk_arm[2] if fk_arm is not None else None
                    palm_underneath = (
                        p_palm is not None
                        and gp_arm is not None
                        and p_palm[2] < (z_lo_vis + 0.02)
                        and gp_arm[2] < float(vis["center_w"][2])
                    )
                    if palm_underneath:
                        cz = z_hi_vis - out_hz
                    elif h_vis >= 0.35 * rest_h and (z_lo_vis <= fk_z_lo + 0.025 or h_vis >= 0.85 * h_rot):
                        cz = z_lo_vis + out_hz
                    else:
                        cz = float(fk_p["center_w"][2])

                    if n_views >= 2:
                        cx, cy = float(vis["center_w"][0]), float(vis["center_w"][1])
                    else:
                        cx = float(fk_p["center_w"][0]) + max(
                            -0.08, min(0.08, float(vis["center_w"][0]) - float(fk_p["center_w"][0]))
                        )
                        cy = float(fk_p["center_w"][1]) + max(
                            -0.08, min(0.08, float(vis["center_w"][1]) - float(fk_p["center_w"][1]))
                        )

                    c_fused = [cx, cy, cz]
                    merged = copy.deepcopy(vis)
                    merged["center_w"] = c_fused
                    merged["root_pos_w"] = list(c_fused)
                    merged["root_quat_wxyz"] = q_fused
                    merged["half_extents_w"] = out_he
                    merged["tilt_deg"] = round(tilt_fused, 2)
                    merged["source"] = "sam3_rgbd_held"
                    self._tracks[oid] = merged

                    if hs is not None and hs.get("oid") == oid and p_palm is not None and R_palm is not None:
                        R_pt = _mat_t(R_palm)
                        hs["offset_in_palm"] = _mat_vec(R_pt, _vec_sub(c_fused, p_palm))
                        hs["R_obj_in_palm"] = _mat_mul(R_pt, quat_to_rotmat(q_fused))
                        hs["half_extents_w"] = list(out_he)
                else:
                    merged = copy.deepcopy(self._tracks.get(oid) or vis)
                    merged["center_w"] = list(fk_p["center_w"])
                    merged["root_pos_w"] = list(fk_p["center_w"])
                    merged["root_quat_wxyz"] = list(fk_p["root_quat_wxyz"])
                    merged["half_extents_w"] = list((hs or {}).get("half_extents_w") or rest_he)
                    merged["views_used"] = list(vis.get("views_used") or [])
                    merged["source"] = "sam3_fk_held"
                    self._tracks[oid] = merged
                self._touched_since_cam.discard(oid)
                self._confirmed_this_call.add(oid)
                continue

            # 2. Resting (non-held) object (100% task-agnostic, zero container_id special cases)
            prev = self._tracks.get(oid)
            was_held = prev is not None and prev.get("source") in (
                "sam3_fk_held",
                "sam3_rgbd_held",
                "sam3_midair_fused",
            )
            touched = (oid in touched_snapshot) or was_held
            min_active_palm_d = min((_dist3(pp, vis["center_w"]) for pp in active_palm_pts), default=1.0)
            n_views = len(vis.get("views_used") or [])
            is_rgbd = vis.get("source") == "sam3_rgbd"
            rest_he = self._rest_half_extents.get(oid)
            clean_views = self._clean_view_count.get(oid, 0)

            shrunk_badly = False
            bloated_badly = False
            if rest_he is not None:
                vis_he = vis.get("half_extents_w") or rest_he
                ratios = [float(vis_he[k]) / max(float(rest_he[k]), 1e-3) for k in range(3)]
                shrunk_badly = (min(ratios[0], ratios[1]) < 0.72) or (ratios[2] < 0.72)
                bloated_badly = max(ratios) > 1.38
            lost_views = (clean_views >= 4) and (n_views < clean_views)
            rms_px = vis.get("silhouette_rms_px")
            poor_fit = (rms_px is not None) and (float(rms_px) > 2.5)
            is_degraded = shrunk_badly or bloated_badly or lost_views or poor_fit

            if prev is not None:
                jump = _dist3(vis["center_w"], prev["center_w"])

                # (a) Pure interaction-based anti-teleport / anti-swap gate:
                #     - Untouched resting objects cannot teleport >14 cm.
                #     - Touched resting objects cannot jump >38 cm.
                #     - Just-released objects allow up to 45 cm (covers transit-height drop/bounce).
                max_jump = 0.45 if was_held else (0.38 if touched else 0.14)
                if jump > max_jump:
                    continue

                # (a2) Rotation-invariant 3D size-consistency guard against clutter distractors:
                #      When a resting object is clearly separated from all active hands (>= 14 cm)
                #      and we have its Frame-0 self-measured rest extents, reject any candidate
                #      whose 3D diagonal/max-extent/volume is severely mismatched (e.g. a small
                #      clutter fruit mis-labeled as a larger box/can) even if it fell inside max_jump.
                if rest_he is not None and min_active_palm_d >= 0.14 and jump > 0.06:
                    vis_he_chk = vis.get("half_extents_w") or rest_he
                    ref_dims = sorted(max(2.0 * float(h), 0.015) for h in rest_he)
                    cand_dims = sorted(max(2.0 * float(h), 0.010) for h in vis_he_chk)
                    max_r = cand_dims[2] / max(ref_dims[2], 1e-4)
                    diag_r = math.sqrt(sum(x * x for x in cand_dims)) / max(
                        math.sqrt(sum(x * x for x in ref_dims)), 1e-4
                    )
                    vol_r = (cand_dims[0] * cand_dims[1] * cand_dims[2]) / max(
                        ref_dims[0] * ref_dims[1] * ref_dims[2], 1e-7
                    )
                    if max_r < 0.55 or diag_r < 0.58 or vol_r < 0.25 or max_r > 1.85 or diag_r > 1.75 or vol_r > 5.0:
                        continue

                # (b) Cross-object collision guard: reject candidates that jump onto
                #     another untouched resting object's confirmed spot.
                if jump > 0.10:
                    collides_other = False
                    for other_oid, other_tr in self._tracks.items():
                        if other_oid == oid or other_oid in fk_preds:
                            continue
                        if other_oid in touched_snapshot:
                            continue
                        oc = other_tr.get("center_w")
                        ohe = other_tr.get("half_extents_w") or [0.05, 0.05, 0.05]
                        # Never block placing/landing inside a larger stationary footprint (>= 24 cm)
                        if max(float(ohe[0]), float(ohe[1])) >= 0.12:
                            continue
                        if oc and _dist2(vis["center_w"], oc) < 0.045 and abs(vis["center_w"][2] - oc[2]) < 0.06:
                            collides_other = True
                            break
                    if collides_other:
                        continue

                # (c) Pure geometric occupant-occlusion guard for stationary large footprints
                #     (>= 24 cm wide, e.g. trays/shelves/appliances): if the object itself did
                #     not move (XY <= 2.5 cm, bottom Z <= 2.0 cm) and another tracked object sits
                #     inside its XY footprint, preserve its clean uninflated geometry so items
                #     placed inside it never bloat its height.
                if rest_he is not None and max(float(rest_he[0]), float(rest_he[1])) >= 0.12:
                    prev_c = prev["center_w"]
                    prev_he = prev.get("half_extents_w") or rest_he
                    prev_z_lo = float(prev_c[2]) - float(prev_he[2])
                    vis_z_lo = float(vis["center_w"][2]) - float((vis.get("half_extents_w") or rest_he)[2])
                    if _dist2(vis["center_w"], prev_c) <= 0.025 and abs(vis_z_lo - prev_z_lo) <= 0.020:
                        has_occupant = False
                        for other_oid, other_tr in self._tracks.items():
                            if other_oid == oid or other_oid in fk_preds:
                                continue
                            oc = other_tr.get("center_w")
                            if oc and (
                                abs(float(oc[0]) - float(prev_c[0])) <= float(prev_he[0]) + 0.02
                                and abs(float(oc[1]) - float(prev_c[1])) <= float(prev_he[1]) + 0.02
                            ):
                                has_occupant = True
                                break
                        if has_occupant:
                            self._touched_since_cam.discard(oid)
                            self._confirmed_this_call.add(oid)
                            continue

                # (d) Arm line-of-sight occlusion guard for untouched resting objects:
                if not touched:
                    if is_degraded or jump <= 0.012:
                        # Detected at (or near) its previous location: presence re-confirmed, geometry kept.
                        if jump <= 0.05:
                            self._confirmed_this_call.add(oid)
                        continue
                else:
                    # Touched / just-released resting object:
                    # Under calibrated RGB-D with >=2 views and clear hand separation (>= 14 cm),
                    # ALWAYS preserve the true live 3D extents (correctly reflects toppled cans,
                    # flipped bowls, and opened articulated doors!). Only fall back to `rest_he`
                    # during active hand overlap or legacy pure-RGB visual-hull degradation.
                    genuinely_toppled = (float(vis.get("tilt_deg", 0.0)) >= 30.0) and (n_views >= 2)
                    rgbd_clear_obs = is_rgbd and (n_views >= 2) and (min_active_palm_d >= 0.14)
                    if (not genuinely_toppled) and (not rgbd_clear_obs) and (rest_he is not None) and (
                        min_active_palm_d < 0.20 or shrunk_badly or bloated_badly
                    ):
                        vis = copy.deepcopy(vis)
                        vis["half_extents_w"] = list(rest_he)

            self._tracks[oid] = copy.deepcopy(vis)
            self._touched_since_cam.discard(oid)
            self._confirmed_this_call.add(oid)
            if (oid not in self._rest_half_extents) or (
                (not touched)
                and (not is_degraded)
                and (min_active_palm_d > 0.25)
                and (n_views >= clean_views)
            ):
                self._rest_half_extents[oid] = list(vis["half_extents_w"])
                self._clean_view_count[oid] = max(clean_views, n_views)

    # ------------------------------------------------------------------ observation validity
    def _update_track_validity(
        self,
        *,
        sam3_ok: bool,
        fk_preds: dict[str, dict[str, Any]],
        sim_t: float,
        step: Any,
    ) -> None:
        """After every SAM 3 attempt, update per-object observation age / visibility / consecutive misses."""
        for oid in list(self._tracks.keys()):
            meta = self._track_meta.setdefault(oid, {"consecutive_misses": 0})
            if oid in fk_preds:
                meta["held_fk"] = True
                if sam3_ok and oid in self._confirmed_this_call:
                    meta["last_measured_sim_time_s"] = sim_t
                    meta["last_measured_step"] = step
                    meta["consecutive_misses"] = 0
                continue
            meta["held_fk"] = False
            if sam3_ok and oid in self._confirmed_this_call:
                meta["last_measured_sim_time_s"] = sim_t
                meta["last_measured_step"] = step
                meta["consecutive_misses"] = 0
                meta["last_measured_source"] = str(self._tracks[oid].get("source") or "sam3")
            else:
                meta["consecutive_misses"] = int(meta.get("consecutive_misses", 0)) + 1

    def _annotated_tracks(self, *, fk_preds: dict[str, dict[str, Any]], sim_t: float) -> dict[str, dict[str, Any]]:
        """Deep-copy tracks and attach observation age, visibility, current source state, and re-observe flags."""
        out: dict[str, dict[str, Any]] = {}
        for oid, tr in self._tracks.items():
            o = copy.deepcopy(tr)
            meta = self._track_meta.get(oid) or {}
            misses = int(meta.get("consecutive_misses", 0))
            t_meas = meta.get("last_measured_sim_time_s")
            age_s = (sim_t - float(t_meas)) if (t_meas is not None and sim_t) else None
            if oid in fk_preds:
                state = "held_fk"
            elif t_meas is None and misses == 0:
                state = "measured"
            elif misses >= self.expire_after_misses:
                state = "expired"
            elif misses >= self.stale_after_misses or (age_s is not None and age_s > self.stale_after_age_s):
                state = "stale_hold"
            else:
                state = "measured"
            o["track_state"] = state
            o["visible_last_sam3"] = misses == 0
            o["consecutive_misses"] = misses
            o["obs_age_s"] = round(age_s, 2) if age_s is not None else None
            o["last_measured_step"] = meta.get("last_measured_step")
            o["requires_reobserve"] = state in ("stale_hold", "expired")
            if state in ("stale_hold", "expired"):
                o["last_measured_source"] = str(meta.get("last_measured_source") or tr.get("source") or "sam3")
                o["source"] = "stale_hold" if state == "stale_hold" else "expired_hold"
                o["pose_confidence"] = "low" if state == "stale_hold" else "none"
            elif state == "held_fk":
                o["pose_confidence"] = "fk_propagated"
            else:
                o["pose_confidence"] = "high" if o.get("tilt_known", True) else "position_only"
            out[oid] = o
        return out

    # ------------------------------------------------------------------ main observation hook
    def get_observation(
        self,
        include_cameras: bool = True,
        focus_point_w: list[float] | None = None,
    ) -> dict[str, Any]:
        payload = self._base.get_observation(include_cameras=include_cameras, focus_point_w=focus_point_w)

        # Hard zero-GT guarantee: strip any simulator GT if server ever returned it
        if payload.get("scene_objects_w"):
            if not self._warned_gt_strip:
                print(
                    "[SAM3PerceptionClient] WARNING: underlying sim server sent non-empty scene_objects_w; "
                    "stripping simulator GT to enforce zero-GT mode!",
                    flush=True,
                )
                self._warned_gt_strip = True
            payload["scene_objects_w"] = {}
        payload["detected_object_bbox_w"] = {}
        payload.pop("official_stage_status", None)

        # Always run zero-latency tactile-gated FK tracking & active-arm interaction tracking first
        fk_preds = self._update_held_fk_tracking(payload)
        active_palm_pts = self._record_active_arm_interactions(payload)

        # When fresh cameras are captured, call SAM 3 multi-view localizer —
        # skipping only the pre-grasp hover snapshot (`focus_point_w is not None`)
        # once all tracked objects are already cleanly localized, because the hovering
        # hand is directly occluding the target in `cam_overhead` right before descent.
        all_tracked_ready = all(oid in self._tracks for oid in self.tracked_objects)
        cur_step = payload.get("step_index")
        same_step_cached = (
            cur_step is not None
            and self._last_sam3_step_index is not None
            and int(cur_step) == self._last_sam3_step_index
            and all_tracked_ready
        )
        need_sam3 = bool(include_cameras) and (focus_point_w is None or not all_tracked_ready) and (not same_step_cached)
        sim_t = float(payload.get("sim_time_s") or 0.0)
        if need_sam3:
            self._confirmed_this_call = set()
            sam3_out = self._call_sam3_server(payload, fk_preds)
            if sam3_out is not None:
                self._merge_sam3_results(sam3_out, payload, fk_preds, active_palm_pts=active_palm_pts)
            self._update_track_validity(sam3_ok=sam3_out is not None, fk_preds=fk_preds, sim_t=sim_t, step=cur_step)
            if sam3_out is not None:
                if cur_step is not None:
                    self._last_sam3_step_index = int(cur_step)
                if self._sam3_calls <= 2:
                    t_ms = (sam3_out.get("timing_ms") or {}).get("total", 0.0)
                    gmode = sam3_out.get("geometry_mode", "sam3_multiview")
                    print(
                        f"    [SAM3 零真值感知 #{self._sam3_calls} ({gmode})] 定位 {len(self._tracks)}/{len(self.tracked_objects)} 物体 | "
                        f"table_z={self._table_z_m:.4f}m | 耗时 {t_ms:.0f}ms"
                        if self._table_z_m is not None
                        else f"    [SAM3 零真值感知 #{self._sam3_calls} ({gmode})] 定位 {len(self._tracks)}/{len(self.tracked_objects)} 物体 | 耗时 {t_ms:.0f}ms",
                        flush=True,
                    )

        # Populate payload with pure zero-GT SAM 3 + FK estimates, annotated with observation validity
        payload["scene_objects_w"] = self._annotated_tracks(fk_preds=fk_preds, sim_t=sim_t)
        if self.primary_obj_id in self._tracks:
            prim = self._tracks[self.primary_obj_id]
            payload["detected_object_bbox_w"] = {
                "center_w": list(prim["center_w"]),
                "half_extents_w": list(prim["half_extents_w"]),
                "source": prim.get("source", "sam3_multiview"),
            }
        return payload
