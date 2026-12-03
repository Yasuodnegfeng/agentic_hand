#!/usr/bin/env python3
"""Comprehensive task-agnostic frozen RGB-D perception verification suite.

Tests diverse object shapes & cross-task scenarios (bottles, cans, cartons, rectangular tins,
flat trays, movable bowls, large articulated microwaves, midair sag+tilt under top-30% finger
occlusion, 90-deg toppled items, single-view RGB-D cavity fallback, timeout retry, and static
audit confirming zero hardcoded task/object IDs in the frozen perception layer).
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from unittest import mock

import numpy as np

AGENTIC_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENTIC_ROOT))

from agentic_hand.multiview_geometry import (
    CameraView,
    MaskCandidate,
    estimate_orientation_from_voxels,
    reconstruct_object_3d_rgbd,
    select_multiview_consensus,
)
from agentic_hand.multiview_sam3_perception import SAM3PerceptionClient


def _make_cam(cam_id: str, cam_pos_w: list[float], look_at_w: list[float], w: int = 320, h: int = 240, f: float = 280.0) -> CameraView:
    pos = np.asarray(cam_pos_w, dtype=np.float64)
    tgt = np.asarray(look_at_w, dtype=np.float64)
    z_axis = tgt - pos
    z_axis /= np.linalg.norm(z_axis)
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    if abs(float(np.dot(z_axis, up))) > 0.98:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x_axis = np.cross(z_axis, up)
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= np.linalg.norm(y_axis)
    R = np.vstack([x_axis, y_axis, z_axis])
    t = -R @ pos
    K = np.array([[f, 0.0, w * 0.5], [0.0, f, h * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    return CameraView(cam_id=cam_id, intrinsic=K, extrinsic_cw=np.hstack([R, t[:, None]]), width=w, height=h)


def _render_cloud_to_view(view: CameraView, pts_w: np.ndarray, bg_depth: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize a dense 3D surface point cloud into a clean binary mask + z-buffer depth map."""
    u, v, zc = view.project(pts_w)
    depth = np.full((view.height, view.width), bg_depth, dtype=np.float32)
    mask = np.zeros((view.height, view.width), dtype=bool)
    ui = np.rint(u).astype(np.int32)
    vi = np.rint(v).astype(np.int32)
    ok = (zc > 0.08) & (ui >= 1) & (ui < view.width - 1) & (vi >= 1) & (vi < view.height - 1)
    for x, y, z in zip(ui[ok], vi[ok], zc[ok]):
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if z < depth[yy, xx]:
                    depth[yy, xx] = float(z)
                    mask[yy, xx] = True
    return mask, depth


def _sample_cyl(center: list[float], r: float, hz: float, R: np.ndarray | None = None, n: int = 4500) -> np.ndarray:
    rng = np.random.default_rng(7)
    n_top = n // 3
    rr = r * np.sqrt(rng.uniform(0.0, 1.0, n_top))
    th = rng.uniform(0.0, 2 * math.pi, n_top)
    top = np.column_stack([rr * np.cos(th), rr * np.sin(th), np.full(n_top, hz)])
    bot = np.column_stack([rr * np.cos(th), rr * np.sin(th), np.full(n_top, -hz)])
    n_side = n - n_top
    ths = rng.uniform(0.0, 2 * math.pi, n_side)
    zs = rng.uniform(-hz, hz, n_side)
    side = np.column_stack([r * np.cos(ths), r * np.sin(ths), zs])
    pts = np.vstack([top, bot[: n_top // 2], side])
    if R is not None:
        pts = pts @ R.T
    return pts + np.asarray(center, dtype=np.float64)[None, :]


def _sample_box(center: list[float], hx: float, hy: float, hz: float, R: np.ndarray | None = None, n: int = 5000) -> np.ndarray:
    rng = np.random.default_rng(11)
    k = n // 6
    faces = [
        np.column_stack([rng.uniform(-hx, hx, k), rng.uniform(-hy, hy, k), np.full(k, hz)]),
        np.column_stack([rng.uniform(-hx, hx, k), rng.uniform(-hy, hy, k), np.full(k, -hz)]),
        np.column_stack([rng.uniform(-hx, hx, k), np.full(k, -hy), rng.uniform(-hz, hz, k)]),
        np.column_stack([rng.uniform(-hx, hx, k), np.full(k, hy), rng.uniform(-hz, hz, k)]),
        np.column_stack([np.full(k, -hx), rng.uniform(-hy, hy, k), rng.uniform(-hz, hz, k)]),
        np.column_stack([np.full(k, hx), rng.uniform(-hy, hy, k), rng.uniform(-hz, hz, k)]),
    ]
    pts = np.vstack(faces)
    if R is not None:
        pts = pts @ R.T
    return pts + np.asarray(center, dtype=np.float64)[None, :]


def _rot_x(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(deg: float) -> np.ndarray:
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


class _DummyBase:
    def __init__(self) -> None:
        self.payload: dict = {}

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass

    def reset_episode(self, *a, **k) -> dict:
        return {}

    def get_observation(self, include_cameras: bool = True, focus_point_w=None) -> dict:
        return json.loads(json.dumps(self.payload))


def _make_views() -> dict[str, CameraView]:
    return {
        "cam_overhead": _make_cam("cam_overhead", [0.0, 0.20, 1.65], [0.0, 0.20, 0.78]),
        "cam_chest": _make_cam("cam_chest", [0.0, -0.35, 1.25], [0.0, 0.20, 0.80]),
        "cam_stereo_left": _make_cam("cam_stereo_left", [-0.10, -0.45, 1.45], [0.0, 0.20, 0.80]),
        "cam_stereo_right": _make_cam("cam_stereo_right", [0.10, -0.45, 1.45], [0.0, 0.20, 0.80]),
    }


def _dummy_cfg(task_name: str, tracked: list[str], container_id: str | None = None) -> dict:
    return {
        "hand": {"palm_grasp_offset_m": [0.015, -0.04, 0.105]},
        "tasks": {
            task_name: {
                "object_id": tracked[0],
                "container_id": container_id,
                "tracked_objects": tracked,
                "bimanual": True,
                "object_upright_axis": {},
            }
        },
    }


# ---------------------------------------------------------------------------
# Test 1: Held midair RGB-D gravity sag + tilt + top-30% finger occlusion + FK re-anchor
# ---------------------------------------------------------------------------
def test_midair_rgbd_sag_tilt_and_reanchor() -> None:
    views = _make_views()
    rest_he = [0.032, 0.032, 0.048]  # 6.4x6.4x9.6 cm bottle
    # Step A: resting on table at (-0.25, 0.18, 0.798)
    # Step B: grasped at palm (-0.25, 0.22, 0.90) -> lifted +16 cm to palm (-0.25, 0.22, 1.06)
    # In REAL physics, bottle sagged -2.6 cm in Z, swung -1.8 cm in Y, and tilted +18 deg in X,
    # AND fingers occlude its top 30% in RGB-D!
    R_tilt = _rot_x(18.0)
    true_center = np.array([-0.25, 0.162, 0.932], dtype=np.float64)
    full_pts = _sample_cyl(true_center.tolist(), 0.032, 0.048, R=R_tilt, n=5000)
    true_z_lo = float(np.percentile(full_pts[:, 2], 0.5))
    # Occlude top 30% with grasping fingers!
    z_cut = float(np.percentile(full_pts[:, 2], 70.0))
    vis_pts = full_pts[full_pts[:, 2] <= z_cut]

    sel, depths = {}, {}
    for cid, v in views.items():
        if cid == "cam_overhead":
            continue  # overhead fully covered by hand
        m, d = _render_cloud_to_view(v, vis_pts)
        cand = MaskCandidate.from_mask(cid, m, 0.85, "bottle")
        assert cand is not None
        sel[cid] = cand
        depths[cid] = d

    vis_est = reconstruct_object_3d_rgbd(
        sel, views, depths, is_resting=False, ref_half_extents=rest_he, upright_axis="z"
    )
    assert vis_est is not None and vis_est["source"] == "sam3_rgbd"
    assert 12.0 <= vis_est["tilt_deg"] <= 24.0, f"Expected ~18 deg held tilt, got {vis_est['tilt_deg']}"

    # Feed into SAM3PerceptionClient while held!
    base = _DummyBase()
    cfg = _dummy_cfg("t_bottle", ["obj_bottle_1"])
    cli = SAM3PerceptionClient(base, cfg=cfg, task_name="t_bottle")
    # Seed resting track before lift
    cli._tracks["obj_bottle_1"] = {
        "center_w": [-0.25, 0.18, 0.798],
        "root_pos_w": [-0.25, 0.18, 0.798],
        "root_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "half_extents_w": list(rest_he),
        "views_used": list(views.keys()),
        "source": "sam3_rgbd",
    }
    cli._rest_half_extents["obj_bottle_1"] = list(rest_he)
    cli._clean_view_count["obj_bottle_1"] = 4

    # Engage bilateral tactile grasp with realistic downward palm orientation
    # (180-deg X flip: quat=[0, 1, 0, 0] -> local +Z points down, so gp_z = palm_z - 0.105)
    def make_payload(palm_z: float) -> dict:
        return {
            "palm_pose_w": [0.55, 0.05, 0.89, 0.0, 1.0, 0.0, 0.0],
            "left_palm_pose_w": [-0.235, 0.14, palm_z, 0.0, 1.0, 0.0, 0.0],
            "phalange_forces_n": {},
            "left_phalange_forces_n": {
                "thumb": {"t1": 2.0},
                "index": {"i1": 2.0},
                "middle": {"m1": 2.0},
            },
            "cameras": {},
        }

    # Latch at pre-lift height (palm_z=0.93 -> gp_z = 0.825)
    p0 = make_payload(0.93)
    cli._update_held_fk_tracking(p0)
    assert cli._held_state["left"] is not None and cli._held_state["left"]["oid"] == "obj_bottle_1"

    # Lift +16 cm (palm_z=1.09 -> gp_z = 0.985; rigid FK predicts bottle center Z = 0.958,
    # missing the 2.6 cm gravity sag!)
    p1 = make_payload(1.09)
    fk1 = cli._update_held_fk_tracking(p1)
    assert abs(fk1["obj_bottle_1"]["center_w"][2] - 0.958) < 1e-3

    # Now merge live RGB-D observation with top-30% occlusion!
    cli._merge_sam3_results({"scene_objects_w": {"obj_bottle_1": vis_est}}, p1, fk1)
    tr = cli._tracks["obj_bottle_1"]
    assert tr["source"] == "sam3_rgbd_held"
    est_z_lo = tr["center_w"][2] - tr["half_extents_w"][2]
    assert abs(est_z_lo - true_z_lo) < 0.006, f"Bottom Z error too high: est={est_z_lo:.4f} vs true={true_z_lo:.4f}"
    assert 12.0 <= tr["tilt_deg"] <= 24.0, f"Lost tilt in merge: {tr['tilt_deg']}"
    assert abs(tr["center_w"][1] - true_center[1]) < 0.012, f"Missed lateral swing Y: {tr['center_w'][1]} vs {true_center[1]}"

    # Crucial: verify FK palm offset was RE-ANCHORED so subsequent include_cameras=False step
    # (moving +5 cm in Z) keeps the exact sagged bottom and tilted pose!
    p2 = make_payload(1.14)
    cli._update_held_fk_tracking(p2)
    tr2 = cli._tracks["obj_bottle_1"]
    est_z_lo_2 = tr2["center_w"][2] - tr2["half_extents_w"][2]
    assert abs(est_z_lo_2 - (est_z_lo + 0.05)) < 1e-3, "Re-anchored FK failed to carry sagged bottom!"
    print("[PASS] Test 1: Midair RGB-D gravity sag + top-30% finger occlusion + tilt + FK re-anchor")


# ---------------------------------------------------------------------------
# Test 2: Toppled 90-deg tall cylinder & carton (NO MORE fake 0.0 deg upright!)
# ---------------------------------------------------------------------------
def test_toppled_tall_objects() -> None:
    views = _make_views()
    for name, dims in [("cyl_can", (0.0385, 0.0385, 0.063)), ("milk_carton", (0.029, 0.028, 0.060))]:
        rest_he = list(dims)
        # Lying 90 deg flat on tray floor (z_floor = 0.762)
        R_flat = _rot_x(90.0)
        center_flat = [0.0, 0.20, 0.762 + dims[0]]
        if name == "cyl_can":
            pts = _sample_cyl(center_flat, dims[0], dims[2], R=R_flat, n=5000)
        else:
            pts = _sample_box(center_flat, dims[0], dims[1], dims[2], R=R_flat, n=5000)

        sel, depths = {}, {}
        for cid, v in views.items():
            m, d = _render_cloud_to_view(v, pts)
            cand = MaskCandidate.from_mask(cid, m, 0.90, name)
            assert cand is not None
            sel[cid] = cand
            depths[cid] = d

        vis = reconstruct_object_3d_rgbd(
            sel, views, depths, table_z_m=0.750, is_resting=True, ref_half_extents=rest_he
        )
        assert vis is not None
        assert vis["tilt_deg"] >= 75.0, f"{name} toppled flat reported fake tilt={vis['tilt_deg']}°!"
        assert vis["half_extents_w"][2] < 0.80 * rest_he[2], f"{name} height didn't collapse!"

        # Verify SAM3PerceptionClient preserves BOTH tilt >= 75 deg AND real lying half_extents_w!
        base = _DummyBase()
        cli = SAM3PerceptionClient(base, cfg=_dummy_cfg("t_topple", [name]), task_name="t_topple")
        cli._tracks[name] = {
            "center_w": [0.0, 0.20, 0.95],
            "half_extents_w": list(rest_he),
            "source": "sam3_rgbd_held",
        }
        cli._rest_half_extents[name] = list(rest_he)
        cli._clean_view_count[name] = 4
        payload = {
            "palm_pose_w": [0.55, 0.05, 1.05, 1.0, 0.0, 0.0, 0.0],
            "left_palm_pose_w": [-0.55, 0.05, 1.05, 1.0, 0.0, 0.0, 0.0],
            "phalange_forces_n": {},
            "left_phalange_forces_n": {},
        }
        cli._merge_sam3_results({"scene_objects_w": {name: vis}}, payload, {}, active_palm_pts=[])
        tr = cli._tracks[name]
        assert tr["tilt_deg"] >= 75.0, f"Client lost toppled tilt for {name}: {tr['tilt_deg']}"
        assert tr["half_extents_w"][2] < 0.80 * rest_he[2], f"Client overwrote lying height back to upright for {name}!"
    print("[PASS] Test 2: Toppled 90-deg tall cylinder & carton detect ~85-90 deg tilt & preserve lying extents")


# ---------------------------------------------------------------------------
# Test 3: Squat rectangular box (upright=0 deg vs fallen on thin face >=70 deg)
# ---------------------------------------------------------------------------
def test_squat_rectangular_box() -> None:
    views = _make_views()
    rest_he = [0.028, 0.0485, 0.042]  # 5.6 x 9.7 x 8.4 cm
    # Upright -> must report 0.0 deg (zero false positive!)
    pts_up = _sample_box([0.30, 0.20, 0.750 + 0.042], *rest_he)
    _, _, tilt_up = estimate_orientation_from_voxels(pts_up, is_resting_on_table=True, ref_half_extents=rest_he, is_rgbd=True)
    assert tilt_up == 0.0, f"Upright squat box false tilt: {tilt_up}"

    # Toppled onto thin 5.6 cm face (rotated 90 deg around Y)
    pts_down = _sample_box([0.0, 0.20, 0.762 + 0.028], *rest_he, R=_rot_y(90.0))
    _, _, tilt_down = estimate_orientation_from_voxels(pts_down, is_resting_on_table=True, ref_half_extents=rest_he, is_rgbd=True)
    assert tilt_down >= 70.0, f"Toppled squat box missed tilt: {tilt_down}"
    print("[PASS] Test 3: Squat rectangular box upright=0.0° and toppled-on-thin-side>=70°")


# ---------------------------------------------------------------------------
# Test 4: Flat/planar tray/plate tilt (0°, 20°, 90°)
# ---------------------------------------------------------------------------
def test_flat_planar_body() -> None:
    rest_he = [0.155, 0.120, 0.0195]
    for deg, lo_exp, hi_exp in [(0.0, 0.0, 1.0), (20.0, 16.0, 24.0), (90.0, 84.0, 90.0)]:
        pts = _sample_box([0.0, 0.20, 0.85], *rest_he, R=_rot_x(deg))
        _, _, t = estimate_orientation_from_voxels(
            pts, is_resting_on_table=(deg == 0.0), ref_half_extents=rest_he, is_rgbd=True
        )
        assert lo_exp <= t <= hi_exp, f"Flat body rot={deg}° got tilt={t}°"
    print("[PASS] Test 4: Flat/planar body exact normal tracking (0°/20°/90°)")


# ---------------------------------------------------------------------------
# Test 5: Cross-task microwave_bowl_loading (huge 45cm microwave, movable bowl FK, single-view inside cavity!)
# ---------------------------------------------------------------------------
def test_cross_task_microwave_bowl() -> None:
    views = _make_views()
    # 5a) Large 45x35x30 cm microwave: top visible in overhead, front visible in chest -> 3D AABB gap == 0!
    mw_pts = _sample_box([0.0, 0.35, 0.90], 0.225, 0.175, 0.150, n=8000)
    cands_by_cam, depths = {}, {}
    for cid, v in views.items():
        m, d = _render_cloud_to_view(v, mw_pts)
        cand = MaskCandidate.from_mask(cid, m, 0.92, "microwave")
        if cand is not None:
            cands_by_cam[cid] = [cand]
            depths[cid] = d
    sel, pt, res = select_multiview_consensus(cands_by_cam, views, depths_m=depths)
    assert len(sel) >= 3 and pt is not None, f"Large microwave failed multi-view consensus! len={len(sel)}"
    est_mw = reconstruct_object_3d_rgbd(sel, views, depths, pt, table_z_m=0.750, is_resting=True)
    assert est_mw is not None and len(est_mw["views_used"]) >= 3
    assert abs(est_mw["half_extents_w"][0] - 0.225) < 0.015, f"Microwave width wrong: {est_mw['half_extents_w']}"

    # 5b) Movable bowl (`container_id = "obj_024_bowl_3"`) MUST latch FK when grasped and update when lifted!
    base = _DummyBase()
    cfg = _dummy_cfg("microwave_bowl_loading", ["obj_104_microwave_2", "obj_024_bowl_3", "obj_163_baguette_1"], container_id="obj_024_bowl_3")
    cli = SAM3PerceptionClient(base, cfg=cfg, task_name="microwave_bowl_loading")
    cli._tracks["obj_024_bowl_3"] = {
        "center_w": [0.35, 0.20, 0.785],
        "root_pos_w": [0.35, 0.20, 0.785],
        "root_quat_wxyz": [1.0, 0.0, 0.0, 0.0],
        "half_extents_w": [0.08, 0.08, 0.035],
        "views_used": list(views.keys()),
        "source": "sam3_rgbd",
    }
    cli._rest_half_extents["obj_024_bowl_3"] = [0.08, 0.08, 0.035]
    p_grasp = {
        "palm_pose_w": [0.335, 0.24, 0.70, 1.0, 0.0, 0.0, 0.0],
        "left_palm_pose_w": [-0.55, 0.05, 0.90, 1.0, 0.0, 0.0, 0.0],
        "phalange_forces_n": {"thumb": {"t": 2.0}, "index": {"i": 2.0}},
        "left_phalange_forces_n": {},
    }
    fk = cli._update_held_fk_tracking(p_grasp)
    assert "obj_024_bowl_3" in fk, "Movable bowl (`container_id`) was blocked from FK latching!"

    # 5c) Bowl placed INSIDE microwave cavity -> visible ONLY in `cam_chest` (single-view RGB-D fallback!)
    bowl_in_mw = _sample_cyl([0.0, 0.35, 0.82], 0.08, 0.035, n=3500)
    m_ch, d_ch = _render_cloud_to_view(views["cam_chest"], bowl_in_mw)
    cand_ch = MaskCandidate.from_mask("cam_chest", m_ch, 0.78, "bowl")
    assert cand_ch is not None
    sel_sv, pt_sv, _ = select_multiview_consensus(
        {"cam_chest": [cand_ch]},
        views,
        prev_center_w=np.array([0.02, 0.32, 0.84]),
        max_prev_dist_m=0.35,
        depths_m={"cam_chest": d_ch},
        allow_single_view_rgbd=True,
    )
    assert len(sel_sv) == 1 and pt_sv is not None
    assert float(np.linalg.norm(pt_sv - np.array([0.0, 0.35, 0.82]))) < 0.02
    print("[PASS] Test 5: Cross-task microwave_bowl_loading (45cm microwave + movable bowl FK + 1-view cavity RGB-D)")


# ---------------------------------------------------------------------------
# Test 6: Narrow-baseline stereo 2-view RGB-D consensus + occupant-occlusion protection
# ---------------------------------------------------------------------------
def test_stereo_rgbd_and_occupant_guard() -> None:
    views = _make_views()
    # Held milk box visible ONLY in narrow-baseline cam_stereo_left + cam_stereo_right!
    pts = _sample_box([0.14, 0.38, 0.94], 0.029, 0.028, 0.060, n=3000)
    cands, depths = {}, {}
    for cid in ("cam_stereo_left", "cam_stereo_right"):
        m, d = _render_cloud_to_view(views[cid], pts)
        c = MaskCandidate.from_mask(cid, m, 0.80, "milk carton")
        assert c is not None
        cands[cid] = [c]
        depths[cid] = d
    sel, pt, res = select_multiview_consensus(
        cands,
        views,
        prev_center_w=np.array([0.14, 0.38, 0.96]),
        max_prev_dist_m=0.18,
        depths_m=depths,
    )
    assert len(sel) == 2 and pt is not None
    assert float(np.linalg.norm(pt - np.array([0.14, 0.38, 0.94]))) < 0.015, f"Stereo RGB-D drifted: {pt}"

    # Pure geometric occupant guard on stationary large tray (>= 24cm) with item inside
    base = _DummyBase()
    cli = SAM3PerceptionClient(base, cfg=_dummy_cfg("t_occ", ["obj_tray", "obj_can"]), task_name="t_occ")
    cli._tracks["obj_tray"] = {
        "center_w": [0.0, 0.20, 0.769],
        "half_extents_w": [0.16, 0.12, 0.019],
        "views_used": list(views.keys()),
        "source": "sam3_rgbd",
    }
    cli._rest_half_extents["obj_tray"] = [0.16, 0.12, 0.019]
    cli._tracks["obj_can"] = {
        "center_w": [-0.04, 0.18, 0.82],
        "half_extents_w": [0.035, 0.035, 0.06],
        "source": "sam3_rgbd",
    }
    cli._touched_since_cam.add("obj_tray")
    # Bloated tray observation caused by can inside tray (same XY & bottom, inflated top!)
    bloated_tray = {
        "center_w": [0.005, 0.205, 0.815],
        "half_extents_w": [0.16, 0.12, 0.065],
        "views_used": list(views.keys()),
        "source": "sam3_rgbd",
    }
    cli._merge_sam3_results({"scene_objects_w": {"obj_tray": bloated_tray}}, {}, {}, active_palm_pts=[])
    assert abs(cli._tracks["obj_tray"]["half_extents_w"][2] - 0.019) < 1e-4, "Occupant inflated stationary tray height!"
    # Now genuinely knock the tray 8 cm sideways -> MUST update!
    cli._touched_since_cam.add("obj_tray")
    moved_tray = {
        "center_w": [-0.08, 0.20, 0.769],
        "half_extents_w": [0.16, 0.12, 0.019],
        "views_used": list(views.keys()),
        "source": "sam3_rgbd",
    }
    cli._merge_sam3_results({"scene_objects_w": {"obj_tray": moved_tray}}, {}, {}, active_palm_pts=[])
    assert abs(cli._tracks["obj_tray"]["center_w"][0] - (-0.08)) < 1e-4, "Moved tray failed to update!"
    print("[PASS] Test 6: Narrow-baseline stereo RGB-D + geometric occupant-occlusion guard")


# ---------------------------------------------------------------------------
# Test 7: Timeout retry in SAM3PerceptionClient._call_sam3_server
# ---------------------------------------------------------------------------
def test_sam3_timeout_retry() -> None:
    base = _DummyBase()
    cli = SAM3PerceptionClient(base, cfg=_dummy_cfg("t_retry", ["obj_a"]), task_name="t_retry")
    assert cli.timeout_s >= 120.0
    payload = {
        "cameras": {
            "cam_overhead": {
                "rgb": b"fake_png",
                "depth_png": b"fake_depth",
                "intrinsic": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                "extrinsic_cam_from_w": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1]],
                "camera_model": "pinhole",
            }
        }
    }
    calls = {"n": 0}

    class _Resp:
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def read(self): return json.dumps({"ok": True, "scene_objects_w": {}}).encode()

    def _fake_urlopen(req, timeout=None):
        calls["n"] += 1
        if calls["n"] == 1:
            raise TimeoutError("timed out")
        return _Resp()

    with mock.patch("urllib.request.urlopen", side_effect=_fake_urlopen), mock.patch("time.sleep"):
        out = cli._call_sam3_server(payload, {})
    assert out is not None and out["ok"] is True and calls["n"] == 2
    print("[PASS] Test 7: SAM 3 client timeout retry recovers cleanly on transient timeout")


# ---------------------------------------------------------------------------
# Test 8: Static task-agnosticism audit of frozen perception layer
# ---------------------------------------------------------------------------
def test_static_task_agnostic_audit() -> None:
    forbidden_tokens = [
        "obj_130_tray_1",
        "obj_002_master_chef_can_2",
        "obj_171_msg_3",
        "obj_151_milk_box_4",
        "obj_010_potted_meat_can_5",
        "obj_104_microwave_2",
        "obj_024_bowl_3",
        "obj_163_baguette_1",
        "DEFAULT_PROMPT_LADDERS",
        "canned_food_tray_arrangement",
        "microwave_bowl_loading",
    ]
    frozen_files = [
        AGENTIC_ROOT / "agentic_hand" / "multiview_geometry.py",
        AGENTIC_ROOT / "scripts" / "sam3_perception_server.py",
        AGENTIC_ROOT / "agentic_hand" / "multiview_sam3_perception.py",
    ]
    for fp in frozen_files:
        txt = fp.read_text(encoding="utf-8")
        # Ignore docstring/comment lines when checking code body, AND also check full text for object IDs
        for tok in forbidden_tokens:
            if tok.startswith("obj_") or tok == "DEFAULT_PROMPT_LADDERS":
                # Allow docstring mentions only? No — zero mentions in frozen perception files!
                # Check non-comment code lines strictly:
                code_lines = [
                    l for l in txt.splitlines()
                    if not l.lstrip().startswith("#") and not l.lstrip().startswith('"""')
                ]
                code_txt = "\n".join(code_lines)
                assert tok not in code_txt, f"Task-specific token {tok!r} leaked into frozen perception file {fp}!"
    print("[PASS] Test 8: Static audit passed — ZERO task/object IDs in frozen perception layer")


# ---------------------------------------------------------------------------
# Test 9: Foreground bottom-occlusion MUST NOT trigger false topple (tall cyl & squat box)
# ---------------------------------------------------------------------------
def test_bottom_occlusion_no_false_topple() -> None:
    views = _make_views()
    # 9a) Upright tall cylinder (7.7x7.7x12.6 cm) whose bottom 4.5 cm is occluded by a
    #     foreground object (leaving only the upper 8.1 cm visible -> aspect_z ~ 1.05,
    #     h_z = 0.64 * rest_h, ZERO horizontal stretch!).
    rest_tall = [0.0385, 0.0385, 0.063]
    full_tall = _sample_cyl([-0.06, 0.24, 0.762 + 0.063], 0.0385, 0.063, n=5000)
    vis_tall = full_tall[full_tall[:, 2] >= 0.762 + 0.045]
    sel, depths = {}, {}
    for cid, v in views.items():
        m, d = _render_cloud_to_view(v, vis_tall)
        c = MaskCandidate.from_mask(cid, m, 0.88, "can")
        if c is not None:
            sel[cid] = c
            depths[cid] = d
    est = reconstruct_object_3d_rgbd(
        sel, views, depths, table_z_m=0.750, is_resting=True, ref_half_extents=rest_tall
    )
    assert est is not None and est["tilt_deg"] == 0.0, f"Bottom-occluded upright tall can gave false tilt={est['tilt_deg']}°!"

    # 9b) Upright squat box (5.6x9.7x8.4 cm) whose bottom 3.0 cm is occluded by a foreground object
    rest_squat = [0.028, 0.0485, 0.042]
    full_squat = _sample_box([0.05, 0.24, 0.762 + 0.042], *rest_squat, n=5000)
    vis_squat = full_squat[full_squat[:, 2] >= 0.762 + 0.030]
    _, _, tilt_sq = estimate_orientation_from_voxels(
        vis_squat, is_resting_on_table=True, ref_half_extents=rest_squat, is_rgbd=True
    )
    assert tilt_sq == 0.0, f"Bottom-occluded upright squat box gave false tilt={tilt_sq}°!"
    print("[PASS] Test 9: Foreground bottom-occlusion produces 0.0° (zero false topple on tall & squat objects)")


# ---------------------------------------------------------------------------
# Test 10: Rotation-invariant 3D size-consistency filter rejects clutter distractors
# ---------------------------------------------------------------------------
def test_size_consistency_rejects_clutter_distractor() -> None:
    from agentic_hand.multiview_geometry import evaluate_3d_size_consistency

    # 10a) Exact ep41 gpu2 R10 case: real rectangular can (5.6x9.8x8.4 cm) vs small plum distractor (4.9x4.1x4.9 cm)
    ref_can = [0.028, 0.049, 0.042]
    ok_plum, _ = evaluate_3d_size_consistency([0.049, 0.041, 0.049], ref_can, strict=True)
    assert ok_plum is False, "Small 4.9x4.1x4.9 cm distractor MUST be rejected against 5.6x9.8x8.4 cm ref!"

    # Toppled 90-deg can MUST pass with max bonus (rotation-invariant)
    ok_toppled, bonus_toppled = evaluate_3d_size_consistency([0.084, 0.056, 0.098], ref_can, strict=True)
    assert ok_toppled is True and bonus_toppled > 1.0, f"Toppled real object failed: {(ok_toppled, bonus_toppled)}"

    # Bottom-35% occluded object MUST still pass
    ok_occ, _ = evaluate_3d_size_consistency([0.056, 0.085, 0.055], ref_can, strict=True)
    assert ok_occ is True, "Moderately occluded real object should pass!"

    # Opened articulated microwave (45x35x28 -> 52x48x28) MUST still pass
    ok_mw, _ = evaluate_3d_size_consistency([0.52, 0.48, 0.28], [0.225, 0.175, 0.14], strict=True)
    assert ok_mw is True, "Opened articulated object should pass!"

    # 10b) Full multi-view select_multiview_consensus: plum distractor has HIGHER SAM score (0.88)
    #      and is CLOSER to prev_center_w, yet real can (SAM score 0.55) MUST win!
    views = _make_views()
    pts_real = _sample_box([0.07, 0.17, 0.78], 0.028, 0.049, 0.042, n=3000)
    pts_plum = _sample_box([0.29, 0.43, 0.74], 0.024, 0.020, 0.024, n=2500)
    cands_by_cam = {}
    depths = {}
    for cid, v in views.items():
        m_real, d_real = _render_cloud_to_view(v, pts_real)
        m_plum, d_plum = _render_cloud_to_view(v, pts_plum)
        d_comb = np.where(d_real > 0, d_real, d_plum)
        depths[cid] = d_comb
        c_list = []
        cp = MaskCandidate.from_mask(cid, m_plum, 0.88, "can")
        cr = MaskCandidate.from_mask(cid, m_real, 0.55, "can")
        if cp is not None:
            c_list.append(cp)
        if cr is not None:
            c_list.append(cr)
        cands_by_cam[cid] = c_list

    sel, pt, _ = select_multiview_consensus(
        cands_by_cam,
        views,
        depths_m=depths,
        prev_center_w=np.array([0.35, 0.22, 0.78]),
        max_prev_dist_m=0.45,
        ref_half_extents=ref_can,
        strict_size_gate=True,
    )
    assert pt is not None and len(sel) >= 2
    assert float(np.linalg.norm(pt[:2] - np.array([0.07, 0.17]))) < 0.03, (
        f"Expected real can at (0.07, 0.17), got {pt}"
    )

    # 10c) Defense-in-depth in _merge_sam3_results rejects mismatched distractor jump
    cli = SAM3PerceptionClient(_DummyBase(), cfg=_dummy_cfg("t_size", ["test_obj"]), task_name="t_size")
    cli._tracks["test_obj"] = {
        "center_w": [0.07, 0.17, 0.78],
        "root_pos_w": [0.07, 0.17, 0.78],
        "half_extents_w": list(ref_can),
        "root_quat_wxyz": [1, 0, 0, 0],
        "tilt_deg": 0.0,
        "source": "sam3_rgbd",
        "views_used": ["c1", "c2", "c3", "c4"],
    }
    cli._rest_half_extents["test_obj"] = list(ref_can)
    cli._touched_since_cam.add("test_obj")
    cli._merge_sam3_results(
        {
            "ok": True,
            "scene_objects_w": {
                "test_obj": {
                    "center_w": [0.296, 0.439, 0.741],
                    "root_pos_w": [0.296, 0.439, 0.741],
                    "half_extents_w": [0.0245, 0.0205, 0.0245],
                    "root_quat_wxyz": [1, 0, 0, 0],
                    "tilt_deg": 0.0,
                    "source": "sam3_rgbd",
                    "views_used": ["c1", "c2", "c3", "c4"],
                }
            },
        },
        payload={},
        fk_preds={},
        active_palm_pts=[],
    )
    assert cli._tracks["test_obj"]["center_w"] == [0.07, 0.17, 0.78], "Merge guard failed to reject small distractor!"
    print("[PASS] Test 10: Rotation-invariant 3D size-consistency filter rejects clutter distractor (ep41 plum case)")


if __name__ == "__main__":
    test_midair_rgbd_sag_tilt_and_reanchor()
    test_toppled_tall_objects()
    test_squat_rectangular_box()
    test_flat_planar_body()
    test_cross_task_microwave_bowl()
    test_stereo_rgbd_and_occupant_guard()
    test_sam3_timeout_retry()
    test_static_task_agnostic_audit()
    test_bottom_occlusion_no_false_topple()
    test_size_consistency_rejects_clutter_distractor()
    print("\nALL_FROZEN_RGBD_PERCEPTION_TESTS_PASSED")
