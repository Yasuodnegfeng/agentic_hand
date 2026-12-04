"""Zero-Ground-Truth Multi-View Calibrated RGB 3D Localization & Visual-Hull Geometry.

Reconstructs metric 3D object state (`center_w`, `half_extents_w`, `root_quat_wxyz`,
`yaw_deg`, `tilt_deg`) strictly from 2D instance masks (e.g. SAM 3) across multiple
calibrated pinhole cameras — zero depth sensor, zero CAD mesh, zero simulator GT.

Key geometric property handled explicitly for robot-mounted / front+overhead rigs:
When all oblique cameras sit on one side of the workspace (e.g. Bench2Dex `cam_chest`,
`cam_stereo_left`, `cam_stereo_right` on `-Y` plus `cam_overhead` on `+Z`), an unclipped
visual hull exhibits two known projective shadow bevels:
  1. A downward bevel behind the back-bottom edge (below the supporting table plane),
  2. An upward bevel above the front-top edge (shadowed by the back-top silhouette).
Measuring `z_bottom` at the camera-facing front slice (`min` along oblique view axis)
and `z_top` at the far back slice (`max` along oblique view axis) eliminates both bevels
analytically, recovering sub-centimeter 3D position and thickness even on flat trays!
"""

from __future__ import annotations

import io
import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CameraView:
    cam_id: str
    intrinsic: np.ndarray            # (3, 3) float64
    extrinsic_cw: np.ndarray         # (3, 4) float64: p_cam = R @ p_w + t
    width: int
    height: int
    camera_model: str = "pinhole"

    @property
    def R(self) -> np.ndarray:
        return self.extrinsic_cw[:, :3]

    @property
    def t(self) -> np.ndarray:
        return self.extrinsic_cw[:, 3]

    @property
    def cam_center_w(self) -> np.ndarray:
        return -self.R.T @ self.t

    @property
    def view_dir_w(self) -> np.ndarray:
        """Unit optical-axis (+Z_cam) direction in world coordinates."""
        d = self.R[2, :]
        n = float(np.linalg.norm(d))
        return d / max(n, 1e-9)

    def project(self, pts_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Project (N, 3) world points -> (u, v, z_c) arrays of shape (N,)."""
        pts_c = pts_w @ self.R.T + self.t[None, :]
        zc = pts_c[:, 2]
        safe_z = np.where(zc > 1e-4, zc, 1e-4)
        fx, fy = float(self.intrinsic[0, 0]), float(self.intrinsic[1, 1])
        cx, cy = float(self.intrinsic[0, 2]), float(self.intrinsic[1, 2])
        u = fx * (pts_c[:, 0] / safe_z) + cx
        v = fy * (pts_c[:, 1] / safe_z) + cy
        return u, v, zc

    def pixel_ray_w(self, u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
        """Back-project pixel (u, v) -> (origin_w, unit_dir_w)."""
        fx, fy = float(self.intrinsic[0, 0]), float(self.intrinsic[1, 1])
        cx, cy = float(self.intrinsic[0, 2]), float(self.intrinsic[1, 2])
        d_c = np.array([(u - cx) / fx, (v - cy) / fy, 1.0], dtype=np.float64)
        d_w = self.R.T @ d_c
        d_w = d_w / max(float(np.linalg.norm(d_w)), 1e-9)
        return self.cam_center_w, d_w


@dataclass
class MaskCandidate:
    cam_id: str
    mask: np.ndarray                 # (H, W) bool
    score: float
    prompt_used: str = ""
    area_px: int = 0
    centroid_uv: tuple[float, float] = (0.0, 0.0)
    bbox_xyxy: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_mask(cls, cam_id: str, mask_raw: np.ndarray, score: float, prompt_used: str = "") -> "MaskCandidate | None":
        m = np.asarray(mask_raw) > 0
        if m.ndim == 3:
            m = m[0]
        ys, xs = np.nonzero(m)
        area = int(xs.size)
        if area <= 0:
            return None
        return cls(
            cam_id=cam_id,
            mask=m,
            score=float(score),
            prompt_used=prompt_used,
            area_px=area,
            centroid_uv=(float(xs.mean()), float(ys.mean())),
            bbox_xyxy=(float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())),
        )


def parse_camera_views(cameras_meta: dict[str, dict[str, Any]], allowed_ids: list[str] | None = None) -> dict[str, CameraView]:
    """Convert raw camera metadata dicts into calibrated `CameraView` objects (pinhole fixed cams)."""
    views: dict[str, CameraView] = {}
    for cid, meta in cameras_meta.items():
        if allowed_ids is not None and cid not in allowed_ids:
            continue
        if str(meta.get("camera_model", "pinhole")).lower() != "pinhole":
            continue
        intr = meta.get("intrinsic")
        extr = meta.get("extrinsic_cam_from_w")
        if intr is None or extr is None:
            continue
        views[cid] = CameraView(
            cam_id=cid,
            intrinsic=np.asarray(intr, dtype=np.float64).reshape(3, 3),
            extrinsic_cw=np.asarray(extr, dtype=np.float64).reshape(3, 4),
            width=int(meta.get("width", 640)),
            height=int(meta.get("height", 480)),
            camera_model="pinhole",
        )
    return views


def triangulate_rays(rays: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, list[float]]:
    """Closed-form least-squares intersection of >=2 3D rays (origin, unit_dir)."""
    A = np.zeros((3, 3), dtype=np.float64)
    b = np.zeros(3, dtype=np.float64)
    I3 = np.eye(3, dtype=np.float64)
    for o, d in rays:
        P = I3 - np.outer(d, d)
        A += P
        b += P @ o
    try:
        pt = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        pt, *_ = np.linalg.lstsq(A, b, rcond=None)
    residuals = []
    for o, d in rays:
        diff = pt - o
        perp = diff - float(np.dot(diff, d)) * d
        residuals.append(float(np.linalg.norm(perp)))
    return pt, residuals


def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = int(np.logical_and(m1, m2).sum())
    if inter == 0:
        return 0.0
    union = int(np.logical_or(m1, m2).sum())
    return inter / max(1, union)


def _aabb_gap_3d(lo1: np.ndarray, hi1: np.ndarray, lo2: np.ndarray, hi2: np.ndarray) -> float:
    """Euclidean distance between two 3D AABBs (0.0 when they overlap or touch)."""
    gap = np.maximum(0.0, np.maximum(lo1 - hi2, lo2 - hi1))
    return float(np.linalg.norm(gap))


def evaluate_3d_size_consistency(
    extents_m: np.ndarray | list[float] | tuple[float, ...],
    ref_half_extents: list[float] | tuple[float, ...] | np.ndarray | None,
    *,
    strict: bool = True,
) -> tuple[bool, float]:
    """Rotation-invariant 3D size consistency check against Frame-0 self-measured extents.

    Compares sorted 3D extents (invariant to upright vs toppled orientations), 3D diagonal,
    and bounding volume. Purely geometric and task-agnostic: rejects clutter distractors of
    mismatched scale while tolerating 90 deg toppling, partial occlusion, and articulation.

    Returns ``(is_consistent, score_bonus)``.
    """
    if ref_half_extents is None or len(ref_half_extents) != 3:
        return True, 0.0
    ref_dims = sorted(max(2.0 * float(h), 0.015) for h in ref_half_extents)
    cand_dims = sorted(max(float(e), 0.010) for e in extents_m)
    ref_max, cand_max = ref_dims[2], cand_dims[2]
    ref_diag = math.sqrt(sum(x * x for x in ref_dims))
    cand_diag = math.sqrt(sum(x * x for x in cand_dims))
    ref_vol = ref_dims[0] * ref_dims[1] * ref_dims[2]
    cand_vol = cand_dims[0] * cand_dims[1] * cand_dims[2]

    max_ratio = cand_max / max(ref_max, 1e-4)
    diag_ratio = cand_diag / max(ref_diag, 1e-4)
    vol_ratio = cand_vol / max(ref_vol, 1e-7)

    if strict:
        if max_ratio < 0.55 or diag_ratio < 0.58 or vol_ratio < 0.25:
            return False, -10.0
        if max_ratio > 1.85 or diag_ratio > 1.75 or vol_ratio > 5.0:
            return False, -10.0
    else:
        if max_ratio < 0.35 or diag_ratio < 0.40 or vol_ratio < 0.12:
            return False, -10.0
        if max_ratio > 2.20 or diag_ratio > 2.00 or vol_ratio > 7.0:
            return False, -10.0

    size_err = (
        abs(math.log(max(diag_ratio, 1e-3)))
        + 0.5 * abs(math.log(max(max_ratio, 1e-3)))
        + 0.3 * abs(math.log(max(vol_ratio, 1e-4)))
    )
    bonus = max(-2.5, 1.2 - 2.0 * size_err)
    return True, bonus


def select_multiview_consensus(
    candidates_by_cam: dict[str, list[MaskCandidate]],
    views: dict[str, CameraView],
    *,
    workspace_bounds: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (-1.50, 1.50),
        (-1.20, 1.50),
        (0.00, 2.20),
    ),
    max_pair_residual_m: float = 0.055,
    max_recruit_residual_m: float = 0.065,
    claimed_masks_by_cam: dict[str, list[np.ndarray]] | None = None,
    suppress_iou_thr: float = 0.55,
    prev_center_w: np.ndarray | None = None,
    max_prev_dist_m: float | None = None,
    max_area_frac: float = 0.75,
    depths_m: dict[str, np.ndarray] | None = None,
    max_3d_aabb_gap_m: float = 0.06,
    allow_single_view_rgbd: bool = False,
    ref_half_extents: list[float] | tuple[float, ...] | np.ndarray | None = None,
    strict_size_gate: bool = True,
) -> tuple[dict[str, MaskCandidate], np.ndarray | None, float]:
    """Select the most geometrically consistent multi-view mask tuple across calibrated views.

    When calibrated metric `depths_m` are supplied, matching uses scale-invariant 3D AABB
    proximity across back-projected view point clouds (eliminating narrow-baseline stereo
    ray-triangulation blowup and supporting objects of any size from 2 cm to 1 m), with an
    optional temporally-gated single-view RGB-D fallback for heavily occluded/enclosed objects.
    Falls back transparently to multi-view 2D ray triangulation when `depths_m` is absent.

    Returns `(selected_by_cam, consensus_center_w, mean_residual_m)`.
    """
    filtered: dict[str, list[MaskCandidate]] = {}
    for cid, cands in candidates_by_cam.items():
        if cid not in views:
            continue
        v = views[cid]
        max_px = max_area_frac * v.width * v.height
        claimed = (claimed_masks_by_cam or {}).get(cid) or []
        kept: list[MaskCandidate] = []
        for c in cands:
            if c.area_px < 20 or c.area_px > max_px:
                continue
            if any(mask_iou(c.mask, cm) >= suppress_iou_thr for cm in claimed):
                continue
            kept.append(c)
        if kept:
            filtered[cid] = kept[:4]

    cam_ids = sorted(filtered.keys())
    if not cam_ids:
        return {}, None, float("inf")

    (xlo, xhi), (ylo, yhi), (zlo, zhi) = workspace_bounds

    # Fast RGB-D path: precompute per-candidate 3D AABB `[p5, p95]` & median directly from depth
    cand_3d: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    if depths_m:
        for cid in cam_ids:
            if cid not in depths_m:
                continue
            v = views[cid]
            dmap = depths_m[cid]
            for idx, c in enumerate(filtered[cid]):
                pts = unproject_mask_to_world(v, c.mask, dmap, max_points=600)
                if pts.shape[0] < 8:
                    continue
                lo_v = np.percentile(pts, 5.0, axis=0)
                hi_v = np.percentile(pts, 95.0, axis=0)
                med_v = np.median(pts, axis=0)
                cand_3d[(cid, idx)] = (lo_v, hi_v, med_v)

    best_score = -1e18
    best_sel: dict[str, MaskCandidate] = {}
    best_pt: np.ndarray | None = None
    best_res = float("inf")

    if cand_3d:
        rgbd_cams = sorted({cid for cid, _ in cand_3d})
        for c1, c2 in itertools.combinations(rgbd_cams, 2):
            for i1, m1 in enumerate(filtered[c1]):
                box1 = cand_3d.get((c1, i1))
                if box1 is None:
                    continue
                lo1, hi1, _ = box1
                for i2, m2 in enumerate(filtered[c2]):
                    box2 = cand_3d.get((c2, i2))
                    if box2 is None:
                        continue
                    lo2, hi2, _ = box2
                    gap12 = _aabb_gap_3d(lo1, hi1, lo2, hi2)
                    if gap12 > max_3d_aabb_gap_m:
                        continue
                    u_lo = np.minimum(lo1, lo2)
                    u_hi = np.maximum(hi1, hi2)
                    pt_pair = 0.5 * (u_lo + u_hi)
                    if not (xlo <= pt_pair[0] <= xhi and ylo <= pt_pair[1] <= yhi and zlo <= pt_pair[2] <= zhi):
                        continue

                    chosen: dict[str, tuple[int, MaskCandidate]] = {c1: (i1, m1), c2: (i2, m2)}
                    gaps = [gap12]
                    for ck in rgbd_cams:
                        if ck in chosen:
                            continue
                        best_k = None
                        best_km = -1e9
                        for ik, mk in enumerate(filtered[ck]):
                            bk = cand_3d.get((ck, ik))
                            if bk is None:
                                continue
                            gk = _aabb_gap_3d(u_lo, u_hi, bk[0], bk[1])
                            if gk > max_3d_aabb_gap_m:
                                continue
                            metric = mk.score - 12.0 * gk
                            if metric > best_km:
                                best_km = metric
                                best_k = (ik, mk, bk, gk)
                        if best_k is not None:
                            chosen[ck] = (best_k[0], best_k[1])
                            u_lo = np.minimum(u_lo, best_k[2][0])
                            u_hi = np.maximum(u_hi, best_k[2][1])
                            gaps.append(best_k[3])

                    pt_ref = 0.5 * (u_lo + u_hi)
                    if not (xlo <= pt_ref[0] <= xhi and ylo <= pt_ref[1] <= yhi and zlo <= pt_ref[2] <= zhi):
                        continue
                    if prev_center_w is not None and max_prev_dist_m is not None:
                        if float(np.linalg.norm(pt_ref - prev_center_w)) > float(max_prev_dist_m):
                            continue

                    size_ok, size_bonus = evaluate_3d_size_consistency(
                        u_hi - u_lo,
                        ref_half_extents,
                        strict=strict_size_gate,
                    )
                    if not size_ok:
                        continue

                    mean_gap = float(np.mean(gaps))
                    mean_sam = float(np.mean([m.score for _, m in chosen.values()]))
                    temp_bonus = 0.0
                    if prev_center_w is not None:
                        d_prev = float(np.linalg.norm(pt_ref - prev_center_w))
                        temp_bonus = max(-1.5, 0.8 * math.exp(-d_prev / 0.10))

                    total_score = (
                        2.5 * len(chosen)
                        + 2.0 * mean_sam
                        - 20.0 * mean_gap
                        + temp_bonus
                        + size_bonus
                    )
                    if total_score > best_score:
                        best_score = total_score
                        best_sel = {k: v[1] for k, v in chosen.items()}
                        best_pt = pt_ref
                        best_res = mean_gap

        # Temporally-gated single-view RGB-D fallback (e.g. object held inside fingers or
        # placed inside a cavity/microwave/drawer where only 1 camera has line of sight).
        if best_pt is None and allow_single_view_rgbd and prev_center_w is not None and max_prev_dist_m is not None:
            sv_gate = min(float(max_prev_dist_m), 0.16)
            best_sv = -1e18
            for (cid, idx), (lo_v, hi_v, _) in cand_3d.items():
                cand = filtered[cid][idx]
                if cand.score < 0.30 or cand.area_px < 40:
                    continue
                c_pt = 0.5 * (lo_v + hi_v)
                if not (xlo <= c_pt[0] <= xhi and ylo <= c_pt[1] <= yhi and zlo <= c_pt[2] <= zhi):
                    continue
                d_prev = float(np.linalg.norm(c_pt - prev_center_w))
                if d_prev > sv_gate:
                    continue
                sv_size_ok, sv_size_bonus = evaluate_3d_size_consistency(
                    hi_v - lo_v,
                    ref_half_extents,
                    strict=False,
                )
                if not sv_size_ok:
                    continue
                sv_score = cand.score - 4.0 * d_prev + 0.5 * sv_size_bonus
                if sv_score > best_sv:
                    best_sv = sv_score
                    best_sel = {cid: cand}
                    best_pt = c_pt
                    best_res = 0.02

        if best_pt is not None or all(cid in depths_m for cid in cam_ids):
            return best_sel, best_pt, best_res

    if len(cam_ids) < 2:
        return {}, None, float("inf")

    # Pure-RGB fallback: precompute 2D centroid rays for all candidates
    cand_rays: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for cid in cam_ids:
        v = views[cid]
        for idx, c in enumerate(filtered[cid]):
            cand_rays[(cid, idx)] = v.pixel_ray_w(c.centroid_uv[0], c.centroid_uv[1])

    for c1, c2 in itertools.combinations(cam_ids, 2):
        for i1, m1 in enumerate(filtered[c1]):
            o1, d1 = cand_rays[(c1, i1)]
            for i2, m2 in enumerate(filtered[c2]):
                o2, d2 = cand_rays[(c2, i2)]
                # Require non-degenerate ray angle (>= 3 deg)
                cos_ang = abs(float(np.dot(d1, d2)))
                if cos_ang > 0.9986:
                    continue
                pt, res = triangulate_rays([(o1, d1), (o2, d2)])
                if max(res) > max_pair_residual_m:
                    continue
                if not (xlo <= pt[0] <= xhi and ylo <= pt[1] <= yhi and zlo <= pt[2] <= zhi):
                    continue

                # Recruit consistent candidates from remaining cameras
                chosen: dict[str, tuple[int, MaskCandidate]] = {c1: (i1, m1), c2: (i2, m2)}
                rays = [(o1, d1), (o2, d2)]
                for ck in cam_ids:
                    if ck in chosen:
                        continue
                    vk = views[ck]
                    uk, vk_y, zk = vk.project(pt[None, :])
                    if zk[0] <= 0.05:
                        continue
                    pu, pv = float(uk[0]), float(vk_y[0])
                    best_k = None
                    best_k_metric = -1e9
                    for ik, mk in enumerate(filtered[ck]):
                        ok, dk = cand_rays[(ck, ik)]
                        diff = pt - ok
                        perp = diff - float(np.dot(diff, dk)) * dk
                        r_dist = float(np.linalg.norm(perp))
                        if r_dist > max_recruit_residual_m:
                            continue
                        # Check if projected 3D point lands inside or near mask bbox
                        bx1, by1, bx2, by2 = mk.bbox_xyxy
                        margin = 18.0
                        near_box = (bx1 - margin <= pu <= bx2 + margin) and (by1 - margin <= pv <= by2 + margin)
                        inside_px = (
                            0 <= int(round(pu)) < vk.width
                            and 0 <= int(round(pv)) < vk.height
                            and bool(mk.mask[int(round(pv)), int(round(pu))])
                        )
                        if not near_box and not inside_px:
                            continue
                        metric = mk.score + (0.4 if inside_px else 0.0) - 8.0 * r_dist
                        if metric > best_k_metric:
                            best_k_metric = metric
                            best_k = (ik, mk, (ok, dk))
                    if best_k is not None:
                        chosen[ck] = (best_k[0], best_k[1])
                        rays.append(best_k[2])

                pt_ref, res_ref = triangulate_rays(rays)
                if not (xlo <= pt_ref[0] <= xhi and ylo <= pt_ref[1] <= yhi and zlo <= pt_ref[2] <= zhi):
                    continue
                if prev_center_w is not None and max_prev_dist_m is not None:
                    if float(np.linalg.norm(pt_ref - prev_center_w)) > float(max_prev_dist_m):
                        continue
                mean_res = float(np.mean(res_ref))
                if mean_res > max_recruit_residual_m:
                    continue

                # Parallax angle bonus (overhead + chest gives ~45-65 deg parallax)
                max_sin = 0.0
                for (_, ra), (_, rb) in itertools.combinations(rays, 2):
                    s = math.sqrt(max(0.0, 1.0 - min(1.0, float(np.dot(ra, rb)) ** 2)))
                    if s > max_sin:
                        max_sin = s

                mean_sam = float(np.mean([m.score for _, m in chosen.values()]))
                has_overhead = 0.5 if "cam_overhead" in chosen else 0.0
                temp_bonus = 0.0
                if prev_center_w is not None:
                    d_prev = float(np.linalg.norm(pt_ref - prev_center_w))
                    temp_bonus = max(-1.5, 0.8 * math.exp(-d_prev / 0.10))

                total_score = (
                    2.5 * len(chosen)
                    + 2.0 * mean_sam
                    + 1.0 * max_sin
                    + has_overhead
                    - 25.0 * mean_res
                    + temp_bonus
                )
                if total_score > best_score:
                    best_score = total_score
                    best_sel = {k: v[1] for k, v in chosen.items()}
                    best_pt = pt_ref
                    best_res = mean_res

    return best_sel, best_pt, best_res


def _carve_voxels_torch(
    selected: dict[str, MaskCandidate],
    views: dict[str, CameraView],
    lo: np.ndarray,
    hi: np.ndarray,
    step_m: float,
    device: str = "cuda",
) -> np.ndarray:
    """GPU-accelerated edge-aware 3D visual-hull carving (~2 ms for 400k voxels on RTX 3090)."""
    import torch

    dev = torch.device(device)
    xs = torch.arange(float(lo[0]), float(hi[0]) + 0.5 * step_m, step_m, device=dev, dtype=torch.float32)
    ys = torch.arange(float(lo[1]), float(hi[1]) + 0.5 * step_m, step_m, device=dev, dtype=torch.float32)
    zs = torch.arange(float(lo[2]), float(hi[2]) + 0.5 * step_m, step_m, device=dev, dtype=torch.float32)
    if xs.numel() == 0 or ys.numel() == 0 or zs.numel() == 0:
        return np.zeros((0, 3), dtype=np.float64)
    gx, gy, gz = torch.meshgrid(xs, ys, zs, indexing="ij")
    pts = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=1)
    n_pts = pts.shape[0]
    votes = torch.zeros(n_pts, device=dev, dtype=torch.int16)
    visible = torch.zeros(n_pts, device=dev, dtype=torch.int16)
    overhead_hit = torch.zeros(n_pts, device=dev, dtype=torch.bool)
    has_overhead = "cam_overhead" in selected

    border_px = 4.0
    for cid, cand in selected.items():
        v = views[cid]
        bx1, by1, bx2, by2 = cand.bbox_xyxy
        touch_l = bx1 <= border_px
        touch_r = bx2 >= (v.width - 1 - border_px)
        touch_t = by1 <= border_px
        touch_b = by2 >= (v.height - 1 - border_px)

        R_t = torch.tensor(v.R, device=dev, dtype=torch.float32)
        t_t = torch.tensor(v.t, device=dev, dtype=torch.float32)
        pts_c = pts @ R_t.T + t_t.unsqueeze(0)
        zc = pts_c[:, 2]
        safe_z = torch.clamp(zc, min=1e-4)
        fx, fy = float(v.intrinsic[0, 0]), float(v.intrinsic[1, 1])
        cx, cy = float(v.intrinsic[0, 2]), float(v.intrinsic[1, 2])
        ui = torch.round(fx * (pts_c[:, 0] / safe_z) + cx).to(torch.int64)
        vi = torch.round(fy * (pts_c[:, 1] / safe_z) + cy).to(torch.int64)

        front = zc > 0.05
        in_fov = front & (ui >= 0) & (ui < v.width) & (vi >= 0) & (vi < v.height)
        abstain = torch.zeros(n_pts, device=dev, dtype=torch.bool)
        if touch_l:
            abstain |= ui < 0
        if touch_r:
            abstain |= ui >= v.width
        if touch_t:
            abstain |= vi < 0
        if touch_b:
            abstain |= vi >= v.height
        abstain &= front
        counts_as_vis = in_fov | (front & (~abstain))
        visible += counts_as_vis.to(torch.int16)

        idx = torch.nonzero(in_fov, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        mask_t = torch.from_numpy(np.ascontiguousarray(cand.mask, dtype=np.bool_)).to(dev)
        hit = mask_t[vi[idx], ui[idx]]
        hit_idx = idx[hit]
        votes[hit_idx] += 1
        if cid == "cam_overhead":
            overhead_hit[hit_idx] = True

    req_vis = min(3, len(selected)) if len(selected) >= 3 else len(selected)
    wide_ok = overhead_hit if has_overhead else torch.ones(n_pts, device=dev, dtype=torch.bool)
    sel_mask = (visible >= req_vis) & (votes == visible) & wide_ok
    if int(sel_mask.sum().item()) < 16 and len(selected) >= 3:
        sel_mask = (visible >= req_vis) & (votes >= (visible - 1)) & wide_ok
    if int(sel_mask.sum().item()) < 16:
        sel_mask = (visible >= 2) & (votes == visible)
    return pts[sel_mask].detach().cpu().numpy().astype(np.float64)


def _carve_voxels(
    selected: dict[str, MaskCandidate],
    views: dict[str, CameraView],
    lo: np.ndarray,
    hi: np.ndarray,
    step_m: float,
    min_votes: int,
    device: str | None = None,
) -> np.ndarray:
    """Vectorized edge-aware 3D visual-hull carving inside [lo, hi] at resolution `step_m`.

    When `device` is a CUDA device (e.g. `'cuda'`), dispatches to the PyTorch GPU path
    (~50x faster). Otherwise uses vectorized CPU NumPy.
    """
    if device and str(device).startswith("cuda"):
        try:
            return _carve_voxels_torch(selected, views, lo, hi, step_m, device=str(device))
        except Exception:
            pass
    xs = np.arange(lo[0], hi[0] + 0.5 * step_m, step_m, dtype=np.float64)
    ys = np.arange(lo[1], hi[1] + 0.5 * step_m, step_m, dtype=np.float64)
    zs = np.arange(lo[2], hi[2] + 0.5 * step_m, step_m, dtype=np.float64)
    if xs.size == 0 or ys.size == 0 or zs.size == 0:
        return np.zeros((0, 3), dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    votes = np.zeros(pts.shape[0], dtype=np.int16)
    visible = np.zeros(pts.shape[0], dtype=np.int16)
    overhead_hit = np.zeros(pts.shape[0], dtype=np.bool_)
    has_overhead = "cam_overhead" in selected

    border_px = 4.0
    for cid, cand in selected.items():
        v = views[cid]
        bx1, by1, bx2, by2 = cand.bbox_xyxy
        touch_l = bx1 <= border_px
        touch_r = bx2 >= (v.width - 1 - border_px)
        touch_t = by1 <= border_px
        touch_b = by2 >= (v.height - 1 - border_px)

        u, vv, zc = v.project(pts)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(vv).astype(np.int32)
        in_fov = (zc > 0.05) & (ui >= 0) & (ui < v.width) & (vi >= 0) & (vi < v.height)

        # Voxel projects past a border that the mask actually touches -> camera abstains
        abstain = (zc > 0.05) & (
            (touch_l & (ui < 0))
            | (touch_r & (ui >= v.width))
            | (touch_t & (vi < 0))
            | (touch_b & (vi >= v.height))
        )
        # Camera actively votes (either inside FOV, or outside an UNTOUCHED border -> vote=0)
        counts_as_vis = in_fov | ((zc > 0.05) & (~abstain))
        visible[counts_as_vis] += 1

        idx = np.nonzero(in_fov)[0]
        if idx.size == 0:
            continue
        hit = cand.mask[vi[idx], ui[idx]]
        hit_idx = idx[hit]
        votes[hit_idx] += 1
        if cid == "cam_overhead":
            overhead_hit[hit_idx] = True

    req_vis = min(3, len(selected)) if len(selected) >= 3 else len(selected)
    wide_ok = overhead_hit if has_overhead else np.ones(pts.shape[0], dtype=np.bool_)
    occ = pts[(visible >= req_vis) & (votes == visible) & wide_ok]
    if occ.shape[0] < 16 and len(selected) >= 3:
        occ = pts[(visible >= req_vis) & (votes >= (visible - 1)) & wide_ok]
    if occ.shape[0] < 16:
        occ = pts[(visible >= 2) & (votes == visible)]
    return occ


def _oblique_horiz_dir(selected: dict[str, MaskCandidate], views: dict[str, CameraView]) -> np.ndarray | None:
    """Mean horizontal viewing direction (+XY unit vector from oblique cameras toward scene)."""
    dirs = []
    for cid in selected:
        v = views[cid]
        d = v.view_dir_w
        h = np.array([d[0], d[1]], dtype=np.float64)
        hn = float(np.linalg.norm(h))
        if hn >= 0.25:  # oblique camera (excludes pure top-down overhead)
            dirs.append(h / hn)
    if not dirs:
        return None
    m = np.mean(dirs, axis=0)
    mn = float(np.linalg.norm(m))
    return (m / mn) if mn > 1e-6 else None


def _rotmat_to_quat_wxyz(R: np.ndarray) -> list[float]:
    """Convert a 3x3 proper rotation matrix (det=+1) to unit quaternion [w, x, y, z]."""
    tr = float(R[0, 0] + R[1, 1] + R[2, 2])
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    q = q / max(float(np.linalg.norm(q)), 1e-12)
    return q.tolist()


def _voxelize_points(pts: np.ndarray, step_m: float = 0.004) -> np.ndarray:
    """Uniformly deduplicate a surface point cloud onto a cubic voxel grid."""
    if pts.shape[0] <= 60 or step_m <= 0.0:
        return pts
    q = np.floor(pts / float(step_m)).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_index=True)
    out = pts[idx]
    return out if out.shape[0] >= 20 else pts


def _estimate_slice_axis(
    pts: np.ndarray,
    u_front_xy: np.ndarray | None = None,
) -> np.ndarray | None:
    """Estimate upright symmetry axis via 3D SVD of horizontal Z-slice wall centers.

    When oblique cameras sit on one hemisphere (`u_front_xy` unit vector pointing from the
    object toward the cameras), tracking the camera-facing front wall (`p92` along `u_front_xy`)
    and symmetric lateral midpoint (`0.5*(p5 + p95)` along `u_perp`) eliminates BOTH top-cap
    L-shape skew AND Z-buffer back-wall self-occlusion, achieving ~1-2 deg accuracy on upright
    and moderately tilted rigid bodies (0-45 deg) even under 30% top finger occlusion.
    """
    if pts.shape[0] < 24:
        return None
    z = pts[:, 2]
    z0 = float(np.percentile(z, 1.0))
    z1 = float(np.percentile(z, 99.0))
    h_span = z1 - z0
    if h_span < 0.025:
        return None
    # Use metric height band [14%, 80%] (not point-count percentiles) so dense flat caps
    # never pull the slice grid into the top/bottom cap.
    edges = np.linspace(z0 + 0.14 * h_span, z0 + 0.80 * h_span, 7)
    min_per_slice = 5 if pts.shape[0] >= 80 else 4
    uf: np.ndarray | None = None
    up: np.ndarray | None = None
    if u_front_xy is not None:
        v = np.asarray(u_front_xy, dtype=np.float64).reshape(2)
        vn = float(np.linalg.norm(v))
        if vn >= 0.35:
            uf = v / vn
            up = np.array([-uf[1], uf[0]], dtype=np.float64)

    ctrs: list[list[float]] = []
    for i in range(len(edges) - 1):
        sl = pts[(z >= edges[i]) & (z < edges[i + 1])]
        if sl.shape[0] < min_per_slice:
            continue
        zm = 0.5 * float(edges[i] + edges[i + 1])
        if uf is not None and up is not None:
            pf = sl[:, :2] @ uf
            pp = sl[:, :2] @ up
            f_val = float(np.percentile(pf, 92.0))
            p_val = 0.5 * (float(np.percentile(pp, 5.0)) + float(np.percentile(pp, 95.0)))
            xy = f_val * uf + p_val * up
        else:
            xy = 0.5 * (
                np.percentile(sl[:, :2], 5.0, axis=0) + np.percentile(sl[:, :2], 95.0, axis=0)
            )
        ctrs.append([float(xy[0]), float(xy[1]), zm])
    if len(ctrs) < 3:
        return None
    C = np.asarray(ctrs, dtype=np.float64)
    Cc = C - C.mean(axis=0, keepdims=True)
    _, s, vt = np.linalg.svd(Cc)
    if s.size < 2 or float(s[0]) < 2.5 * max(float(s[1]), 1e-6):
        return None
    ax = vt[0]
    if ax[2] < 0.0:
        ax = -ax
    n = float(np.linalg.norm(ax))
    return (ax / n) if n > 1e-9 else None


def estimate_orientation_from_voxels(
    voxels: np.ndarray,
    *,
    upright_axis: str = "z",
    is_resting_on_table: bool = True,
    ref_half_extents: list[float] | np.ndarray | None = None,
    is_rgbd: bool = False,
    u_front_xy: np.ndarray | None = None,
    return_evidence: bool = False,
) -> tuple[list[float], float, float] | tuple[list[float], float, float, dict[str, Any]]:
    """Estimate `root_quat_wxyz`, horizontal long-axis `yaw_deg` in (-90, 90], and `tilt_deg`.

    With `return_evidence=True`, also returns a pose-evidence dict `{tilt_known, pose_evidence, ...}` that
    distinguishes a MEASURED tilt from an ASSUMED-upright default (e.g., too few points, no self-observed
    reference extents on the first frame, or a held squat body whose topple cannot be detected). Callers must
    treat `tilt_known=False` as UNKNOWN orientation rather than a confident 0 deg upright pose.

    Task-agnostic rigid-body orientation estimation from a 3D surface cloud or voxel volume:
      - Flat/planar bodies (`ref_aspect_z <= 0.35`): smallest 3D PCA eigenvector (surface normal).
      - Elongated/tall bodies (`ref_aspect_z >= 1.15`):
          * Toppled / heavily leaning (`cur_aspect_z < 1.05` or collapsed height): largest 3D PCA axis.
          * Upright / moderately tilted (0-45 deg, including top-occluded held items): Z-slice
            midpoint SVD axis (eliminates one-sided camera L-shape skew in RGB-D clouds).
      - Squat/intermediate bodies (`0.35 < ref_aspect_z < 1.15`): upright unless height clearly
        collapsed vs self-observed resting extents (toppled onto a thinner face).
    """
    if voxels.shape[0] < 10:
        ev0 = {"tilt_known": False, "pose_evidence": "insufficient_points_assumed_upright", "num_points": int(voxels.shape[0])}
        return ([1.0, 0.0, 0.0, 0.0], 0.0, 0.0, ev0) if return_evidence else ([1.0, 0.0, 0.0, 0.0], 0.0, 0.0)
    evidence_mode = "assumed_upright_default"

    pts_u = _voxelize_points(voxels, step_m=0.004) if is_rgbd else voxels

    # 1. Horizontal long-axis yaw from 2D XY footprint PCA
    xy = pts_u[:, :2]
    xy_c = xy - xy.mean(axis=0, keepdims=True)
    cov2 = (xy_c.T @ xy_c) / max(1, xy.shape[0] - 1)
    eigvals2, eigvecs2 = np.linalg.eigh(cov2)
    long_2d = eigvecs2[:, 1]  # largest variance direction in XY
    # Canonicalize to (-90, +90] deg
    yaw_rad = math.atan2(float(long_2d[1]), float(long_2d[0]))
    while yaw_rad > 0.5 * math.pi:
        yaw_rad -= math.pi
    while yaw_rad <= -0.5 * math.pi:
        yaw_rad += math.pi
    yaw_deg = math.degrees(yaw_rad)
    long_xy = np.array([math.cos(yaw_rad), math.sin(yaw_rad), 0.0], dtype=np.float64)

    # 2. Upright axis vector from pure 3D shape geometry
    lo = np.percentile(pts_u, 2.0, axis=0)
    hi = np.percentile(pts_u, 98.0, axis=0)
    ext = hi - lo
    wx, wy, h_z = float(ext[0]), float(ext[1]), float(ext[2])
    max_xy = float(max(wx, wy))
    cur_aspect_z = h_z / max(max_xy, 1e-4)

    has_ref = ref_half_extents is not None and len(ref_half_extents) >= 3
    if has_ref:
        ref_he = [max(1e-4, float(ref_half_extents[k])) for k in range(3)]
    else:
        ref_he = [max(1e-4, 0.5 * wx), max(1e-4, 0.5 * wy), max(1e-4, 0.5 * h_z)]
    ref_hz = ref_he[2]
    ref_max_xy = max(ref_he[0], ref_he[1])
    ref_min_xy = min(ref_he[0], ref_he[1])
    ref_aspect_z = ref_hz / max(ref_max_xy, 1e-4)

    vc = pts_u - pts_u.mean(axis=0, keepdims=True)
    cov3 = (vc.T @ vc) / max(1, pts_u.shape[0] - 1)
    eigvals3, eigvecs3 = np.linalg.eigh(cov3)

    up_vec = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    # Class A: Flat / planar bodies (e.g. trays, plates, lids) -> smallest PCA eigenvector is normal
    if is_rgbd and ref_aspect_z <= 0.35 and eigvals3[0] <= 0.15 * max(float(eigvals3[1]), 1e-9):
        cand_up = eigvecs3[:, 0]
        if cand_up[2] < 0.0:
            cand_up = -cand_up
        cand_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(cand_up[2])))))
        evidence_mode = "planar_normal_measured"
        if (not is_resting_on_table) or cand_tilt >= 8.0:
            up_vec = cand_up / max(float(np.linalg.norm(cand_up)), 1e-9)

    # Class B: Elongated / tall bodies (e.g. bottles, cans, cartons)
    elif ref_aspect_z >= 1.15 or cur_aspect_z >= 1.15:
        # Pure rigid-body invariant: an elongated body CANNOT topple onto its side without
        # stretching horizontally (`max_xy >= 1.15 * resting_width`). Requiring `stretched_horiz`
        # prevents both finger top-occlusion (midair) AND foreground bottom-occlusion (e.g. a
        # rear object partially hidden behind a front item) from triggering false topples!
        stretched_horiz = (not has_ref) or (max_xy >= 1.15 * (2.0 * ref_max_xy))
        toppled_tall = (cur_aspect_z < 0.98) and stretched_horiz
        if toppled_tall:
            # Fallen / heavily leaning tall object: longest 3D principal axis tracks its symmetry axis
            if eigvals3[2] >= 1.18 * max(float(eigvals3[1]), 1e-9):
                cand_up = eigvecs3[:, 2]
                if cand_up[2] < 0.0:
                    cand_up = -cand_up
                cand_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(cand_up[2])))))
                evidence_mode = "principal_axis_measured"
                if (not is_resting_on_table) or cand_tilt >= 20.0:
                    up_vec = cand_up / max(float(np.linalg.norm(cand_up)), 1e-9)
            else:
                evidence_mode = "toppled_axis_ambiguous_assumed_upright"
        elif is_rgbd:
            # Upright or moderately tilted (0-45 deg, including occluded held/rear objects):
            # Z-slice wall axis cancels one-sided camera L-shape skew & back-wall self-occlusion.
            ax = _estimate_slice_axis(pts_u, u_front_xy=u_front_xy)
            if ax is not None:
                cand_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(ax[2])))))
                evidence_mode = "slice_axis_measured"
                if (not is_resting_on_table) or cand_tilt >= 12.0:
                    up_vec = ax
            elif eigvals3[2] >= 1.35 * max(float(eigvals3[1]), 1e-9):
                cand_up = eigvecs3[:, 2]
                if cand_up[2] < 0.0:
                    cand_up = -cand_up
                cand_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(cand_up[2])))))
                evidence_mode = "principal_axis_measured"
                if (not is_resting_on_table) or cand_tilt >= 28.0:
                    up_vec = cand_up / max(float(np.linalg.norm(cand_up)), 1e-9)
        else:
            # Legacy pure-RGB visual hull path
            if eigvals3[2] >= 1.35 * max(float(eigvals3[1]), 1e-9):
                cand_up = eigvecs3[:, 2]
                if cand_up[2] < 0.0:
                    cand_up = -cand_up
                cand_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(cand_up[2])))))
                evidence_mode = "principal_axis_measured"
                if (not is_resting_on_table) or cand_tilt >= 28.0:
                    up_vec = cand_up / max(float(np.linalg.norm(cand_up)), 1e-9)

    # Class C: Squat / intermediate bodies -> detect genuine topple onto a thinner face
    # (requires horizontal stretch along at least one axis so foreground bottom-occlusion
    # never triggers a false topple!)
    elif is_rgbd and has_ref and h_z <= 0.76 * (2.0 * ref_hz) and cur_aspect_z <= 0.74 * ref_aspect_z:
        min_xy = float(min(wx, wy))
        stretched_any_xy = (min_xy >= 1.12 * (2.0 * ref_min_xy)) or (max_xy >= 1.12 * (2.0 * ref_max_xy))
        if stretched_any_xy:
            evidence_mode = "squat_topple_measured"
            cand_up = eigvecs3[:, 0] if (ref_hz < ref_min_xy) else eigvecs3[:, 1]
            if cand_up[2] < 0.0:
                cand_up = -cand_up
            cand_tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(cand_up[2])))))
            if cand_tilt >= 30.0:
                up_vec = cand_up / max(float(np.linalg.norm(cand_up)), 1e-9)
            else:
                # Fallback orthogonal horizontal axis when collapsed flat
                up_vec = np.array([-long_xy[1], long_xy[0], 0.0], dtype=np.float64)

    tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(up_vec[2])))))

    # Pose evidence: a MEASURED axis vs an ASSUMED-upright default outside the estimator's valid assumptions.
    measured = evidence_mode.endswith("_measured")
    if evidence_mode == "assumed_upright_default":
        squat_like = (not (ref_aspect_z >= 1.15 or cur_aspect_z >= 1.15)) and not (is_rgbd and ref_aspect_z <= 0.35)
        if squat_like and is_resting_on_table and has_ref:
            # Resting squat body with a self-observed reference and no collapse/stretch: upright is supported.
            evidence_mode = "squat_resting_consistent_with_reference"
            measured = True
        elif not has_ref:
            evidence_mode = "no_reference_extents_assumed_upright"
        elif not is_resting_on_table:
            evidence_mode = "held_body_topple_undetectable_assumed_upright"
    evidence: dict[str, Any] = {
        "tilt_known": bool(measured),
        "pose_evidence": evidence_mode,
        "num_points": int(pts_u.shape[0]),
    }

    # 3. Build orthonormal basis with `up_vec` placed in the column matching `upright_axis`
    # Project horizontal long axis orthogonal to up_vec
    ax_h = long_xy - float(np.dot(long_xy, up_vec)) * up_vec
    if float(np.linalg.norm(ax_h)) < 1e-4:
        ref = np.array([1.0, 0.0, 0.0]) if abs(up_vec[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        ax_h = ref - float(np.dot(ref, up_vec)) * up_vec
    ax_h = ax_h / max(float(np.linalg.norm(ax_h)), 1e-9)
    ax_s = np.cross(up_vec, ax_h)
    ax_s = ax_s / max(float(np.linalg.norm(ax_s)), 1e-9)

    ua = upright_axis.lower()
    if ua == "y":
        # Local Y = up_vec, Local X = ax_h, Local Z = X x Y
        col_x = ax_h
        col_y = up_vec
        col_z = np.cross(col_x, col_y)
        col_z /= max(float(np.linalg.norm(col_z)), 1e-9)
        R = np.column_stack([col_x, col_y, col_z])
    elif ua == "x":
        col_x = up_vec
        col_y = ax_h
        col_z = np.cross(col_x, col_y)
        col_z /= max(float(np.linalg.norm(col_z)), 1e-9)
        R = np.column_stack([col_x, col_y, col_z])
    else:
        # Local Z = up_vec, Local X = ax_h, Local Y = Z x X
        R = np.column_stack([ax_h, ax_s, up_vec])

    if return_evidence:
        return _rotmat_to_quat_wxyz(R), float(yaw_deg), float(tilt_deg), evidence
    return _rotmat_to_quat_wxyz(R), float(yaw_deg), float(tilt_deg)


def _clean_mask_bounds(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    """Return outlier-filtered continuous outer pixel bounds `(u1, v1, u2, v2)` of a binary mask.

    Drops isolated stray SAM specks far outside the `[p2, p98]` dense core while preserving
    exact outer tangent pixels (`min - 0.5`, `max + 0.5`) of the object silhouette.
    """
    ys, xs = np.nonzero(mask)
    if xs.size < 12:
        return None
    x_lo, x_hi = float(np.percentile(xs, 2.0)), float(np.percentile(xs, 98.0))
    y_lo, y_hi = float(np.percentile(ys, 2.0)), float(np.percentile(ys, 98.0))
    mx = 0.35 * max(x_hi - x_lo, 12.0)
    my = 0.35 * max(y_hi - y_lo, 12.0)
    keep = (xs >= x_lo - mx) & (xs <= x_hi + mx) & (ys >= y_lo - my) & (ys <= y_hi + my)
    if int(keep.sum()) >= 12:
        xs = xs[keep]
        ys = ys[keep]
    return float(xs.min()) - 0.5, float(ys.min()) - 0.5, float(xs.max()) + 0.5, float(ys.max()) + 0.5


def _overhead_epipolar_exit_z_top(
    selected: dict[str, MaskCandidate],
    views: dict[str, CameraView],
    z_floor: float,
) -> float | None:
    """Estimate `z_top` by intersecting oblique top-silhouette rays with `cam_overhead`'s mask exit.

    For any unclipped oblique view, walking downward along its top-silhouette ray traces an
    epipolar line across `cam_overhead`. Where that ray exits `cam_overhead`'s mask marks the
    far top rim `(x_far, y_far, z_top)` without front-top oblique bevel inflation.
    """
    if "cam_overhead" not in selected or "cam_overhead" not in views:
        return None
    v_oh = views["cam_overhead"]
    m_oh = selected["cam_overhead"].mask
    z_exits: list[float] = []
    for cid, cand in selected.items():
        if cid == "cam_overhead":
            continue
        v = views[cid]
        if float(np.linalg.norm(v.view_dir_w[:2])) < 0.25:
            continue
        _, by1, _, _ = cand.bbox_xyxy
        if by1 <= 4.0:
            continue
        ys, xs = np.nonzero(cand.mask)
        if ys.size < 12:
            continue
        v_top = float(np.percentile(ys, 1.0))
        top_band = ys <= (v_top + 2.5)
        u_top = float(np.median(xs[top_band])) if int(top_band.sum()) >= 1 else float(cand.centroid_uv[0])
        o_w, d_w = v.pixel_ray_w(u_top, v_top)
        if float(d_w[2]) >= -0.05:
            continue
        t_hi = (z_floor + 0.28 - float(o_w[2])) / float(d_w[2])
        t_lo = (z_floor + 0.01 - float(o_w[2])) / float(d_w[2])
        t_min, t_max = max(0.05, min(t_hi, t_lo)), max(t_hi, t_lo)
        if t_max <= t_min + 1e-4:
            continue
        ts = np.linspace(t_min, t_max, 400)
        pts = o_w[None, :] + ts[:, None] * d_w[None, :]
        u, vv, zc = v_oh.project(pts)
        ui = np.rint(u).astype(np.int32)
        vi = np.rint(vv).astype(np.int32)
        ok = (zc > 0.05) & (ui >= 0) & (ui < v_oh.width) & (vi >= 0) & (vi < v_oh.height)
        hit = np.zeros(ts.shape[0], dtype=np.bool_)
        hit[ok] = m_oh[vi[ok], ui[ok]]
        idx = np.nonzero(hit)[0]
        if idx.size >= 2:
            z_ex = float(pts[idx[-1], 2])
            if z_ex > z_floor + 0.012:
                z_exits.append(z_ex)
    if not z_exits:
        return None
    return float(np.median(z_exits))


# Precomputed 24-vertex upright cylinder template in normalized [-1, +1]^2 x {0, 1}
_CYL_ANGLES = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
_CYL_RING = np.column_stack([np.cos(_CYL_ANGLES), np.sin(_CYL_ANGLES)])
_UPRIGHT_CYL_NORM = np.vstack(
    [
        np.column_stack([_CYL_RING, np.zeros(_CYL_RING.shape[0], dtype=np.float64)]),
        np.column_stack([_CYL_RING, np.ones(_CYL_RING.shape[0], dtype=np.float64)]),
    ]
)


def _fit_upright_silhouette_bounds(
    selected: dict[str, MaskCandidate],
    views: dict[str, CameraView],
    z_floor: float,
    init_center_xy: np.ndarray,
    init_half_xy: np.ndarray,
    init_height: float,
    *,
    max_half_xy: float = 0.22,
    max_height: float = 0.30,
) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Fit exact upright 3D bounds `(cx, cy, hx, hy, h)` to multi-view 2D silhouettes.

    Directly minimizes reprojection error between the projected outer bounds of an upright
    resting volume `[cx±hx, cy±hy, z_floor..z_floor+h]` and every unclipped 2D mask border
    across all calibrated cameras via damped Gauss-Newton with Huber IRLS.

    This analytically eliminates BOTH `cam_overhead` radial cone distortion AND one-sided
    oblique front-top visual-hull bevels, while skipping any border where a mask touches
    the image edge (`<= 4 px`) and downweighting single-view partial occlusions via Huber IRLS.
    """
    obs: list[tuple[CameraView, int, float]] = []  # (view, side: 0=u1,1=u2,2=v1,3=v2, target_px)
    n_oblique = 0
    border = 4.0
    for cid, cand in selected.items():
        if cid not in views or cand.area_px < 16:
            continue
        v = views[cid]
        bounds = _clean_mask_bounds(cand.mask)
        if bounds is None:
            continue
        u1, v1, u2, v2 = bounds
        bx1, by1, bx2, by2 = cand.bbox_xyxy
        added_here = 0
        if bx1 > border:
            obs.append((v, 0, u1))
            added_here += 1
        if bx2 < (v.width - 1 - border):
            obs.append((v, 1, u2))
            added_here += 1
        if by1 > border:
            obs.append((v, 2, v1))
            added_here += 1
        if by2 < (v.height - 1 - border):
            obs.append((v, 3, v2))
            added_here += 1
        if added_here > 0 and float(np.linalg.norm(v.view_dir_w[:2])) >= 0.25:
            n_oblique += 1

    if len(obs) < 6 or n_oblique < 1:
        return None

    pts_norm = _UPRIGHT_CYL_NORM
    n_obs = len(obs)
    unique_views: dict[str, CameraView] = {v.cam_id: v for v, _, _ in obs}

    def residuals(p: np.ndarray) -> np.ndarray:
        cx, cy, hx, hy, h = p
        pts = np.empty((pts_norm.shape[0], 3), dtype=np.float64)
        pts[:, 0] = cx + hx * pts_norm[:, 0]
        pts[:, 1] = cy + hy * pts_norm[:, 1]
        pts[:, 2] = z_floor + h * pts_norm[:, 2]
        proj_bounds: dict[str, tuple[float, float, float, float]] = {}
        for cid_k, vk in unique_views.items():
            u, vv, zc = vk.project(pts)
            if np.any(zc <= 0.05):
                return np.full(n_obs, 1e3, dtype=np.float64)
            proj_bounds[cid_k] = (float(u.min()), float(u.max()), float(vv.min()), float(vv.max()))
        res = np.empty(n_obs, dtype=np.float64)
        for i, (vk, side, target) in enumerate(obs):
            res[i] = proj_bounds[vk.cam_id][side] - target
        return res

    p = np.array(
        [
            float(init_center_xy[0]),
            float(init_center_xy[1]),
            max(0.012, min(max_half_xy, float(init_half_xy[0]))),
            max(0.012, min(max_half_xy, float(init_half_xy[1]))),
            max(0.015, min(max_height, float(init_height))),
        ],
        dtype=np.float64,
    )
    eps = 1e-4
    lam = 1e-2
    delta = 4.0
    I5 = np.eye(5, dtype=np.float64)

    for _ in range(25):
        r0 = residuals(p)
        abs_r = np.abs(r0)
        hw = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-6))
        J = np.empty((n_obs, 5), dtype=np.float64)
        for j in range(5):
            p2 = p.copy()
            p2[j] += eps
            J[:, j] = (residuals(p2) - r0) / eps
        JW = J * hw[:, None]
        H = JW.T @ J + lam * I5
        g = JW.T @ r0
        try:
            dp = -np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        cost0 = float(np.sum(hw * r0 * r0))
        accepted = False
        step_s = 1.0
        for _ls in range(6):
            cand_p = p + step_s * dp
            cand_p[2] = max(0.010, min(max_half_xy, cand_p[2]))
            cand_p[3] = max(0.010, min(max_half_xy, cand_p[3]))
            cand_p[4] = max(0.012, min(max_height, cand_p[4]))
            rc = residuals(cand_p)
            if float(np.sum(hw * rc * rc)) < cost0:
                p = cand_p
                lam = max(1e-4, lam * 0.5)
                accepted = True
                break
            step_s *= 0.5
        if not accepted:
            lam *= 5.0
            if lam > 1e4:
                break
        if float(np.linalg.norm(step_s * dp)) < 1e-5:
            break

    r_final = residuals(p)
    abs_final = np.abs(r_final)
    med_px = float(np.median(abs_final))
    p75_px = float(np.percentile(abs_final, 75.0))
    # Reject genuinely inconsistent fits while tolerating 1-3 occluded edges (e.g. tray rim or fingers)
    if med_px > 2.5 or p75_px > 4.5:
        return None
    cx, cy, hx, hy, h = p
    center_w = np.array([cx, cy, z_floor + 0.5 * h], dtype=np.float64)
    half_extents_w = np.array([hx, hy, 0.5 * h], dtype=np.float64)
    return center_w, half_extents_w, p75_px


def _estimate_oblique_apex_z_top(
    selected: dict[str, MaskCandidate],
    views: dict[str, CameraView],
    center_xy: np.ndarray,
    *,
    z_floor: float | None = None,
    depth_shift_m: float = 0.018,
) -> float | None:
    """Fallback `z_top` estimator via oblique top-silhouette ray intersection."""
    z_ests: list[float] = []
    cx, cy = float(center_xy[0]), float(center_xy[1])
    for cid, cand in selected.items():
        v = views[cid]
        d_cam = v.view_dir_w
        h_vec = np.array([d_cam[0], d_cam[1]], dtype=np.float64)
        hn = float(np.linalg.norm(h_vec))
        if hn < 0.25:
            continue
        bx1, by1, bx2, by2 = cand.bbox_xyxy
        if by1 <= 4.0:
            continue
        ys, xs = np.nonzero(cand.mask)
        if ys.size < 10:
            continue
        v_top = float(np.percentile(ys, 2.0))
        top_band = ys <= (v_top + 3.0)
        u_top = float(np.median(xs[top_band])) if int(top_band.sum()) >= 1 else float(cand.centroid_uv[0])

        o_w, d_w = v.pixel_ray_w(u_top, v_top)
        u_h = h_vec / hn
        denom = float(d_w[0] * u_h[0] + d_w[1] * u_h[1])
        if abs(denom) < 0.15:
            continue
        tx = cx + float(depth_shift_m) * float(u_h[0])
        ty = cy + float(depth_shift_m) * float(u_h[1])
        numer = (tx - float(o_w[0])) * float(u_h[0]) + (ty - float(o_w[1])) * float(u_h[1])
        t = numer / denom
        if t <= 0.10 or t >= 3.0:
            continue
        z_hit = float(o_w[2] + t * d_w[2])
        if z_floor is not None and z_hit < z_floor + 0.015:
            continue
        z_ests.append(z_hit)
    if not z_ests:
        return None
    return float(np.median(z_ests))


def reconstruct_object_3d_visual_hull(
    selected: dict[str, MaskCandidate],
    views: dict[str, CameraView],
    approx_center_w: np.ndarray,
    *,
    is_container: bool = False,
    upright_axis: str = "z",
    table_z_m: float | None = None,
    is_resting: bool = True,
    coarse_step_m: float = 0.010,
    fine_step_m: float = 0.0025,
    device: str | None = None,
) -> dict[str, Any] | None:
    """Coarse-to-fine multi-view visual-hull 3D reconstruction with projective-bevel correction.

    Returns a `scene_objects_w`-compatible dict plus diagnostic metadata (`front_z_min_m`,
    `back_z_max_m`, `yaw_deg`, `tilt_deg`, `num_voxels`, `views_used`).
    """
    n_views = len(selected)
    if n_views < 2:
        return None
    min_votes = n_views  # strict consensus first; `_carve_voxels` relaxes to n_views-1 if needed

    # Stage 1: Coarse carving to find tight volume around triangulated center
    r_xy = 0.34 if is_container else 0.22
    r_z = 0.20
    c_lo = approx_center_w - np.array([r_xy, r_xy, r_z], dtype=np.float64)
    c_hi = approx_center_w + np.array([r_xy, r_xy, r_z], dtype=np.float64)
    coarse = _carve_voxels(selected, views, c_lo, c_hi, coarse_step_m, min_votes=min_votes, device=device)
    if coarse.shape[0] < 8:
        return None

    # Stage 2: Fine 2.5 mm carving inside padded coarse AABB
    pad = np.array([0.020, 0.020, 0.020], dtype=np.float64)
    f_lo = coarse.min(axis=0) - pad
    f_hi = coarse.max(axis=0) + pad
    # Keep fine voxel count bounded even for very large objects
    span = np.maximum(f_hi - f_lo, 1e-3)
    est_n = float(np.prod(span / fine_step_m))
    step = fine_step_m if est_n <= 450_000 else float(fine_step_m * (est_n / 450_000) ** (1.0 / 3.0))
    voxels = _carve_voxels(selected, views, f_lo, f_hi, step, min_votes=min_votes, device=device)
    if voxels.shape[0] < 16:
        voxels = coarse

    # Measure bevel-free front_z_min along the oblique camera viewing axis
    u_view = _oblique_horiz_dir(selected, views)
    front_z_min: float | None = None
    back_z_max: float | None = None
    if u_view is not None and voxels.shape[0] >= 30:
        proj = voxels[:, 0] * u_view[0] + voxels[:, 1] * u_view[1]
        p_front_cut = float(np.percentile(proj, 25.0))
        front_vox = voxels[proj <= p_front_cut]
        if front_vox.shape[0] >= 5:
            front_z_min = float(np.percentile(front_vox[:, 2], 1.0))

    # Step A: Clip under-table shadow bevel using resting floor (`table_z_m` or `front_z_min`)
    clipped = voxels
    z_floor = table_z_m if table_z_m is not None else front_z_min
    if is_resting and z_floor is not None:
        m_floor = clipped[:, 2] >= (z_floor - 0.002)
        if int(m_floor.sum()) >= 16:
            clipped = clipped[m_floor]

    # Step B: Eliminate oblique front-top bevel & overhead radial cone distortion cleanly!
    # - Wide containers (tray): rear-edge `p94` slice directly measures true rim height.
    # - Compact / tall resting items (cans, bottles, cartons, tins):
    #   1. Restrict to grounded columns (touching `[z_floor, z_floor + 15 mm]`) + overhead
    #      epipolar-exit height `z_exit` to form a bevel-free initialization / fallback.
    #   2. Fit an exact upright resting volume `(cx, cy, hx, hy, h)` directly against all
    #      unclipped 2D mask silhouettes via Huber-IRLS Gauss-Newton. This analytically
    #      cancels BOTH overhead radial cone bloat AND one-sided oblique front-top bevels
    #      to sub-pixel (~0.7 px / ~5 mm) accuracy.
    silhouette_rms_px: float | None = None
    fitted_bounds: tuple[np.ndarray, np.ndarray] | None = None
    xy_vox = clipped

    if is_resting and u_view is not None and clipped.shape[0] >= 30:
        if is_container:
            proj_c = clipped[:, 0] * u_view[0] + clipped[:, 1] * u_view[1]
            back_vox = clipped[proj_c >= float(np.percentile(proj_c, 94.0))]
            if back_vox.shape[0] >= 5:
                cand_top = float(np.percentile(back_vox[:, 2], 97.0))
                if z_floor is None or cand_top > z_floor + 0.012:
                    back_z_max = cand_top
                    m_ceil = clipped[:, 2] <= (cand_top + 0.002)
                    if int(m_ceil.sum()) >= 16:
                        clipped = clipped[m_ceil]
        elif z_floor is not None:
            # 1. Grounded-column filter: keep only vertical (x, y) columns that actually
            #    contact the supporting surface `[z_floor, z_floor + 15 mm]`, deleting floating
            #    front-top oblique bevels and overhead top-inner cone shrinkage.
            ix = np.rint((clipped[:, 0] - f_lo[0]) / max(step, 1e-4)).astype(np.int32)
            iy = np.rint((clipped[:, 1] - f_lo[1]) / max(step, 1e-4)).astype(np.int32)
            keys = ix.astype(np.int64) * 100000 + iy.astype(np.int64)
            base_mask = clipped[:, 2] <= (float(z_floor) + 0.015)
            grounded_keys = np.unique(keys[base_mask])
            is_grounded = np.isin(keys, grounded_keys)
            g_vox = clipped[is_grounded] if int(is_grounded.sum()) >= 25 else clipped
            g_keys_raw = keys[is_grounded] if int(is_grounded.sum()) >= 25 else keys

            order = np.argsort(g_keys_raw)
            g_keys = g_keys_raw[order]
            g_z = g_vox[order, 2]
            g_xy = g_vox[order, :2]
            _, start_idx = np.unique(g_keys, return_index=True)
            col_zmax = np.maximum.reduceat(g_z, start_idx)
            col_xy = g_xy[start_idx]

            z_exit = _overhead_epipolar_exit_z_top(selected, views, float(z_floor))
            z_top_init = (
                z_exit
                if z_exit is not None
                else float(np.percentile(col_zmax, 75.0))
            )
            h_init = max(0.020, min(0.28, z_top_init - float(z_floor)))
            solid_cols = col_xy[col_zmax >= (float(z_floor) + 0.70 * h_init)]
            if solid_cols.shape[0] < 16:
                solid_cols = col_xy[col_zmax >= (float(z_floor) + 0.45 * h_init)]
            if solid_cols.shape[0] < 16:
                solid_cols = col_xy

            lo_g = np.percentile(solid_cols, 1.0, axis=0)
            hi_g = np.percentile(solid_cols, 99.0, axis=0)
            init_c_xy = 0.5 * (lo_g + hi_g)
            init_h_xy = np.maximum(0.015, 0.5 * (hi_g - lo_g))

            # 2. Sub-pixel multi-view silhouette-bound fitting (exact projective solution)
            fit_res = _fit_upright_silhouette_bounds(
                selected,
                views,
                float(z_floor),
                init_c_xy,
                init_h_xy,
                h_init,
            )
            if fit_res is not None:
                fit_c, fit_h, rms_px = fit_res
                xy_shift = float(np.linalg.norm(fit_c[:2] - init_c_xy))
                if rms_px <= 4.0 and xy_shift <= 0.12:
                    fitted_bounds = (fit_c, fit_h)
                    silhouette_rms_px = rms_px
                    back_z_max = float(fit_c[2] + fit_h[2])
                    # Clip voxel cloud cleanly to fitted 3D volume for orientation PCA
                    pad_xy = 0.008
                    m_in = (
                        (clipped[:, 0] >= fit_c[0] - fit_h[0] - pad_xy)
                        & (clipped[:, 0] <= fit_c[0] + fit_h[0] + pad_xy)
                        & (clipped[:, 1] >= fit_c[1] - fit_h[1] - pad_xy)
                        & (clipped[:, 1] <= fit_c[1] + fit_h[1] + pad_xy)
                        & (clipped[:, 2] <= back_z_max + 0.004)
                    )
                    if int(m_in.sum()) >= 25:
                        clipped = clipped[m_in]
                        xy_vox = clipped

            # Fallback if silhouette fit did not meet strict RMS/sanity criteria:
            # use bevel-free grounded-column intersection bounds (never the unclipped top bevel!)
            if fitted_bounds is None:
                z_fb = z_exit if z_exit is not None else _estimate_oblique_apex_z_top(
                    selected, views, init_c_xy, z_floor=z_floor, depth_shift_m=0.018
                )
                if z_fb is not None and z_fb > float(z_floor) + 0.012:
                    back_z_max = float(z_fb)
                    m_ceil = g_vox[:, 2] <= (back_z_max + 0.004)
                    if int(m_ceil.sum()) >= 16:
                        clipped = g_vox[m_ceil]
                lo_fb = np.array([float(lo_g[0]), float(lo_g[1]), float(z_floor)], dtype=np.float64)
                hi_fb = np.array(
                    [float(hi_g[0]), float(hi_g[1]), float(back_z_max if back_z_max is not None else z_top_init)],
                    dtype=np.float64,
                )
                if hi_fb[2] <= lo_fb[2] + 0.004:
                    hi_fb[2] = lo_fb[2] + 0.010
                fitted_bounds = (0.5 * (lo_fb + hi_fb), 0.5 * (hi_fb - lo_fb))
                xy_vox = clipped

    # Extract final metric bounds
    if fitted_bounds is not None:
        center_w, half_extents_w = fitted_bounds
        lo = center_w - half_extents_w
        hi = center_w + half_extents_w
    else:
        lo = np.percentile(clipped, 1.0, axis=0)
        hi = np.percentile(clipped, 99.0, axis=0)
        if is_resting and table_z_m is not None:
            lo[2] = max(float(lo[2]), float(table_z_m))
        if hi[2] <= lo[2] + 0.004:
            hi[2] = lo[2] + 0.010
        center_w = 0.5 * (lo + hi)
        half_extents_w = 0.5 * (hi - lo)

    quat_wxyz, yaw_deg, tilt_deg = estimate_orientation_from_voxels(
        xy_vox if (is_resting and not is_container) else clipped,
        upright_axis=upright_axis,
        is_resting_on_table=is_resting,
    )
    # If resting non-container was checked on xy_vox, still detect severe toppling (>35 deg)
    if is_resting and (not is_container) and clipped.shape[0] >= 30:
        q_full, _, tilt_full = estimate_orientation_from_voxels(
            clipped, upright_axis=upright_axis, is_resting_on_table=True
        )
        if tilt_full >= 35.0 and (float(hi[2] - lo[2]) < 0.85 * max(float(hi[0] - lo[0]), float(hi[1] - lo[1]))):
            quat_wxyz, tilt_deg = q_full, tilt_full

    return {
        "center_w": center_w.tolist(),
        "half_extents_w": half_extents_w.tolist(),
        "root_pos_w": center_w.tolist(),
        "root_quat_wxyz": quat_wxyz,
        "yaw_deg": round(yaw_deg, 2),
        "tilt_deg": round(tilt_deg, 2),
        "front_z_min_m": round(front_z_min, 5) if front_z_min is not None else None,
        "back_z_max_m": round(back_z_max, 5) if back_z_max is not None else None,
        "silhouette_rms_px": round(silhouette_rms_px, 2) if silhouette_rms_px is not None else None,
        "num_voxels": int(clipped.shape[0]),
        "views_used": sorted(selected.keys()),
        "mean_sam_score": round(float(np.mean([c.score for c in selected.values()])), 4),
        "source": "sam3_multiview",
    }


# ------------------------------------------------------------------ Multi-View RGB-D Point Cloud
def decode_depth_png_bytes(raw: bytes, depth_scale: float = 10000.0) -> np.ndarray:
    """Decode a 16-bit PNG depth image into an `(H, W)` float64 array in meters."""
    from PIL import Image

    im = Image.open(io.BytesIO(raw))
    arr = np.asarray(im, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[..., 0]
    scale = float(depth_scale) if float(depth_scale) > 0.0 else 10000.0
    depth_m = arr / scale
    depth_m[~np.isfinite(depth_m) | (depth_m <= 0.0)] = 0.0
    return depth_m


def unproject_mask_to_world(
    view: CameraView,
    mask: np.ndarray,
    depth_m: np.ndarray,
    *,
    min_depth_m: float = 0.08,
    max_depth_m: float = 4.0,
    edge_jump_m: float = 0.030,
    max_points: int = 2500,
) -> np.ndarray:
    """Back-project a 2D SAM instance mask + calibrated metric depth map into world XYZ points.

    Uses 1-px interior core statistics and boundary depth-cliff rejection to discard
    background tabletop/wall bleed and foreground arm bleed WITHOUT eroding true object edges.
    """
    m = np.asarray(mask, dtype=np.bool_)
    d = np.asarray(depth_m, dtype=np.float64)
    if m.shape != d.shape:
        return np.zeros((0, 3), dtype=np.float64)

    valid = m & np.isfinite(d) & (d > min_depth_m) & (d < max_depth_m)
    n_valid = int(valid.sum())
    if n_valid < 8:
        return np.zeros((0, 3), dtype=np.float64)

    # 1. Interior 1-px eroded mask (pure NumPy, ~0.2 ms)
    interior = np.zeros_like(valid)
    if valid.shape[0] >= 3 and valid.shape[1] >= 3:
        interior[1:-1, 1:-1] = (
            valid[1:-1, 1:-1]
            & valid[:-2, 1:-1]
            & valid[2:, 1:-1]
            & valid[1:-1, :-2]
            & valid[1:-1, 2:]
        )

    keep = valid.copy()
    n_int = int(interior.sum())
    if n_int >= 20:
        d_core = d[interior]
        # Reject gross depth outliers (e.g. distant background bleed or foreground arm intrusion)
        d_lo = float(np.percentile(d_core, 2.0)) - 0.025
        d_hi = float(np.percentile(d_core, 98.0)) + 0.025
        keep &= (d >= d_lo) & (d <= d_hi)

        # Boundary depth-cliff filter: keep a 1-px boundary pixel only if at least one of its
        # 4-connected valid interior neighbors agrees within `edge_jump_m`.
        boundary = keep & (~interior)
        if np.any(boundary):
            h_img, w_img = d.shape
            min_nb_diff = np.full((h_img, w_img), np.inf, dtype=np.float64)
            # Up neighbor (y-1)
            ok_u = interior[:-1, :]
            diff_u = np.abs(d[1:, :] - d[:-1, :])
            min_nb_diff[1:, :] = np.where(ok_u, np.minimum(min_nb_diff[1:, :], diff_u), min_nb_diff[1:, :])
            # Down neighbor (y+1)
            ok_d = interior[1:, :]
            diff_d = np.abs(d[:-1, :] - d[1:, :])
            min_nb_diff[:-1, :] = np.where(ok_d, np.minimum(min_nb_diff[:-1, :], diff_d), min_nb_diff[:-1, :])
            # Left neighbor (x-1)
            ok_l = interior[:, :-1]
            diff_l = np.abs(d[:, 1:] - d[:, :-1])
            min_nb_diff[:, 1:] = np.where(ok_l, np.minimum(min_nb_diff[:, 1:], diff_l), min_nb_diff[:, 1:])
            # Right neighbor (x+1)
            ok_r = interior[:, 1:]
            diff_r = np.abs(d[:, :-1] - d[:, 1:])
            min_nb_diff[:, :-1] = np.where(ok_r, np.minimum(min_nb_diff[:, :-1], diff_r), min_nb_diff[:, :-1])

            keep &= (~boundary) | (min_nb_diff <= float(edge_jump_m))

    ys, xs = np.nonzero(keep)
    if xs.size < 8:
        ys, xs = np.nonzero(valid)
    if xs.size < 4:
        return np.zeros((0, 3), dtype=np.float64)

    # Balanced deterministic subsampling so high-pixel close cameras don't swamp far views
    if xs.size > max_points:
        idx = np.linspace(0, xs.size - 1, max_points, dtype=np.int64)
        ys = ys[idx]
        xs = xs[idx]

    depths = d[ys, xs]
    fx, fy = float(view.intrinsic[0, 0]), float(view.intrinsic[1, 1])
    cx, cy = float(view.intrinsic[0, 2]), float(view.intrinsic[1, 2])
    xc = (xs.astype(np.float64) - cx) * depths / fx
    yc = (ys.astype(np.float64) - cy) * depths / fy
    pts_c = np.column_stack((xc, yc, depths))
    # Inverse of `pts_c = pts_w @ R.T + t` is `pts_w = pts_c @ R + cam_center_w`
    pts_w = pts_c @ view.R + view.cam_center_w[None, :]
    return pts_w


def reconstruct_object_3d_rgbd(
    selected: dict[str, MaskCandidate],
    views: dict[str, CameraView],
    depths_m: dict[str, np.ndarray],
    approx_center_w: np.ndarray | None = None,
    *,
    is_container: bool = False,
    upright_axis: str = "z",
    table_z_m: float | None = None,
    is_resting: bool = True,
    ref_half_extents: list[float] | np.ndarray | None = None,
) -> dict[str, Any] | None:
    """Zero-GT, task-agnostic calibrated multi-view RGB-D + SAM 3 metric 3D reconstruction.

    Fuses back-projected 3D surface point clouds across calibrated RGB-D views using
    scale-invariant 3D AABB-gap clustering (works identically for 2 cm balls, 10 cm cans,
    32 cm trays, and 60 cm microwaves — no `is_container` special-casing), removes tabletop
    skirt bleed, and computes millimeter-accurate 3D AABB (`center_w`, `half_extents_w`)
    and orientation (`root_quat_wxyz`, `yaw_deg`, `tilt_deg`).
    """
    del is_container  # Kept only for backward-compatible signature; geometry is 100% task-agnostic.
    per_view: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for cid, cand in selected.items():
        if cid not in views or cid not in depths_m:
            continue
        pts = unproject_mask_to_world(views[cid], cand.mask, depths_m[cid])
        if pts.shape[0] < 10:
            continue
        lo_v = np.percentile(pts, 5.0, axis=0)
        hi_v = np.percentile(pts, 95.0, axis=0)
        per_view.append((cid, pts, lo_v, hi_v, float(cand.score)))

    if not per_view:
        return None

    # Step 1: Scale-invariant cross-view 3D AABB-gap clustering (drops views whose mask
    # landed on an occluding robot arm without ever rejecting large objects like microwaves!)
    if len(per_view) >= 2:
        n_v = len(per_view)
        visited = [False] * n_v
        comps: list[list[int]] = []
        for i in range(n_v):
            if visited[i]:
                continue
            stack = [i]
            visited[i] = True
            comp: list[int] = []
            while stack:
                u = stack.pop()
                comp.append(u)
                for w in range(n_v):
                    if visited[w]:
                        continue
                    if _aabb_gap_3d(per_view[u][2], per_view[u][3], per_view[w][2], per_view[w][3]) <= 0.06:
                        visited[w] = True
                        stack.append(w)
            comps.append(comp)

        def _comp_rank(comp: list[int]) -> tuple[int, float]:
            score_sum = sum(per_view[idx][4] for idx in comp)
            if approx_center_w is not None:
                c_lo = np.min(np.stack([per_view[idx][2] for idx in comp], axis=0), axis=0)
                c_hi = np.max(np.stack([per_view[idx][3] for idx in comp], axis=0), axis=0)
                d_ref = float(np.linalg.norm(0.5 * (c_lo + c_hi) - approx_center_w))
                score_sum -= 4.0 * d_ref
            return (len(comp), score_sum)

        best_comp = max(comps, key=_comp_rank)
        per_view = [per_view[idx] for idx in best_comp]

    used_cids = sorted(x[0] for x in per_view)
    pts_all = np.concatenate([x[1] for x in per_view], axis=0)
    if pts_all.shape[0] < 12:
        return None

    # Step 2: Spatial cluster outlier rejection (padded 5th-95th percentile fence per axis)
    q05 = np.percentile(pts_all, 5.0, axis=0)
    q95 = np.percentile(pts_all, 95.0, axis=0)
    span = np.maximum(q95 - q05, 0.025)
    pad = np.maximum(0.015, 0.35 * span)
    in_fence = np.all((pts_all >= (q05 - pad)) & (pts_all <= (q95 + pad)), axis=1)
    if int(in_fence.sum()) >= 12:
        pts_all = pts_all[in_fence]

    # Measure resting bottom Z directly from the fused surface cloud (for Pass-1 table_z_est)
    front_z_min = float(np.percentile(pts_all[:, 2], 1.0))

    # Step 3: Tabletop clipping & tabletop-skirt rejection
    pts_clean = pts_all
    if is_resting and table_z_m is not None:
        m_above = pts_clean[:, 2] >= (float(table_z_m) - 0.002)
        if int(m_above.sum()) >= 12:
            pts_clean = pts_clean[m_above]

    z_hi = float(np.percentile(pts_clean[:, 2], 99.7))
    z_lo_raw = float(np.percentile(pts_clean[:, 2], 0.5))
    xy_span_raw = np.percentile(pts_clean[:, :2], 99.0, axis=0) - np.percentile(pts_clean[:, :2], 1.0, axis=0)
    wide_resting_footprint = float(max(xy_span_raw[0], xy_span_raw[1])) >= 0.20
    if is_resting and table_z_m is not None:
        # Pure geometric tabletop contact snap (zero task/container flags):
        # Wide tabletop-resting objects (>= 20 cm footprint, e.g. trays/appliances whose
        # visible inner floor sits ~10-14 mm above tabletop) snap within 16 mm, while
        # smaller items (< 20 cm, which may rest on a 12 mm elevated floor) snap only within 8 mm.
        snap_tol = 0.016 if wide_resting_footprint else 0.008
        if z_lo_raw <= float(table_z_m) + snap_tol:
            z_lo = float(table_z_m)
        else:
            z_lo = z_lo_raw
    else:
        z_lo = z_lo_raw

    # Trim bottom 4 mm tabletop skirt before measuring XY footprint so 1-2 px SAM mask spillover
    # onto the tabletop right beside the object's base never inflates width/depth!
    body_pts = pts_clean
    if is_resting and (z_hi - z_lo) >= 0.020:
        m_body = pts_clean[:, 2] >= (z_lo + 0.004)
        if int(m_body.sum()) >= 30:
            body_pts = pts_clean[m_body]

    lo_xy = np.percentile(body_pts[:, :2], 0.5, axis=0)
    hi_xy = np.percentile(body_pts[:, :2], 99.5, axis=0)

    if z_hi <= z_lo + 0.004:
        z_hi = z_lo + 0.010

    lo = np.array([float(lo_xy[0]), float(lo_xy[1]), float(z_lo)], dtype=np.float64)
    hi = np.array([float(hi_xy[0]), float(hi_xy[1]), float(z_hi)], dtype=np.float64)
    center_w = 0.5 * (lo + hi)
    half_extents_w = 0.5 * (hi - lo)

    # Compute mean horizontal direction from object toward observing oblique cameras
    # (zero rig hardcoding: automatically adapts to one-sided vs 360-deg camera rigs).
    ob_dirs: list[np.ndarray] = []
    for cid in used_cids:
        v = views[cid]
        dv = v.cam_center_w - center_w
        h_dist = math.hypot(float(dv[0]), float(dv[1]))
        if h_dist > 0.25 * abs(float(dv[2])) and h_dist > 1e-4:
            ob_dirs.append(np.array([float(dv[0]) / h_dist, float(dv[1]) / h_dist], dtype=np.float64))
    u_front_xy = np.mean(ob_dirs, axis=0) if ob_dirs else None

    # Step 4: Task-agnostic 3D orientation (`yaw_deg`, `tilt_deg`, `root_quat_wxyz`)
    quat_wxyz, yaw_deg, tilt_deg, pose_ev = estimate_orientation_from_voxels(
        body_pts,
        upright_axis=upright_axis,
        is_resting_on_table=is_resting,
        ref_half_extents=ref_half_extents,
        is_rgbd=True,
        u_front_xy=u_front_xy,
        return_evidence=True,
    )

    scores = [selected[cid].score for cid in used_cids if cid in selected]
    mean_score = float(np.mean(scores)) if scores else 0.0
    return {
        "center_w": center_w.tolist(),
        "half_extents_w": half_extents_w.tolist(),
        "root_pos_w": center_w.tolist(),
        "root_quat_wxyz": quat_wxyz,
        "yaw_deg": round(yaw_deg, 2),
        "tilt_deg": round(tilt_deg, 2),
        "tilt_known": bool(pose_ev.get("tilt_known", False)),
        "pose_evidence": str(pose_ev.get("pose_evidence", "")),
        "front_z_min_m": round(front_z_min, 5),
        "back_z_max_m": round(z_hi, 5),
        "silhouette_rms_px": None,
        "num_voxels": int(body_pts.shape[0]),
        "views_used": used_cids,
        "mean_sam_score": round(mean_score, 4),
        "source": "sam3_rgbd",
    }


def _dilate_mask_box(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast pure-NumPy 2D separable box dilation via cumulative sums."""
    if radius <= 0:
        return mask.copy()
    m = mask.astype(np.int32)
    h, w = m.shape
    r = int(radius)
    # Horizontal pass
    pad_x = np.pad(m, ((0, 0), (r, r)), mode="constant", constant_values=0)
    cs_x = np.pad(np.cumsum(pad_x, axis=1), ((0, 0), (1, 0)), mode="constant", constant_values=0)
    hx = (cs_x[:, 2 * r + 1 :] - cs_x[:, :w]) > 0
    # Vertical pass
    pad_y = np.pad(hx.astype(np.int32), ((r, r), (0, 0)), mode="constant", constant_values=0)
    cs_y = np.pad(np.cumsum(pad_y, axis=0), ((1, 0), (0, 0)), mode="constant", constant_values=0)
    out = (cs_y[2 * r + 1 :, :] - cs_y[:h, :]) > 0
    return out


def estimate_table_z_from_rgbd_rings(
    selected_by_obj: dict[str, dict[str, MaskCandidate]],
    views: dict[str, CameraView],
    depths_m: dict[str, np.ndarray],
    z_ref_m: float,
    *,
    inner_pad_px: int = 4,
    outer_pad_px: int = 14,
) -> float | None:
    """Estimate exact physical tabletop Z (sub-millimeter) from RGB-D rings around resting objects.

    Directly samples the flat supporting surface immediately surrounding resting objects'
    masks (excluding all object masks) so `table_z_m` has zero +5 mm upward wall-pixel bias.
    """
    cam_order = ["cam_overhead"] + [c for c in sorted(views.keys()) if c != "cam_overhead"]
    ring_zs: list[np.ndarray] = []
    for cid in cam_order:
        if cid not in views or cid not in depths_m:
            continue
        v = views[cid]
        d = depths_m[cid]
        union_obj = np.zeros(d.shape, dtype=np.bool_)
        any_obj = False
        for sel in selected_by_obj.values():
            cand = sel.get(cid)
            if cand is not None and cand.mask.shape == d.shape:
                union_obj |= cand.mask
                any_obj = True
        if not any_obj:
            continue
        outer = _dilate_mask_box(union_obj, outer_pad_px)
        inner = _dilate_mask_box(union_obj, inner_pad_px)
        ring = outer & (~inner) & np.isfinite(d) & (d > 0.08) & (d < 4.0)
        ys, xs = np.nonzero(ring)
        if xs.size < 30:
            continue
        if xs.size > 4000:
            idx = np.linspace(0, xs.size - 1, 4000, dtype=np.int64)
            ys, xs = ys[idx], xs[idx]
        depths = d[ys, xs]
        fx, fy = float(v.intrinsic[0, 0]), float(v.intrinsic[1, 1])
        cx, cy = float(v.intrinsic[0, 2]), float(v.intrinsic[1, 2])
        xc = (xs.astype(np.float64) - cx) * depths / fx
        yc = (ys.astype(np.float64) - cy) * depths / fy
        pts_c = np.column_stack((xc, yc, depths))
        zs = pts_c @ v.R[:, 2] + float(v.cam_center_w[2])
        # Keep only pixels near the supporting plane (excludes distant floor & elevated rims)
        in_plane = zs[(zs >= float(z_ref_m) - 0.030) & (zs <= float(z_ref_m) + 0.008)]
        if in_plane.size >= 30:
            ring_zs.append(in_plane)
            if cid == "cam_overhead" and in_plane.size >= 100:
                break
    if not ring_zs:
        return None
    all_z = np.concatenate(ring_zs, axis=0)
    return float(np.median(all_z))
