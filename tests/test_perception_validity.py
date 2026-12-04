#!/usr/bin/env python3
"""Regression tests: SAM3 track observation validity (staleness/expiry) and pose-evidence (unknown tilt)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_hand.multiview_geometry import estimate_orientation_from_voxels  # noqa: E402
from agentic_hand.multiview_sam3_perception import SAM3PerceptionClient  # noqa: E402


class _FakeBase:
    def __init__(self) -> None:
        self.t = 0.0
        self.step = 0

    def get_observation(self, include_cameras: bool = True, focus_point_w=None):
        self.t += 10.0
        self.step += 1
        return {
            "sim_time_s": self.t,
            "step_index": self.step,
            "phalange_forces_n": {},
            "left_phalange_forces_n": {},
            "palm_pose_w": [0.55, 0.05, 1.10, 1.0, 0.0, 0.0, 0.0],
            "left_palm_pose_w": [-0.55, 0.05, 1.10, 1.0, 0.0, 0.0, 0.0],
            "scene_objects_w": {},
            "cameras": {},
        }

    def reset_episode(self, *a, **k):
        return {"ok": True}


def _client() -> SAM3PerceptionClient:
    cfg = {"tasks": {"t": {"object_id": "obj_can", "tracked_objects": ["obj_can"], "bimanual": True}}}
    return SAM3PerceptionClient(_FakeBase(), cfg=cfg, task_name="t")


def _det(x: float = 0.0, y: float = 0.2) -> dict:
    return {
        "scene_objects_w": {
            "obj_can": {
                "center_w": [x, y, 0.80], "half_extents_w": [0.04, 0.04, 0.06], "root_quat_wxyz": [1, 0, 0, 0],
                "tilt_deg": 0.0, "tilt_known": True, "views_used": ["a", "b"], "num_voxels": 400, "source": "sam3_rgbd",
            }
        },
        "ok": True,
    }


def test_1_lost_target_becomes_stale_then_expired() -> None:
    c = _client()
    outs = iter([_det()] + [{"ok": True, "scene_objects_w": {}}] * 100)
    c._call_sam3_server = lambda payload, fk: next(outs)  # type: ignore[assignment]
    first = c.get_observation(include_cameras=True)["scene_objects_w"]["obj_can"]
    assert first["track_state"] == "measured" and first["visible_last_sam3"] is True
    second = c.get_observation(include_cameras=True)["scene_objects_w"]["obj_can"]
    assert second["track_state"] == "stale_hold" and second["source"] == "stale_hold", second
    assert second["last_measured_source"] == "sam3_rgbd" and second["requires_reobserve"] is True
    last = None
    for _ in range(99):
        last = c.get_observation(include_cameras=True)["scene_objects_w"]["obj_can"]
    assert last is not None and last["track_state"] == "expired" and last["source"] == "expired_hold", last
    assert last["consecutive_misses"] >= 100 and last["obs_age_s"] >= 990.0, last
    print("PASS test_1_lost_target_becomes_stale_then_expired")


def test_2_sam3_failures_age_tracks_and_redetection_restores() -> None:
    c = _client()
    outs = iter([_det(), None, None, None, _det()])
    c._call_sam3_server = lambda payload, fk: next(outs)  # type: ignore[assignment]
    c.get_observation(include_cameras=True)
    for _ in range(3):
        o = c.get_observation(include_cameras=True)["scene_objects_w"]["obj_can"]
    assert o["track_state"] == "expired", o
    o = c.get_observation(include_cameras=True)["scene_objects_w"]["obj_can"]
    assert o["track_state"] == "measured" and o["source"] == "sam3_rgbd" and o["consecutive_misses"] == 0, o
    print("PASS test_2_sam3_failures_age_tracks_and_redetection_restores")


def _cylinder(radius: float, length: float, axis: str, n: int = 4000, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    th = rng.uniform(0, 2 * np.pi, n)
    t = rng.uniform(-length / 2, length / 2, n)
    a, b = radius * np.cos(th), radius * np.sin(th)
    if axis == "x":
        return np.stack([t, a, b + radius], axis=1)
    return np.stack([a, b, t + length / 2], axis=1)


def test_3_unsupported_pose_reports_unknown_not_confident_zero() -> None:
    # Auditor case: an initially LYING cylinder with no self-observed reference extents.
    pts = _cylinder(0.03, 0.06, "x")
    _, _, tilt, ev = estimate_orientation_from_voxels(pts, is_resting_on_table=True, ref_half_extents=None, is_rgbd=True, return_evidence=True)
    assert ev["tilt_known"] is False or tilt >= 30.0, (tilt, ev)
    # Too few points -> unknown
    _, _, _, ev2 = estimate_orientation_from_voxels(pts[:5], return_evidence=True)
    assert ev2["tilt_known"] is False and "insufficient" in ev2["pose_evidence"]
    # Held squat box (not resting) whose topple cannot be detected -> unknown
    box = np.random.default_rng(1).uniform([-0.04, -0.04, 0.0], [0.04, 0.04, 0.05], size=(3000, 3))
    _, _, _, ev3 = estimate_orientation_from_voxels(
        box, is_resting_on_table=False, ref_half_extents=[0.04, 0.04, 0.025], is_rgbd=True, return_evidence=True
    )
    assert ev3["tilt_known"] is False, ev3
    # Legacy 3-tuple API unchanged
    assert len(estimate_orientation_from_voxels(pts)) == 3
    print("PASS test_3_unsupported_pose_reports_unknown_not_confident_zero")


if __name__ == "__main__":
    test_1_lost_target_becomes_stale_then_expired()
    test_2_sam3_failures_age_tracks_and_redetection_restores()
    test_3_unsupported_pose_reports_unknown_not_confident_zero()
    print("\nALL 3/3 PERCEPTION VALIDITY TESTS PASSED!")
