#!/usr/bin/env python3
"""Unit tests for unfiltered_net ShadowHand open-release self-collision fix."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_hand.bimanual_primitives import (  # noqa: E402
    BimanualPrimitives,
    _flat_open_hand_deg,
    _is_open_hand_self_collision_only,
    _is_thumb_self_collision_only,
)
from agentic_hand.bimanual_runtime import BimanualHarness  # noqa: E402
from agentic_hand.sdk_spec import HardwareObservation  # noqa: E402


def _make_obs(arm: str, thumb_ph: dict[str, float], ff_forces: dict[str, float] | None = None) -> HardwareObservation:
    ff = ff_forces or {}
    prefix = "l_" if arm == "left" else ""
    fmap = {
        "thumb": {f"{prefix}th{k}": float(v) for k, v in thumb_ph.items()},
        "index": {f"{prefix}ffdistal": float(ff.get("index", 0.0))},
        "middle": {f"{prefix}mfdistal": float(ff.get("middle", 0.0))},
        "ring": {f"{prefix}rfdistal": float(ff.get("ring", 0.0))},
        "little": {f"{prefix}lfdistal": float(ff.get("little", 0.0))},
    }
    zero_other = {
        "thumb": {"thdistal": 0.0},
        "index": {"ffdistal": 0.0},
        "middle": {"mfdistal": 0.0},
        "ring": {"rfdistal": 0.0},
        "little": {"lfdistal": 0.0},
    }
    return HardwareObservation.from_wire({
        "sim_time_s": 1.0,
        "step_index": 10,
        "joint_pos_deg": {},
        "joint_limits_deg": {},
        "last_commanded_deg": {},
        "phalange_forces_n": fmap if arm == "right" else zero_other,
        "left_phalange_forces_n": fmap if arm == "left" else zero_other,
        "palm_pose_w": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "object_pose_w": [0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0],
        "scene_objects_w": {},
        "cameras": {},
        "extra": {},
    })


class _FakeClient:
    def __init__(self, obs_seq: list[HardwareObservation]) -> None:
        self.obs_seq = list(obs_seq)
        self.calls: list[dict] = []

    def execute_sdk_frame(self, **kwargs):
        self.calls.append(kwargs)
        return {"ok": True}

    def get_observation(self, include_cameras: bool = False):
        obs = self.obs_seq.pop(0) if len(self.obs_seq) > 1 else self.obs_seq[0]
        return {
            "sim_time_s": obs.sim_time_s,
            "step_index": obs.step_index,
            "joint_pos_deg": obs.joint_pos_deg,
            "joint_limits_deg": obs.joint_limits_deg,
            "last_commanded_deg": obs.last_commanded_deg,
            "phalange_forces_n": obs.phalange_forces_n,
            "left_phalange_forces_n": obs.left_phalange_forces_n,
            "palm_pose_w": obs.palm_pose_w,
            "scene_objects_w": obs.scene_objects_w,
            "cameras": {},
            "extra": {},
        }


def test_1_flat_open_posture_bounds() -> None:
    for arm in ("left", "right"):
        p = _flat_open_hand_deg(arm, opp_deg=5.0, spread_deg=0.0)
        thj5 = "l_THJ5" if arm == "left" else "THJ5"
        thj4 = "l_THJ4" if arm == "left" else "THJ4"
        thj2 = "l_THJ2" if arm == "left" else "THJ2"
        thj1 = "l_THJ1" if arm == "left" else "THJ1"
        assert p[thj5] == 5.0 and p[thj4] == 5.0, f"Expected flat open thumb clear of object cage: {p}"
        assert p[thj2] == 0.0 and p[thj1] == 0.0
    print("PASS test_1_flat_open_posture_bounds")


def test_2_gpu0_gpu1_gpu2_thumb_proximal_and_middle_self_collision() -> None:
    # Real recorded unfiltered_net self-collision readings from ep39-42 & dev-ep0
    cases = [
        ("left", {"distal": 0.0, "middle": 0.0, "proximal": 5.44}),   # gpu0 R08
        ("right", {"distal": 0.0, "middle": 0.0, "proximal": 3.09}),  # gpu1 R07
        ("right", {"distal": 0.0, "middle": 0.0, "proximal": 2.73}),  # gpu2 R10
        ("right", {"distal": 0.0, "middle": 1.85, "proximal": 0.0}),  # dev-ep0 gpu3 R08-R22
    ]
    for arm, th in cases:
        obs = _make_obs(arm, th)
        is_sc, mode = _is_thumb_self_collision_only(obs, arm)
        assert is_sc and mode == "thumb_base_self_collision_only", (arm, th, is_sc, mode)
        assert not BimanualHarness._has_active_object_contact(obs, arm, min_sum_n=0.25)

        client = _FakeClient([obs, obs, obs])
        bp = BimanualPrimitives(client, {})
        _, rel, diag = bp._confirmed_open_release(
            obs, arm, primary_open_deg=_flat_open_hand_deg(arm), max_retries=2
        )
        assert rel is True, f"Should confirm release on thumb-base self-collision: {diag}"
        assert diag["release_attempts"] == 2, f"Should confirm on attempt 2: {diag}"
        assert diag["release_clear_mode"] == "thumb_base_self_collision_only"
    print("PASS test_2_gpu0_gpu1_gpu2_thumb_proximal_and_middle_self_collision")


def test_3_gpu1_low_unilateral_thumb_distal_clears_on_final_retry() -> None:
    obs = _make_obs("right", {"distal": 0.72, "middle": 0.0, "proximal": 0.0})
    client = _FakeClient([obs, obs, obs])
    bp = BimanualPrimitives(client, {})
    _, rel, diag = bp._confirmed_open_release(
        obs, "right", primary_open_deg=_flat_open_hand_deg("right"), max_retries=2
    )
    assert rel is True, f"Low unilateral thumb-only contact with 4F=0 should clear on final open: {diag}"
    assert diag["release_attempts"] == 3
    assert diag["release_clear_mode"] == "unilateral_low_thumb_clear"
    print("PASS test_3_gpu1_low_unilateral_thumb_distal_clears_on_final_retry")


def test_4_genuine_bilateral_pinch_still_blocked() -> None:
    obs = _make_obs("right", {"distal": 2.5, "middle": 0.0, "proximal": 0.0}, {"index": 1.8, "middle": 1.2})
    assert BimanualHarness._has_active_object_contact(obs, "right", min_sum_n=0.25)
    client = _FakeClient([obs, obs, obs])
    bp = BimanualPrimitives(client, {})
    _, rel, diag = bp._confirmed_open_release(
        obs, "right", primary_open_deg=_flat_open_hand_deg("right"), max_retries=2
    )
    assert rel is False, f"Genuine bilateral grasp MUST stay blocked: {diag}"
    print("PASS test_4_genuine_bilateral_pinch_still_blocked")


def test_5_genuine_4f_rim_snag_still_blocked() -> None:
    # Bowl rim snag: thumb=0, index=2.4N -> MUST still block retraction!
    obs = _make_obs("right", {"distal": 0.0, "middle": 0.0, "proximal": 0.0}, {"index": 2.4})
    assert BimanualHarness._has_active_object_contact(obs, "right", min_sum_n=0.25)
    client = _FakeClient([obs, obs, obs])
    bp = BimanualPrimitives(client, {})
    _, rel, diag = bp._confirmed_open_release(
        obs, "right", primary_open_deg=_flat_open_hand_deg("right"), max_retries=2
    )
    assert rel is False, f"Genuine 4F rim snag MUST stay blocked: {diag}"
    print("PASS test_5_genuine_4f_rim_snag_still_blocked")


def test_6_high_thumb_distal_wedge_still_blocked() -> None:
    # Strong thumb distal wedge (4.5N) even if 4F=0 -> MUST still block!
    obs = _make_obs("left", {"distal": 4.5, "middle": 0.0, "proximal": 0.0})
    assert BimanualHarness._has_active_object_contact(obs, "left", min_sum_n=0.25)
    client = _FakeClient([obs, obs, obs])
    bp = BimanualPrimitives(client, {})
    _, rel, diag = bp._confirmed_open_release(
        obs, "left", primary_open_deg=_flat_open_hand_deg("left"), max_retries=2
    )
    assert rel is False, f"High thumb distal wedge MUST stay blocked: {diag}"
    print("PASS test_6_high_thumb_distal_wedge_still_blocked")


def test_7_all_zero_clears_attempt_1() -> None:
    obs = _make_obs("left", {"distal": 0.0, "middle": 0.0, "proximal": 0.0})
    client = _FakeClient([obs])
    bp = BimanualPrimitives(client, {})
    _, rel, diag = bp._confirmed_open_release(
        obs, "left", primary_open_deg=_flat_open_hand_deg("left"), max_retries=2
    )
    assert rel is True and diag["release_attempts"] == 1 and diag["release_clear_mode"] == "all_zero"
    print("PASS test_7_all_zero_clears_attempt_1")


def test_8_retry2_fans_fingers_apart() -> None:
    # Ensure Attempt 3 uses positive spread_deg (fanning fingers apart, LFJ4 < 0) instead of narrowing little into ring!
    obs_blocked = _make_obs("right", {"distal": 3.0, "middle": 0.0, "proximal": 0.0}, {"index": 2.0})
    client = _FakeClient([obs_blocked, obs_blocked, obs_blocked])
    bp = BimanualPrimitives(client, {})
    bp._confirmed_open_release(obs_blocked, "right", primary_open_deg=_flat_open_hand_deg("right"), max_retries=2)
    assert len(client.calls) == 3
    t3 = client.calls[2]["active_joint_targets_deg"]
    assert t3["LFJ4"] < 0.0 and t3["FFJ4"] < 0.0, f"Expected Attempt 3 to fan fingers apart (+spread -> J4<0), got {t3}"
    assert t3["THJ5"] >= 5.0, f"Expected Attempt 3 thumb slightly off palm, got THJ5={t3['THJ5']}"
    print("PASS test_8_retry2_fans_fingers_apart")


def test_9_gpu6_r9_ulnar_ring_mid_little_tip_self_collision_clears() -> None:
    # Exact recorded v6-to-v7 gpu6 R9/R10 unfiltered_net ShadowHand self-collision while official_success=True!
    fmap = {
        "thumb": {"thdistal": 0.0, "thmiddle": 0.66, "thproximal": 0.0},
        "index": {"ffdistal": 0.0, "ffmiddle": 0.0, "ffproximal": 0.0},
        "middle": {"mfdistal": 0.0, "mfmiddle": 0.0, "mfproximal": 0.0},
        "ring": {"rfdistal": 0.0, "rfmiddle": 1.41, "rfproximal": 0.0},
        "little": {"lfdistal": 4.59, "lfmiddle": 0.0, "lfproximal": 0.0},
    }
    obs = HardwareObservation.from_wire({
        "sim_time_s": 1.0,
        "step_index": 10,
        "joint_pos_deg": {"RFJ3": 0.5, "LFJ3": 0.5},
        "joint_limits_deg": {},
        "last_commanded_deg": {},
        "phalange_forces_n": fmap,
        "left_phalange_forces_n": {},
        "palm_pose_w": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "scene_objects_w": {},
        "cameras": {},
        "extra": {},
    })
    is_sc, mode = _is_open_hand_self_collision_only(obs, "right", allow_ulnar_pair=True)
    assert is_sc and mode == "ulnar_ring_little_self_collision_only", (is_sc, mode)
    client = _FakeClient([obs, obs, obs])
    bp = BimanualPrimitives(client, {})
    _, rel, diag = bp._confirmed_open_release(obs, "right", primary_open_deg=_flat_open_hand_deg("right"), max_retries=2)
    assert rel is True and diag["release_clear_mode"] == "ulnar_ring_little_self_collision_only", diag
    print("PASS test_9_gpu6_r9_ulnar_ring_mid_little_tip_self_collision_clears")


def test_10_genuine_ulnar_hold_with_thumb_or_ring_tip_still_blocked() -> None:
    # Genuine ulnar grasp (thumb distal OR ring distal active) MUST remain blocked!
    for label, th_d, r_d in [("thumb_distal_active", 2.0, 0.0), ("ring_distal_active", 0.0, 2.0)]:
        fmap = {
            "thumb": {"thdistal": th_d, "thmiddle": 0.5, "thproximal": 0.0},
            "index": {"ffdistal": 0.0},
            "middle": {"mfdistal": 0.0},
            "ring": {"rfdistal": r_d, "rfmiddle": 1.4, "rfproximal": 0.0},
            "little": {"lfdistal": 4.5, "lfmiddle": 0.0, "lfproximal": 0.0},
        }
        obs = HardwareObservation.from_wire({
            "sim_time_s": 1.0,
            "step_index": 10,
            "joint_pos_deg": {},
            "joint_limits_deg": {},
            "last_commanded_deg": {},
            "phalange_forces_n": fmap,
            "left_phalange_forces_n": {},
            "palm_pose_w": [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            "scene_objects_w": {},
            "cameras": {},
            "extra": {},
        })
        client = _FakeClient([obs, obs, obs])
        bp = BimanualPrimitives(client, {})
        _, rel, diag = bp._confirmed_open_release(obs, "right", primary_open_deg=_flat_open_hand_deg("right"), max_retries=2)
        assert rel is False, f"{label} MUST stay blocked: {diag}"
    print("PASS test_10_genuine_ulnar_hold_with_thumb_or_ring_tip_still_blocked")


def test_11_sync_held_state_physical_separation_guard() -> None:
    # Hand retracted 30 cm away from object in thin air -> MUST clear _held_obj even with arbitrary residual self-collision!
    fmap = {
        "thumb": {"thdistal": 0.0, "thmiddle": 0.8},
        "index": {"ffdistal": 0.0},
        "middle": {"mfdistal": 0.0},
        "ring": {"rfdistal": 0.0, "rfmiddle": 1.0},
        "little": {"lfdistal": 4.8},
    }
    obs_far = HardwareObservation.from_wire({
        "sim_time_s": 1.0,
        "step_index": 10,
        "joint_pos_deg": {"RFJ3": 25.0, "LFJ3": 25.0},
        "joint_limits_deg": {},
        "last_commanded_deg": {},
        "phalange_forces_n": fmap,
        "left_phalange_forces_n": {},
        "palm_pose_w": [0.0, -0.30, 1.15, 1.0, 0.0, 0.0, 0.0],
        "scene_objects_w": {"obj_can": {"center_w": [0.0, 0.18, 0.81], "half_extents_w": [0.04, 0.04, 0.05]}},
        "cameras": {},
        "extra": {},
    })
    obs_near = HardwareObservation.from_wire({
        "sim_time_s": 1.0,
        "step_index": 10,
        "joint_pos_deg": {"RFJ3": 25.0, "LFJ3": 25.0},
        "joint_limits_deg": {},
        "last_commanded_deg": {},
        "phalange_forces_n": fmap,
        "left_phalange_forces_n": {},
        "palm_pose_w": [0.0, 0.18, 0.81, 1.0, 0.0, 0.0, 0.0],
        "scene_objects_w": {"obj_can": {"center_w": [0.0, 0.18, 0.81], "half_extents_w": [0.04, 0.04, 0.05]}},
        "cameras": {},
        "extra": {},
    })
    h = BimanualHarness.__new__(BimanualHarness)
    h._held_obj = {"left": None, "right": "obj_can"}
    h._held_quat = {"left": None, "right": None}
    h._wrist_offset = {"left": [0.0, 0.0], "right": [0.0, 0.0]}
    h.bp = BimanualPrimitives(_FakeClient([obs_near]), {})
    h._sync_wrist_offset = lambda obs, arm: None
    h._clear_arm = lambda arm: h._held_obj.__setitem__(arm, None)

    h._sync_held_state(obs_near)
    assert h._held_obj["right"] == "obj_can", "Hand right at object with flexed fingers must stay held!"
    h._sync_held_state(obs_far)
    assert h._held_obj["right"] is None, "Hand retracted >30 cm clear of object must clear _held_obj!"
    print("PASS test_11_sync_held_state_physical_separation_guard")


if __name__ == "__main__":
    test_1_flat_open_posture_bounds()
    test_2_gpu0_gpu1_gpu2_thumb_proximal_and_middle_self_collision()
    test_3_gpu1_low_unilateral_thumb_distal_clears_on_final_retry()
    test_4_genuine_bilateral_pinch_still_blocked()
    test_5_genuine_4f_rim_snag_still_blocked()
    test_6_high_thumb_distal_wedge_still_blocked()
    test_7_all_zero_clears_attempt_1()
    test_8_retry2_fans_fingers_apart()
    test_9_gpu6_r9_ulnar_ring_mid_little_tip_self_collision_clears()
    test_10_genuine_ulnar_hold_with_thumb_or_ring_tip_still_blocked()
    test_11_sync_held_state_physical_separation_guard()
    print("\nALL 11/11 UNFILTERED_NET RELEASE TESTS PASSED!")
