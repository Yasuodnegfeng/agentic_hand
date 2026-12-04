"""CPU-only mock backend for dry-running the whole agentic pipeline.

- ``MockHardwareClient``: a toy kinematic hand (cartesian arm, sphere object)
  exposing the exact same RPC surface as the Bench2Dex / real-robot endpoint.
- ``ScriptedMockVLM``: deterministic stand-in for GPT that fills the tool
  schemas with plausible values, so the plumbing can be tested without API keys.
Neither is used in real experiments.
"""

from __future__ import annotations

import math
import random
import re
import shutil
import subprocess
from typing import Any

from .kinematics import quat_to_rotmat, rotmat_to_quat
from .sdk_spec import (
    CONTACT_PHALANGES,
    FOUR_FINGER_JOINTS,
    FOUR_FINGER_NAMES,
    RIGHT_ARM_WRIST_JOINTS,
    RIGHT_HAND_ACTIVE_JOINTS,
    SHADOW_RIGHT_JOINT_SPECS,
    THUMB_JOINTS,
)

DEG_TO_M = 0.004  # mock arm: 1 deg of joint i moves the palm 4 mm along axis i


class MockHardwareClient:
    def __init__(self) -> None:
        self.q: dict[str, float] = {}
        self.cmd: dict[str, float] = {}
        self.obj = [0.0, 0.10, 0.783]
        self.radius = 0.033
        self.base = [0.0, -0.05, 1.00]
        self.step_index = 0
        self.t = 0.0
        self.lifted_with_grip = 0.0
        self._record_video = False
        self._rgb_frames: list[bytes] = []
        self._hud: dict[str, Any] = {}

    def reset_episode(self, *, seed: int = 0, jitter_cm: float = 0.0, record_video: bool = True) -> dict[str, Any]:
        rng = random.Random(seed)
        off = [rng.uniform(-jitter_cm, jitter_cm) / 100.0 for _ in range(2)]
        self.obj = [0.0 + off[0], 0.10 + off[1], 0.783]
        self.obj_z0 = self.obj[2]
        self.q = {j: 0.0 for j in RIGHT_HAND_ACTIVE_JOINTS}
        self.cmd = dict(self.q)
        self.step_index, self.t = 0, 0.0
        self._record_video = bool(record_video)
        self._rgb_frames = []
        self._hud = {"round_idx": 0, "stage": "reset"}
        if self._record_video:
            self._append_mock_frame(0.0)
        return {"ok": True, "object_xy_offset_m": off}

    def set_video_hud(self, **kwargs: Any) -> dict[str, Any]:
        self._hud = dict(kwargs)
        return {"ok": True}

    def _append_mock_frame(self, lift_m: float) -> None:
        w, h = 320, 160
        buf = bytearray([26, 30, 38] * (w * h))
        forces = self._finger_forces()
        colors = [(235, 64, 52), (46, 204, 113), (52, 152, 219), (155, 89, 182), (243, 156, 18)]
        for idx, (f, col) in enumerate(zip(["thumb", *FOUR_FINGER_NAMES], colors)):
            cx = 40 + idx * 60
            cy = int(110 - min(60.0, lift_m * 400.0))
            active = forces.get(f, 0.0) > 0
            for dy in range(-10, 11):
                for dx in range(-10, 11):
                    d2 = dx * dx + dy * dy
                    if (active and d2 <= 100) or (not active and 64 <= d2 <= 100):
                        p = ((cy + dy) * w + (cx + dx)) * 3
                        buf[p : p + 3] = bytes(col)
        self._rgb_frames.append(bytes(buf))

    def export_episode_video(self) -> dict[str, Any]:
        ffmpeg = shutil.which("ffmpeg") or "/usr/bin/ffmpeg"
        if not self._rgb_frames or not ffmpeg:
            return {"mp4_bytes": b""}
        cmd = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "320x160", "-r", "10", "-i", "pipe:0",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "frag_keyframe+empty_moov",
            "-f", "mp4", "pipe:1",
        ]
        proc = subprocess.run(cmd, input=b"".join(self._rgb_frames), capture_output=True, check=False)
        return {"mp4_bytes": proc.stdout if proc.returncode == 0 else b""}

    def evaluate_benchmark(self) -> dict[str, Any]:
        return {}

    def get_scene_identity(self) -> dict[str, Any]:
        return {"generalization_profile": "mock", "generalization_split": "seen", "eval_seed": 0, "mock": True}

    _MOCK_PALM_ROT = [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    _MOCK_PALM_QUAT = rotmat_to_quat(_MOCK_PALM_ROT)

    def _palm(self) -> list[float]:
        return [self.base[i] + DEG_TO_M * self.q[RIGHT_ARM_WRIST_JOINTS[i]] for i in range(3)]

    def _grasp_point(self) -> list[float]:
        p = self._palm()
        rot = quat_to_rotmat(self._MOCK_PALM_QUAT)
        off = [sum(rot[i][j] * v for j, v in enumerate((0.0, -0.04, 0.0))) for i in range(3)]
        return [p[i] + off[i] for i in range(3)]

    def _finger_forces(self) -> dict[str, float]:
        gp = self._grasp_point()
        near = math.dist(gp[:2], self.obj[:2]) < 0.03 and abs(gp[2] - (self.obj[2] + self.radius)) < 0.05
        out = {}
        for finger in ["thumb", *FOUR_FINGER_NAMES]:
            joints = THUMB_JOINTS if finger == "thumb" else FOUR_FINGER_JOINTS[finger][1:]
            flex = sum(max(0.0, self.q[j]) for j in joints)
            out[finger] = 0.25 if near and flex > 70.0 else 0.0
        return out

    def get_observation(
        self,
        include_cameras: bool = True,
        focus_point_w: list[float] | None = None,
    ) -> dict[str, Any]:
        _ = focus_point_w
        if include_cameras:
            self.step_index += 1
        forces = self._finger_forces()
        palm = self._palm()
        jac = [[0.0] * 8 for _ in range(6)]
        for i in range(3):
            jac[i][i] = DEG_TO_M * 180.0 / math.pi
        for i in range(3):
            jac[3 + i][3 + i] = 1.0
        return {
            "step_index": self.step_index,
            "sim_time_s": self.t,
            "joint_pos_deg": dict(self.q),
            "last_commanded_deg": dict(self.cmd),
            "joint_limits_deg": {
                j: [SHADOW_RIGHT_JOINT_SPECS[j].min_deg, SHADOW_RIGHT_JOINT_SPECS[j].max_deg]
                if j in SHADOW_RIGHT_JOINT_SPECS else [-180.0, 180.0]
                for j in RIGHT_HAND_ACTIVE_JOINTS
            },
            "phalange_forces_n": {
                f: {CONTACT_PHALANGES[f][0]: forces[f] * 0.7, CONTACT_PHALANGES[f][1]: forces[f] * 0.3,
                    CONTACT_PHALANGES[f][2]: 0.0}
                for f in CONTACT_PHALANGES
            },
            "palm_force_n": 0.0,
            "palm_pose_w": palm + list(self._MOCK_PALM_QUAT),
            "fingertip_pos_w": {f: [palm[0], palm[1] + 0.08, palm[2] - 0.05] for f in CONTACT_PHALANGES},
            "cameras": {},
            "detected_object_bbox_w": {"center_w": list(self.obj), "half_extents_w": [self.radius] * 3},
            "palm_jacobian": jac,
        }

    def execute_sdk_frame(self, *, active_joint_targets_deg, finger_max_force_n, duration_s, speed_level="slow",
                          check_lift_hold=False, hold_duration_s=5.0) -> dict[str, Any]:
        before_forces = self._finger_forces()
        before = {f for f, v in before_forces.items() if v > 0}
        was_gripping = "thumb" in before and len(before) >= 2
        old_gp = self._grasp_point()
        self.cmd.update({k: float(v) for k, v in active_joint_targets_deg.items()})
        self.q.update(self.cmd)
        new_gp = self._grasp_point()
        if was_gripping:
            for i in range(3):
                self.obj[i] += new_gp[i] - old_gp[i]
        self.t += duration_s
        forces = self._finger_forces()
        after = {f for f, v in forces.items() if v > 0}
        gripping = "thumb" in after and len(after) >= 2
        if not gripping:
            self.obj[2] = getattr(self, "obj_z0", 0.783)
        lift = max(0.0, self.obj[2] - getattr(self, "obj_z0", 0.783))
        if self._record_video:
            for _ in range(4):
                self._append_mock_frame(lift)
        success = bool(check_lift_hold and gripping and lift >= 0.10)
        new = sorted(after - before)
        return {
            "executed_steps": int(duration_s / 0.01),
            "duration_s": duration_s,
            "stop_reason": "held_success" if success else ("new_contact" if new and not check_lift_hold else "completed"),
            "newly_contacted_fingers": new,
            "force_capped_fingers": [],
            "finger_total_forces_n": forces,
            "task_success": success,
            "metrics_snapshot": {"lift_m": lift, "object_dropped": False},
        }

    def execute_tactile_grasp(
        self,
        *,
        thumb_opposition_deg: float = 42.0,
        finger_roles: dict[str, str] | None = None,
        contact_force_n: float = 0.3,
        clamp_force_n: float = 1.8,
        max_seek_s: float = 1.8,
        closure_s: float = 0.45,
    ) -> dict[str, Any]:
        roles = finger_roles or {f: "primary_oppose" for f in FOUR_FINGER_NAMES}
        targets: dict[str, float] = {"THJ5": thumb_opposition_deg, "THJ4": 55.0, "THJ2": 25.0, "THJ1": 45.0}
        for f in FOUR_FINGER_NAMES:
            r = roles.get(f, "primary_oppose")
            flex = 10.0 if r == "retract_avoid" else 55.0
            for j in FOUR_FINGER_JOINTS[f]:
                targets[j] = 0.0 if j.endswith("4") else flex
        return self.execute_sdk_frame(
            active_joint_targets_deg=targets,
            finger_max_force_n={"thumb": clamp_force_n, **{f: clamp_force_n for f in FOUR_FINGER_NAMES}},
            duration_s=closure_s,
            speed_level="slow",
            check_lift_hold=False,
        )

    def close(self) -> None:
        pass


class ScriptedMockVLM:
    """Deterministic fake VLM following a coarse approach->contact->closure->lift script."""

    def __init__(self) -> None:
        self.history: list[dict[str, Any]] = []

    def call_tool(self, *, agent_name, system_prompt, user_text, images_png, tool_schema) -> dict[str, Any]:
        n_contacts = int((re.search(r"有效接触手指数=(\d+)", user_text) or [0, 0])[1])
        thumb_contact = "[T thumb]" in user_text and "【已接触" in user_text.split("[T thumb]")[1].split("\n")[0]
        name = tool_schema["function"]["name"]
        self.history.append({"agent": agent_name})
        if name == "dispatch_hand_stage":
            rounds = len(re.findall(r"^#\d+", user_text, flags=re.M))
            if n_contacts >= 2 and thumb_contact and "force_closure" in user_text:
                stage, palm = "lift_and_hold", "lift_target"
            elif n_contacts >= 2 and thumb_contact:
                stage, palm = "force_closure", "stay"
            elif rounds == 0:
                stage, palm = "approach_pregrasp", "to_affordance_pregrasp"
            elif "to_affordance_grasp" not in user_text:
                stage, palm = "seek_contact", "to_affordance_grasp"
            else:
                stage, palm = "seek_contact", "stay"
            prim = "approach" if stage == "approach_pregrasp" else ("lift" if stage == "lift_and_hold" else "grasp")
            return {"reasoning": "mock", "task_skill": "tennis_ball_pick", "general_skill": "spherical_wrap",
                    "primitive_skill": prim, "stage": stage, "affordance_target": "top_center", "palm_action": palm,
                    "thumb_brief": stage, "fingers_brief": stage}
        flex = 20.0 if "【Planner 本轮派工】阶段=approach_pregrasp" in user_text else 50.0
        if "【Planner 本轮派工】阶段=force_closure" in user_text or "【Planner 本轮派工】阶段=lift_and_hold" in user_text:
            flex = 55.0
        if name == "set_thumb_sdk_command":
            return {"reasoning": "mock", "role": "pivot_oppose", "THJ5_deg": 30.0, "THJ4_deg": flex,
                    "THJ2_deg": min(flex, 25.0), "THJ1_deg": flex, "max_force_n": 0.6, "speed_level": "slow",
                    "message_to_fingers": "对掌食指中指"}
        targets = {f: {j: (0.0 if j.endswith("J4") else flex) for j in FOUR_FINGER_JOINTS[f]} for f in FOUR_FINGER_NAMES}
        return {"reasoning": "mock", "consensus": True, "counter_request_to_thumb": "",
                "roles": {"index": "primary_oppose", "middle": "primary_oppose", "ring": "cradle_support",
                          "little": "retract_avoid"},
                "joint_targets_deg": targets, "max_force_n": {f: 0.6 for f in FOUR_FINGER_NAMES},
                "speed_level": "slow"}
