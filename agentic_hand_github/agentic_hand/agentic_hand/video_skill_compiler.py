"""Anatomically Factorized Video-to-Role-Skills & Physical Rubric Compiler (Cut 1).

Watches a single short demonstration video (human hand OR dexterous robot hand) and compiles:
  1. `planner_skill.md`     — PRIVATE to Planner Agent (macro stage topology, dual-arm sequencing, clearances)
  2. `thumb_skill.md`       — PRIVATE to Thumb Agent (embodiment-invariant thumb contact anchors, fulcrum & anti-tilt cues)
  3. `four_finger_skill.md` — PRIVATE to Four-Finger Agent (opposing 4-finger grouping, J4 spread, force balance & avoidance)
  4. `physical_rubric.json` — VeriCUA-style observable Hard/Soft phase verification checks (zero privileged oracle)
  5. `consistency_report.json` — Offline bilateral force-closure cross-check between Thumb and Four-Finger anchors

Design foundations:
  - Contact-Anchored Retargeting (arXiv:2609.24093): extracts object-surface contact anchors & opposing force structure
    rather than fragile raw joint angles so human smartphone demos transfer cleanly to a 20-DOF ShadowHand.
  - VeriCUA (arXiv:2610.26469): synthesizes observable multi-modal Hard/Soft rubrics distinguishing attested physical
    evidence from asserted claims, priming Cut 2's informationally isolated Physical Surrogate Verifier.
  - Strictly task-agnostic & dependency-free (uses stdlib + system `ffmpeg`/`ffprobe` + existing VLMClient).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .l1_contract import render_l1_contract
from .llm_client import VLMClient, format_usage_brief, summarize_usage
from .skill_manager import SkillManager


# ---------------------------------------------------------------------------
# 1. Video Probing & Annotated Storyboard Extraction (ffmpeg / ffprobe)
# ---------------------------------------------------------------------------

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _find_ttf_font() -> str | None:
    for path in _FONT_CANDIDATES:
        if Path(path).is_file():
            return path
    return None


@dataclass
class VideoStoryboardSet:
    source_path: str
    duration_s: float
    fps: float
    width: int
    height: int
    frame_timestamps_s: list[float]
    frame_paths: list[Path]
    storyboard_paths: list[Path]
    storyboard_pngs: list[bytes]
    tiles_per_sheet: tuple[int, int]

    def frame_index_guide(self) -> str:
        """Human-readable chronological index mapping each storyboard sheet to its tiles & timestamps."""
        cols, rows = self.tiles_per_sheet
        per_sheet = cols * rows
        lines = [
            f"Source demonstration duration: {self.duration_s:.1f}s ({len(self.frame_timestamps_s)} chronological keyframes "
            f"packed into {len(self.storyboard_pngs)} {cols}x{rows} storyboard image(s), read left-to-right, top-to-bottom):"
        ]
        for s_idx in range(len(self.storyboard_pngs)):
            start = s_idx * per_sheet
            end = min(len(self.frame_timestamps_s), start + per_sheet)
            slots = [
                f"F{i + 1:02d}@{self.frame_timestamps_s[i]:.1f}s"
                for i in range(start, end)
            ]
            lines.append(f"  - Storyboard {s_idx + 1}: " + ", ".join(slots))
        return "\n".join(lines)


def probe_video_metadata(video_path: Path) -> dict[str, Any]:
    """Query video duration, resolution, and frame rate using ffprobe."""
    if shutil.which("ffprobe") is None:
        raise RuntimeError("`ffprobe` is required for video skill compilation but was not found on PATH.")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "format=duration:stream=width,height,r_frame_rate",
        "-of",
        "json",
        str(video_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout or "{}")
    stream = (data.get("streams") or [{}])[0]
    fmt = data.get("format") or {}
    dur = float(fmt.get("duration") or 0.0)
    w = int(stream.get("width") or 0)
    h = int(stream.get("height") or 0)
    rate_s = str(stream.get("r_frame_rate") or "20/1")
    if "/" in rate_s:
        num, den = rate_s.split("/", 1)
        fps = float(num) / max(1.0, float(den))
    else:
        fps = float(rate_s or 20.0)
    if dur <= 0.0:
        raise RuntimeError(f"Could not determine positive duration for video: {video_path}")
    return {"duration_s": dur, "width": w, "height": h, "fps": round(fps, 3)}


def _extract_single_frame_png(
    video_path: Path,
    timestamp_s: float,
    out_png: Path,
    *,
    tile_width: int,
    label: str,
    font_path: str | None,
    crop_top_frac: float = 0.0,
    crop_bottom_frac: float = 0.0,
) -> None:
    """Extract one scaled, optionally cropped and timestamp-labeled PNG keyframe via ffmpeg."""
    filters: list[str] = []
    ct = max(0.0, min(0.4, float(crop_top_frac)))
    cb = max(0.0, min(0.4, float(crop_bottom_frac)))
    if ct > 0.0 or cb > 0.0:
        keep_h = max(0.2, 1.0 - ct - cb)
        filters.append(f"crop=iw:ih*{keep_h:.4f}:0:ih*{ct:.4f}")
    filters.append(f"scale='min({tile_width},iw)':-2")
    base_vf = ",".join(filters)
    if font_path:
        safe_label = label.replace(":", r"\:").replace("'", "")
        vf = (
            f"{base_vf},"
            f"drawbox=x=0:y=0:w=210:h=30:color=black@0.70:t=fill,"
            f"drawtext=fontfile={font_path}:text='{safe_label}':x=8:y=6:fontsize=18:fontcolor=white"
        )
    else:
        vf = base_vf
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{timestamp_s:.3f}",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-vf",
        vf,
        str(out_png),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_png.is_file():
        # Fallback without drawtext in case ffmpeg build lacks a font or drawtext fails
        cmd_fb = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{timestamp_s:.3f}",
            "-i",
            str(video_path),
            "-frames:v",
            "1",
            "-vf",
            base_vf,
            str(out_png),
        ]
        subprocess.run(cmd_fb, capture_output=True, text=True, check=True)


def _tile_frames_to_storyboard(
    frame_paths: list[Path],
    out_sheet: Path,
    *,
    cols: int = 2,
    rows: int = 2,
) -> None:
    """Tile up to `cols * rows` PNG frames into one clean contact-sheet PNG via ffmpeg."""
    if not frame_paths:
        raise ValueError("Cannot tile empty frame list.")
    if len(frame_paths) == 1:
        shutil.copy2(frame_paths[0], out_sheet)
        return
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for idx, fp in enumerate(frame_paths, 1):
            shutil.copy2(fp, td_p / f"slot_{idx:03d}.png")
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(td_p / "slot_%03d.png"),
            "-vf",
            f"tile={cols}x{rows}:padding=6:margin=6:color=black",
            "-frames:v",
            "1",
            str(out_sheet),
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)


def extract_video_storyboards(
    video_or_frames_path: str | Path,
    out_dir: str | Path,
    *,
    num_frames: int = 16,
    tile_cols: int = 2,
    tile_rows: int = 2,
    tile_width: int = 640,
    start_frac: float = 0.02,
    end_frac: float = 0.98,
    crop_top_frac: float = 0.0,
    crop_bottom_frac: float = 0.0,
) -> VideoStoryboardSet:
    """Extract chronological keyframes from a video file (or frame folder) and pack into storyboards."""
    src = Path(video_or_frames_path).expanduser().resolve()
    kf_dir = Path(out_dir) / "keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    font_path = _find_ttf_font()

    frame_paths: list[Path] = []
    timestamps_s: list[float] = []

    if src.is_dir():
        imgs = sorted(
            [p for p in src.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")]
        )
        if not imgs:
            raise FileNotFoundError(f"No PNG/JPG images found in directory: {src}")
        n = max(1, min(int(num_frames), len(imgs)))
        indices = [
            int(round(i * (len(imgs) - 1) / max(1, n - 1))) if n > 1 else 0
            for i in range(n)
        ]
        for idx, img_i in enumerate(indices, 1):
            dst = kf_dir / f"frame_{idx:02d}.png"
            shutil.copy2(imgs[img_i], dst)
            frame_paths.append(dst)
            timestamps_s.append(float(idx - 1))
        meta = {"duration_s": float(max(1, len(imgs) - 1)), "width": 0, "height": 0, "fps": 1.0}
    else:
        if not src.is_file():
            raise FileNotFoundError(f"Video file not found: {src}")
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("`ffmpeg` is required for video keyframe extraction but was not found on PATH.")
        meta = probe_video_metadata(src)
        dur = float(meta["duration_s"])
        n = max(2, int(num_frames))
        t_start = max(0.0, min(dur * 0.4, dur * float(start_frac)))
        t_end = max(t_start + 0.05, min(dur - 0.05, dur * float(end_frac)))
        for idx in range(n):
            frac = idx / max(1, n - 1)
            ts = t_start + frac * (t_end - t_start)
            out_png = kf_dir / f"frame_{idx + 1:02d}.png"
            label = f"F{idx + 1:02d} t={ts:05.1f}s"
            _extract_single_frame_png(
                src,
                ts,
                out_png,
                tile_width=tile_width,
                label=label,
                font_path=font_path,
                crop_top_frac=crop_top_frac,
                crop_bottom_frac=crop_bottom_frac,
            )
            frame_paths.append(out_png)
            timestamps_s.append(round(ts, 2))

    per_sheet = max(1, int(tile_cols) * int(tile_rows))
    storyboard_paths: list[Path] = []
    storyboard_pngs: list[bytes] = []
    n_sheets = math.ceil(len(frame_paths) / per_sheet)
    for s_idx in range(n_sheets):
        chunk = frame_paths[s_idx * per_sheet : (s_idx + 1) * per_sheet]
        sheet_path = kf_dir / f"storyboard_{s_idx + 1:02d}.png"
        if shutil.which("ffmpeg") is not None and len(chunk) > 1:
            _tile_frames_to_storyboard(chunk, sheet_path, cols=tile_cols, rows=tile_rows)
        else:
            shutil.copy2(chunk[0], sheet_path)
        storyboard_paths.append(sheet_path)
        storyboard_pngs.append(sheet_path.read_bytes())

    return VideoStoryboardSet(
        source_path=str(src),
        duration_s=float(meta["duration_s"]),
        fps=float(meta["fps"]),
        width=int(meta["width"]),
        height=int(meta["height"]),
        frame_timestamps_s=timestamps_s,
        frame_paths=frame_paths,
        storyboard_paths=storyboard_paths,
        storyboard_pngs=storyboard_pngs,
        tiles_per_sheet=(int(tile_cols), int(tile_rows)),
    )


# ---------------------------------------------------------------------------
# 2. Structured Tool Schemas & Prompts for the 4 Compilation Stages
# ---------------------------------------------------------------------------

UNIVERSAL_SDK_CONTRACT = render_l1_contract("planner", compact=False)


PLANNER_COMPILE_SYSTEM_PROMPT = f"""You are the Planner Video Analyst in a training-free 3-Agent Dexterous Manipulation system (Planner -> Thumb Agent <-> Four-Finger Agent -> L1 Primitives).

Your job is to watch a short demonstration video (which may show EITHER a human hand OR a dexterous robot hand) and compile:
1. A crisp, decisive, embodiment-agnostic **Planner Skill** covering ONLY macro task orchestration: ordered manipulation phases, minimal round-efficient universal action sequences, dual-arm sequencing, target objects, general manipulation skill choices, and spatial clearance/collision cues observed in the demonstration.
2. A **VeriCUA-style Observable Physical Verification Rubric** (`physical_rubric`): atomic `hard` and `soft` physical post-condition checks grounded strictly in OBSERVABLE modalities (`vision`, `3d_bbox`, `articulation_qpos`, `tactile`, `multi_modal`) — NEVER assuming hidden benchmark evaluator flags! Explicitly note `asserted_pitfall` (how a careless agent might falsely claim completion before attested physical evidence holds).

{UNIVERSAL_SDK_CONTRACT}

CRITICAL DISCIPLINE:
- Do NOT write finger-level joint angles or raw pixel coordinates; express all spatial placements relative to live observed object bounding boxes, spans, and tabletop heights.
- **CAMERA VIEWPOINT & ANATOMICAL LEFT/RIGHT HYGIENE**: First determine whether the camera is third-person FRONT-FACING (facing the demonstrator, where the demonstrator's anatomical LEFT arm appears on the viewer's RIGHT side of the image!) or egocentric/behind-the-shoulder. ALWAYS assign `arm="left"` / `arm="right"` in the demonstrator's own anatomical body frame (cross-checked against thumb orientation and the task instruction's arm assignment) — NEVER confuse viewer-left/right with anatomical left/right! Similarly, bind each visible object in the video to its exact `tracked_objects` ID from the task instruction.
- Keep `recommended_actions` strictly minimal and faithful to the SDK contract above (e.g., `["open_door"]` not `["open_door", "release_and_retract"]`; `["grasp_object", "place_object"]` for open-space/open-container pick-and-place, reserving `move_held` + `release_and_retract` strictly for constrained cavity insertion).
- **INDEPENDENT-OBJECT RUBRIC HYGIENE**: For multi-object placement into an open container/workspace where item transfer order is not mandated by the task instruction, write each item's `hard` support check independently (verifying that item's own support and that no already-placed item is disturbed), NEVER embedding an incidental demo-video sequence prerequisite like "the previously placed X must already be on the tray" into a `hard` check!"""

PLANNER_COMPILE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_planner_skill_and_rubric",
        "description": "Emit the video-compiled Planner macro skill specification and VeriCUA-style observable physical rubric.",
        "parameters": {
            "type": "object",
            "properties": {
                "embodiment_detected": {
                    "type": "string",
                    "enum": ["human_hand", "dexterous_robot_hand", "parallel_gripper", "mixed"],
                },
                "demo_summary": {
                    "type": "string",
                    "description": "2-3 sentence summary of what physically occurs in the demonstration video.",
                },
                "phases": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "phase_id": {"type": "string", "description": "Short ordered ID e.g. '01_open_appliance_door'."},
                            "frame_range": {"type": "string", "description": "Keyframe span e.g. 'F01-F03'."},
                            "goal": {"type": "string"},
                            "recommended_arm": {"type": "string", "enum": ["left", "right", "either", "both"]},
                            "target_object_id": {"type": "string", "description": "Best-matching tracked scene object ID (or 'none')."},
                            "target_container_id": {"type": "string", "description": "Destination container ID if placing into/onto one (or 'none')."},
                            "recommended_actions": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Ordered subset of the 8 universal verbs used in this phase.",
                            },
                            "recommended_affordance": {
                                "type": "string",
                                "enum": ["top_center", "near_rim", "near_right_rim", "door_panel", "none"],
                            },
                            "recommended_general_skill": {"type": "string"},
                            "preconditions": {"type": "string"},
                            "spatial_clearance_cues": {"type": "string"},
                            "common_failure_risks": {"type": "string"},
                        },
                        "required": [
                            "phase_id",
                            "frame_range",
                            "goal",
                            "recommended_arm",
                            "target_object_id",
                            "recommended_actions",
                            "recommended_affordance",
                            "recommended_general_skill",
                            "spatial_clearance_cues",
                            "common_failure_risks",
                        ],
                    },
                },
                "bimanual_coordination_rules": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Cross-arm ordering, obstruction avoidance, and retraction rules observed in the video.",
                },
                "physical_rubric": {
                    "type": "array",
                    "minItems": 1,
                    "description": "VeriCUA-style observable Hard/Soft verification checks grounded strictly in sensor/vision/3D-bbox/qpos evidence.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "check_id": {"type": "string"},
                            "phase_id": {"type": "string"},
                            "severity": {"type": "string", "enum": ["hard", "soft"]},
                            "observable_modality": {
                                "type": "string",
                                "enum": ["vision", "3d_bbox", "articulation_qpos", "tactile", "multi_modal"],
                            },
                            "attested_condition": {
                                "type": "string",
                                "description": "Concrete observable physical evidence required to attest this milestone.",
                            },
                            "asserted_pitfall": {
                                "type": "string",
                                "description": "Common false-completion trap if an agent trusts intent instead of attested evidence.",
                            },
                        },
                        "required": [
                            "check_id",
                            "phase_id",
                            "severity",
                            "observable_modality",
                            "attested_condition",
                            "asserted_pitfall",
                        ],
                    },
                },
            },
            "required": [
                "embodiment_detected",
                "demo_summary",
                "phases",
                "bimanual_coordination_rules",
                "physical_rubric",
            ],
        },
    },
}


THUMB_COMPILE_SYSTEM_PROMPT = """You are the Thumb Video Specialist in an anatomically factorized 3-Agent Dexterous Manipulation system (Planner -> Thumb Agent <-> Four-Finger Agent).

Watch the demonstration video EXCLUSIVELY through the anatomical lens of the **THUMB** (fulcrum, palmar opposition, approach depth, yaw alignment, and anti-tilt wrist support).

THEORETICAL PRINCIPLE (Contact-Anchored Cross-Embodiment Transfer):
- NEVER imitate raw human joint angles — human hands and 20-DOF ShadowHands have different kinematics and skin compliance.
- Instead, extract **object-surface CONTACT ANCHORS** and **opposing force geometry** that are embodiment-invariant:
  1. WHERE on the object surface the thumb pad anchors (e.g., outer curved rim wall, short-axis flat face, articulated door edge).
  2. WHAT mechanical role the thumb plays (`primary_oppose`, `firm_clamp`, `anchor_hold`, `release_open`, `retract_clear`).
  3. HOW thumb opposition (`thumb_opposition_deg` THJ5 in [0..58] deg; >= 30 deg required for active grasps, ~38-52 deg for true palmar opposition vs ~0-15 deg open-hand release/push), normal clamp force (`clamp_force_n` in [0.2..3.8] N; SDK Verify requires >= 1.2 N for active `grasp_object`, typically ~1.6-2.8 N depending on object mass/friction), grasp depth (`grasp_depth_cm` in [0.8..4.5] cm below top edge: ~1.8-2.6 cm for rims/low objects, ~2.4-3.6 cm for tall upright objects), wrist yaw/rim azimuth (`rim_angle_deg`), and wrist anti-tilt pitch/roll (`wrist_pitch_deg`, `wrist_roll_deg`) should adapt the observed human/demo thumb behavior to a 20-DOF ShadowHand.

VERICUA VISUAL-OCCLUSION EVIDENCE DISCIPLINE (CRITICAL — NEVER HALLUCINATE HIDDEN CONTACT!):
- Dexterous manipulation often suffers severe visual occlusion (thumb hidden behind an object, container wall, or palm).
- For EVERY phase anchor, honestly classify `visibility_status`:
  * `directly_observed`: thumb contact zone and posture are directly visible in the storyboard frames.
  * `partially_occluded`: approach/pre-shaping is visible, but final contact pad placement is partially blocked.
  * `occluded_inferred`: thumb contact surface is hidden from camera view; infer an explicit initial hypothesis ONLY from visible pre-contact hand pre-shaping + post-contact object stability/motion response, NEVER pretending you saw the hidden contact!
- Always specify `visual_evidence_cue` (what was literally seen) and `tactile_verification_target` (what exact 3-phalange private thumb tactile signal — distal/mid/prox load, opposition engagement, or slip — must attest or refine this entry during physical rollout).

Keep this skill STRICTLY PRIVATE to the Thumb Agent's control space — do NOT prescribe the four fingers' individual J4 spreads or per-finger roles.""" + "\n\n" + render_l1_contract("thumb", compact=False)

THUMB_COMPILE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_thumb_skill",
        "description": "Emit the Thumb Agent's private video-compiled contact-anchor skill with occlusion/evidence discipline.",
        "parameters": {
            "type": "object",
            "properties": {
                "thumb_observation_summary": {
                    "type": "string",
                    "description": "Concise summary of how the thumb behaves across the demonstration video.",
                },
                "phase_thumb_anchors": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "phase_id": {"type": "string"},
                            "target_object": {"type": "string"},
                            "visibility_status": {
                                "type": "string",
                                "enum": ["directly_observed", "partially_occluded", "occluded_inferred"],
                                "description": "Honest visibility grade of the thumb contact region in the video frames.",
                            },
                            "visual_evidence_cue": {
                                "type": "string",
                                "description": "What was literally visible in the frames (direct contact, pre-contact pre-shaping, and/or post-lift object response).",
                            },
                            "contact_surface_anchor": {
                                "type": "string",
                                "description": "Embodiment-invariant object surface where the thumb pad anchors (explicitly phrased as a hypothesis if occluded).",
                            },
                            "fulcrum_role": {
                                "type": "string",
                                "enum": ["primary_oppose", "firm_clamp", "anchor_hold", "release_open", "retract_clear"],
                            },
                            "opposition_strategy": {
                                "type": "string",
                                "description": "Thumb opposition (THJ5) and thumb clamp force band suited to this contact.",
                            },
                            "approach_and_depth_cue": {
                                "type": "string",
                                "description": "Relative grasp depth, radial/lateral alignment, and yaw/rim-angle orientation cue.",
                            },
                            "anti_tilt_and_wrist_cue": {
                                "type": "string",
                                "description": "How thumb fulcrum + wrist pitch/roll counteract gravity droop or roll during lift/transport.",
                            },
                            "cross_embodiment_adaptation": {
                                "type": "string",
                                "description": "How to adapt soft human/demo thumb mechanics to ShadowHand fingertips.",
                            },
                            "tactile_verification_target": {
                                "type": "string",
                                "description": "Concrete 3-phalange private thumb tactile check needed to attest/refine this anchor during physical rollout.",
                            },
                            "failure_modes_to_avoid": {"type": "string"},
                        },
                        "required": [
                            "phase_id",
                            "target_object",
                            "visibility_status",
                            "visual_evidence_cue",
                            "contact_surface_anchor",
                            "fulcrum_role",
                            "opposition_strategy",
                            "approach_and_depth_cue",
                            "anti_tilt_and_wrist_cue",
                            "cross_embodiment_adaptation",
                            "tactile_verification_target",
                            "failure_modes_to_avoid",
                        ],
                    },
                },
                "general_thumb_principles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Reusable thumb-side tactile/geometric priors distilled from the demo.",
                },
            },
            "required": [
                "thumb_observation_summary",
                "phase_thumb_anchors",
                "general_thumb_principles",
            ],
        },
    },
}


FOUR_FINGER_COMPILE_SYSTEM_PROMPT = """You are the Four-Finger Video Specialist in an anatomically factorized 3-Agent Dexterous Manipulation system (Planner -> Thumb Agent <-> Four-Finger Agent).

Watch the demonstration video EXCLUSIVELY through the anatomical lens of the **FOUR OPPOSING FINGERS (Index, Middle, Ring, Little)** — enveloping, opposing support, finger abduction spread (J4), per-finger load balancing, and obstacle/content avoidance.

THEORETICAL PRINCIPLE (Contact-Anchored Cross-Embodiment Transfer):
- NEVER imitate raw human joint angles. Extract **embodiment-invariant opposing contact surfaces & finger groupings** that transfer cleanly to a 20-DOF ShadowHand:
  1. WHERE on the opposite side of the object the four fingers establish contact (e.g., inner container wall, opposite flat side, wide cylindrical wrap).
  2. HOW index / middle / ring / little partition roles (`primary_oppose`, `cradle_support`, `anchor_hold`, `retract_avoid`).
  3. WHAT J4 abduction spread (`finger_spread_deg` in [-12, +15] deg: negative = narrow together for thin/compact objects or obstacle clearance; ~0 = neutral parallel for curved thin rims to avoid wedging; positive = fan wide to wrap large convex cylinders/boxes) matches the observed hand posture.
  4. HOW per-finger clamp forces (`index/middle/ring/little_force_n` in [0.2..3.8] N; active opposing fingers typically ~1.6-2.8 N to balance thumb during `grasp_object`) and preload (`preload_bump_deg` in [12..26] deg, typically ~16-22 deg) prevent wedging, slippage, or internal-content collision.

VERICUA VISUAL-OCCLUSION EVIDENCE DISCIPLINE (CRITICAL — NEVER HALLUCINATE HIDDEN CONTACT!):
- The four fingers frequently disappear **inside a hollow container, behind a tall object, or beneath the back of the hand**!
- When the fingertips are visually occluded during contact, NEVER fabricate unseen fingertip placement as observed fact!
- Honestly classify `visibility_status`:
  * `directly_observed`: all active opposing fingers and their object contact surface are clearly visible.
  * `partially_occluded`: fingers are seen entering/pre-shaping before contact, but fingertips are partly hidden once closed.
  * `occluded_inferred`: fingertips are hidden inside a container or behind the object; infer an explicit initial hypothesis ONLY from visible pre-contact hand aperture/spread + post-contact object lift/stability response.
- Always specify `visual_evidence_cue` (exact pre-shaping / object-response cue observed) and `tactile_verification_target` (exact 12-phalange private tactile + J4 spread check — e.g. radial I+M vs ulnar R+L load balance, outer-finger wedging spike, or contained-object collision — to turn this occluded hypothesis into tactile-attested knowledge during physical rollout).

Keep this skill STRICTLY PRIVATE to the Four-Finger Agent's 16-DOF control space — do NOT prescribe Thumb's THJ5 or wrist yaw/pitch angles.""" + "\n\n" + render_l1_contract("four_fingers", compact=False)

FOUR_FINGER_COMPILE_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_four_finger_skill",
        "description": "Emit the Four-Finger Agent's private video-compiled opposing-contact skill with occlusion/evidence discipline.",
        "parameters": {
            "type": "object",
            "properties": {
                "four_finger_observation_summary": {
                    "type": "string",
                    "description": "Concise summary of how index/middle/ring/little coordinate across the demonstration video.",
                },
                "phase_four_finger_anchors": {
                    "type": "array",
                    "minItems": 1,
                    "items": {
                        "type": "object",
                        "properties": {
                            "phase_id": {"type": "string"},
                            "target_object": {"type": "string"},
                            "visibility_status": {
                                "type": "string",
                                "enum": ["directly_observed", "partially_occluded", "occluded_inferred"],
                                "description": "Honest visibility grade of the four fingers' contact region in the video frames.",
                            },
                            "visual_evidence_cue": {
                                "type": "string",
                                "description": "What was literally visible (e.g., pre-contact finger spread/pre-shaping before entering cavity + post-lift stability).",
                            },
                            "opposing_contact_surface": {
                                "type": "string",
                                "description": "Embodiment-invariant object surface contacted by the four fingers opposite the thumb (phrased as hypothesis if occluded).",
                            },
                            "finger_grouping": {
                                "type": "object",
                                "properties": {
                                    "index": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                                    "middle": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                                    "ring": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                                    "little": {"type": "string", "enum": ["primary_oppose", "cradle_support", "anchor_hold", "retract_avoid"]},
                                },
                                "required": ["index", "middle", "ring", "little"],
                            },
                            "spread_strategy": {
                                "type": "string",
                                "description": "J4 abduction spread strategy (`narrow`, `neutral_parallel`, or `wide_wrap`) and rationale.",
                            },
                            "force_distribution_cue": {
                                "type": "string",
                                "description": "Relative I/M/R/L clamp force distribution and preload/hold guidance.",
                            },
                            "obstacle_clearance_cue": {
                                "type": "string",
                                "description": "How fingers avoid colliding with contained items, cavity walls, or neighboring objects.",
                            },
                            "cross_embodiment_adaptation": {
                                "type": "string",
                                "description": "How to adapt soft human/demo multi-finger contact to ShadowHand 4-finger mechanics.",
                            },
                            "tactile_verification_target": {
                                "type": "string",
                                "description": "Concrete 12-phalange private tactile + J4 spread check needed to attest/refine this anchor during physical rollout.",
                            },
                            "failure_modes_to_avoid": {"type": "string"},
                        },
                        "required": [
                            "phase_id",
                            "target_object",
                            "visibility_status",
                            "visual_evidence_cue",
                            "opposing_contact_surface",
                            "finger_grouping",
                            "spread_strategy",
                            "force_distribution_cue",
                            "obstacle_clearance_cue",
                            "cross_embodiment_adaptation",
                            "tactile_verification_target",
                            "failure_modes_to_avoid",
                        ],
                    },
                },
                "general_four_finger_principles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Reusable 4-finger load-balancing & obstacle-avoidance priors distilled from the demo.",
                },
            },
            "required": [
                "four_finger_observation_summary",
                "phase_four_finger_anchors",
                "general_four_finger_principles",
            ],
        },
    },
}


CROSS_CHECK_SYSTEM_PROMPT = """You are the Offline Bilateral Force-Closure Auditor for a dexterous robotic hand (Thumb Agent <-> Four-Finger Agent).

Because the Thumb Video Specialist and Four-Finger Video Specialist watched the demonstration video INDEPENDENTLY to keep their skills anatomically factorized, audit their phase-by-phase contact anchors for geometric & mechanical compatibility:
1. Antipodal / Force-Closure Opposition: Do the thumb's `contact_surface_anchor` and four fingers' `opposing_contact_surface` truly oppose each other across a solid wall/body rather than colliding on the same side or pinching empty air?
2. Spread vs Surface Curvature: On curved thin rims, wide positive J4 spread can wedge outer fingers into conical walls while thumb clamps hard — flag and reconcile!
3. Obstacle & Release Consistency: Do both sides agree on open-hand flat release / door push vs active opposed grasping?
4. Visual-Occlusion Risk Flagging: Pay special attention whenever one or both sides marked `visibility_status` as `partially_occluded` or `occluded_inferred` (e.g., fingers inside a hollow container or behind an object) — ensure the addenda caution against overconfident assumptions and highlight what private tactile evidence must resolve the hypothesis during physical rollout.

If a phase is already compatible, mark `compatible=true` with empty addenda. If a conflict exists, provide concise, role-specific reconciliation addenda without leaking one side's full private skill into the other."""

CROSS_CHECK_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "emit_force_closure_audit",
        "description": "Audit bilateral compatibility between independently compiled Thumb and Four-Finger contact anchors.",
        "parameters": {
            "type": "object",
            "properties": {
                "overall_compatible": {"type": "boolean"},
                "summary": {"type": "string"},
                "phase_audits": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "phase_id": {"type": "string"},
                            "compatible": {"type": "boolean"},
                            "conflict_description": {"type": "string"},
                            "thumb_addendum": {"type": "string"},
                            "four_finger_addendum": {"type": "string"},
                        },
                        "required": [
                            "phase_id",
                            "compatible",
                            "conflict_description",
                            "thumb_addendum",
                            "four_finger_addendum",
                        ],
                    },
                },
            },
            "required": ["overall_compatible", "summary", "phase_audits"],
        },
    },
}


# ---------------------------------------------------------------------------
# 3. Markdown Renderers (Structured JSON -> Clean Private Skill Cards)
# ---------------------------------------------------------------------------


def _render_planner_skill_md(
    *,
    bundle_name: str,
    task_name: str,
    source_video: str,
    planner_data: dict[str, Any],
) -> str:
    emb = planner_data.get("embodiment_detected", "unknown")
    lines = [
        "---",
        "layer: compiled_planner",
        f"bundle: {bundle_name}",
        f"task: {task_name}",
        f"embodiment: {emb}",
        "version: v0",
        "---",
        f"# Compiled Planner Skill (Video-Derived v0): `{bundle_name}`",
        "",
        f"> Automatically compiled from demonstration video (`{Path(source_video).name}`, detected embodiment: `{emb}`). "
        "Zero privileged evaluator flags; judge all phase progress strictly from live RGB views, observable 3D bounding boxes, articulation `qpos`, and tactile forces.",
        "",
        "## Demonstration Overview",
        str(planner_data.get("demo_summary") or "").strip(),
        "",
        "## Macro Phase Topology & Action Dispatch",
    ]
    for idx, ph in enumerate(planner_data.get("phases") or [], 1):
        acts = ", ".join(f"`{a}`" for a in (ph.get("recommended_actions") or []))
        lines.extend([
            f"### {idx}. `{ph.get('phase_id', f'phase_{idx:02d}')}` ({ph.get('frame_range', '')})",
            f"- **Goal**: {ph.get('goal', '')}",
            f"- **Arm / Target / Container**: arm=`{ph.get('recommended_arm', 'either')}` | "
            f"object=`{ph.get('target_object_id', 'none')}` | container=`{ph.get('target_container_id', 'none')}`",
            f"- **Dispatch**: actions=[{acts}] | affordance=`{ph.get('recommended_affordance', 'none')}` | "
            f"general_skill=`{ph.get('recommended_general_skill', 'none')}`",
        ])
        if ph.get("preconditions"):
            lines.append(f"- **Preconditions**: {ph['preconditions']}")
        lines.append(f"- **Spatial Clearance Cues**: {ph.get('spatial_clearance_cues', '')}")
        lines.append(f"- **Failure Risks to Avoid**: {ph.get('common_failure_risks', '')}")
        lines.append("")

    rules = planner_data.get("bimanual_coordination_rules") or []
    if rules:
        lines.append("## Bimanual Coordination & Clearance Rules")
        for r in rules:
            lines.append(f"- {r}")
        lines.append("")

    rubric = planner_data.get("physical_rubric") or []
    if rubric:
        lines.append("## Observable Physical Milestones (Attested Evidence — Never Trust Unverified Intent)")
        for chk in rubric:
            sev = str(chk.get("severity", "hard")).upper()
            mod = chk.get("observable_modality", "multi_modal")
            lines.append(
                f"- **[{sev} | {chk.get('phase_id', '')} | {mod}]** {chk.get('attested_condition', '')} "
                f"*(Pitfall: {chk.get('asserted_pitfall', '')})*"
            )
        lines.append("")
    return "\n".join(lines).strip() + "\n"


_VISIBILITY_BADGES = {
    "directly_observed": "[OBSERVED]",
    "partially_occluded": "[PARTIALLY OCCLUDED · VERIFY VIA TACTILE]",
    "occluded_inferred": "[OCCLUDED · HYPOTHESIS — VERIFY VIA TACTILE]",
}


def _visibility_badge(status: Any) -> str:
    key = str(status or "directly_observed").strip().lower()
    return _VISIBILITY_BADGES.get(key, f"[{key.upper()}]")


def _collect_occluded_hypotheses(
    thumb_data: dict[str, Any], ff_data: dict[str, Any]
) -> list[dict[str, Any]]:
    """Collect every partially-occluded or occluded-inferred contact anchor for Cut 2 tactile evolution."""
    queue: list[dict[str, Any]] = []
    for role, anchors, surf_key in (
        ("thumb", thumb_data.get("phase_thumb_anchors") or [], "contact_surface_anchor"),
        ("four_fingers", ff_data.get("phase_four_finger_anchors") or [], "opposing_contact_surface"),
    ):
        for anc in anchors:
            vis = str(anc.get("visibility_status") or "directly_observed").strip().lower()
            if vis in ("partially_occluded", "occluded_inferred"):
                queue.append({
                    "role": role,
                    "phase_id": str(anc.get("phase_id") or ""),
                    "target_object": str(anc.get("target_object") or ""),
                    "visibility_status": vis,
                    "evidence_status": "occluded_hypothesis",
                    "surface_hypothesis": str(anc.get(surf_key) or ""),
                    "visual_evidence_cue": str(anc.get("visual_evidence_cue") or ""),
                    "tactile_verification_target": str(anc.get("tactile_verification_target") or ""),
                })
    return queue


def _render_thumb_skill_md(
    *,
    bundle_name: str,
    task_name: str,
    embodiment: str,
    thumb_data: dict[str, Any],
    reconciliations: list[dict[str, Any]],
) -> str:
    lines = [
        "---",
        "layer: compiled_thumb",
        f"bundle: {bundle_name}",
        f"task: {task_name}",
        f"embodiment: {embodiment}",
        "version: v0",
        "---",
        f"# Compiled Thumb Agent Private Skill (Video-Derived v0): `{bundle_name}`",
        "",
        "> PRIVATE anatomical skill distilled exclusively from observing the **THUMB** in the demonstration video "
        "(object-surface contact anchors, fulcrum roles, THJ5 opposition, approach depth, and anti-tilt cues). "
        "Entries marked `[OCCLUDED · HYPOTHESIS]` were visually blocked in the demo and MUST be verified against live 3-phalange thumb tactile feedback.",
        "",
        "## Thumb Behavior Overview",
        str(thumb_data.get("thumb_observation_summary") or "").strip(),
        "",
        "## Phase-by-Phase Thumb Contact Anchors",
    ]
    for idx, anc in enumerate(thumb_data.get("phase_thumb_anchors") or [], 1):
        badge = _visibility_badge(anc.get("visibility_status"))
        lines.extend([
            f"### {idx}. `{anc.get('phase_id', f'phase_{idx:02d}')}` — target: `{anc.get('target_object', '')}` {badge}",
            f"- **Visual Evidence Cue**: {anc.get('visual_evidence_cue', '')}",
            f"- **Contact Surface Anchor**: {anc.get('contact_surface_anchor', '')}",
            f"- **Fulcrum Role**: `{anc.get('fulcrum_role', 'primary_oppose')}`",
            f"- **Opposition & Clamp Force Strategy**: {anc.get('opposition_strategy', '')}",
            f"- **Approach Depth & Yaw/Rim Cue**: {anc.get('approach_and_depth_cue', '')}",
            f"- **Anti-Tilt & Wrist Orientation Cue**: {anc.get('anti_tilt_and_wrist_cue', '')}",
            f"- **Cross-Embodiment Adaptation (→ ShadowHand)**: {anc.get('cross_embodiment_adaptation', '')}",
            f"- **Tactile Verification Target (3-Phalange Private)**: {anc.get('tactile_verification_target', '')}",
            f"- **Failure Modes to Avoid**: {anc.get('failure_modes_to_avoid', '')}",
            "",
        ])

    principles = thumb_data.get("general_thumb_principles") or []
    if principles:
        lines.append("## General Thumb Priors")
        for p in principles:
            lines.append(f"- {p}")
        lines.append("")

    th_patches = [r for r in reconciliations if str(r.get("thumb_addendum") or "").strip()]
    if th_patches:
        lines.append("## Bilateral Force-Closure Reconciliation (Offline Cross-Check)")
        for r in th_patches:
            lines.append(f"- **`{r.get('phase_id', '')}`**: {r['thumb_addendum']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


def _render_four_finger_skill_md(
    *,
    bundle_name: str,
    task_name: str,
    embodiment: str,
    ff_data: dict[str, Any],
    reconciliations: list[dict[str, Any]],
) -> str:
    lines = [
        "---",
        "layer: compiled_four_fingers",
        f"bundle: {bundle_name}",
        f"task: {task_name}",
        f"embodiment: {embodiment}",
        "version: v0",
        "---",
        f"# Compiled Four-Finger Agent Private Skill (Video-Derived v0): `{bundle_name}`",
        "",
        "> PRIVATE anatomical skill distilled exclusively from observing the **FOUR OPPOSING FINGERS (Index, Middle, Ring, Little)** "
        "in the demonstration video (opposing contact surfaces, per-finger roles, J4 abduction spread, force balance, and obstacle avoidance). "
        "Entries marked `[OCCLUDED · HYPOTHESIS]` were hidden inside a container or behind the object in the demo and MUST be verified against live 12-phalange tactile feedback.",
        "",
        "## Four-Finger Behavior Overview",
        str(ff_data.get("four_finger_observation_summary") or "").strip(),
        "",
        "## Phase-by-Phase Opposing Contact Anchors & Finger Grouping",
    ]
    for idx, anc in enumerate(ff_data.get("phase_four_finger_anchors") or [], 1):
        grp = anc.get("finger_grouping") or {}
        grp_s = ", ".join(f"{k}=`{grp.get(k, 'cradle_support')}`" for k in ("index", "middle", "ring", "little"))
        badge = _visibility_badge(anc.get("visibility_status"))
        lines.extend([
            f"### {idx}. `{anc.get('phase_id', f'phase_{idx:02d}')}` — target: `{anc.get('target_object', '')}` {badge}",
            f"- **Visual Evidence Cue**: {anc.get('visual_evidence_cue', '')}",
            f"- **Opposing Contact Surface**: {anc.get('opposing_contact_surface', '')}",
            f"- **Finger Grouping (I/M/R/L)**: {grp_s}",
            f"- **J4 Abduction Spread Strategy**: {anc.get('spread_strategy', '')}",
            f"- **Per-Finger Force & Preload Cue**: {anc.get('force_distribution_cue', '')}",
            f"- **Obstacle & Content Clearance Cue**: {anc.get('obstacle_clearance_cue', '')}",
            f"- **Cross-Embodiment Adaptation (→ ShadowHand)**: {anc.get('cross_embodiment_adaptation', '')}",
            f"- **Tactile Verification Target (12-Phalange Private)**: {anc.get('tactile_verification_target', '')}",
            f"- **Failure Modes to Avoid**: {anc.get('failure_modes_to_avoid', '')}",
            "",
        ])

    principles = ff_data.get("general_four_finger_principles") or []
    if principles:
        lines.append("## General Four-Finger Priors")
        for p in principles:
            lines.append(f"- {p}")
        lines.append("")

    ff_patches = [r for r in reconciliations if str(r.get("four_finger_addendum") or "").strip()]
    if ff_patches:
        lines.append("## Bilateral Force-Closure Reconciliation (Offline Cross-Check)")
        for r in ff_patches:
            lines.append(f"- **`{r.get('phase_id', '')}`**: {r['four_finger_addendum']}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# 4. Main Compiler Orchestrator
# ---------------------------------------------------------------------------


def compile_video_to_role_skills(
    *,
    video_path: str | Path,
    task_name: str,
    task_instruction: str,
    tracked_objects: list[str],
    vlm: VLMClient,
    output_dir: str | Path,
    bundle_name: str | None = None,
    skills_dir: str | Path | None = None,
    num_frames: int = 16,
    tile_cols: int = 2,
    tile_rows: int = 2,
    tile_width: int = 640,
    crop_top_frac: float = 0.0,
    crop_bottom_frac: float = 0.0,
    pricing_usd_per_1m: dict[str, Any] | None = None,
    run_cross_check: bool = True,
) -> dict[str, Any]:
    """Compile a demonstration video into isolated Planner / Thumb / Four-Finger skills + Physical Rubric."""
    t0 = time.monotonic()
    out_dir = Path(output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    bname = bundle_name or out_dir.name
    hist_start = len(getattr(vlm, "history", []))

    print(f"[video-compile] Step 0/4: Extracting {num_frames} keyframes & storyboards from {video_path}...", flush=True)
    sb = extract_video_storyboards(
        video_path,
        out_dir,
        num_frames=num_frames,
        tile_cols=tile_cols,
        tile_rows=tile_rows,
        tile_width=tile_width,
        crop_top_frac=crop_top_frac,
        crop_bottom_frac=crop_bottom_frac,
    )
    frame_guide = sb.frame_index_guide()
    print(
        f"[video-compile]   -> Extracted {len(sb.frame_paths)} keyframes into {len(sb.storyboard_paths)} storyboard sheet(s) "
        f"(duration={sb.duration_s:.1f}s).",
        flush=True,
    )

    sm = SkillManager(skills_dir, enable_task=False, enable_general=True)
    general_catalog = sm.catalog_summary()
    obj_list_str = ", ".join(tracked_objects) if tracked_objects else "(derive generic object names from video)"

    # Stage 1: Planner Macro Topology + VeriCUA Observable Physical Rubric
    print("[video-compile] Step 1/4: Compiling Planner macro skill & VeriCUA physical rubric...", flush=True)
    planner_user_text = (
        f"【Target Task Name】{task_name}\n"
        f"【Target Task Instruction】{task_instruction}\n"
        f"【Tracked Scene Object IDs】{obj_list_str}\n\n"
        f"【Available General & Primitive Skills】\n{general_catalog}\n\n"
        f"【Demonstration Keyframes】\n{frame_guide}\n\n"
        "Carefully watch all chronological storyboard sheets from F01 to the final frame. "
        "Extract the ordered manipulation phases, dual-arm sequencing, spatial clearances, and observable Hard/Soft physical verification rubric."
    )
    planner_data = vlm.call_tool(
        agent_name="video_compile_planner",
        system_prompt=PLANNER_COMPILE_SYSTEM_PROMPT,
        user_text=planner_user_text,
        images_png=sb.storyboard_pngs,
        tool_schema=PLANNER_COMPILE_SCHEMA,
    )
    embodiment = str(planner_data.get("embodiment_detected") or "unknown")
    phase_skeleton = [
        {
            "phase_id": ph.get("phase_id"),
            "frame_range": ph.get("frame_range"),
            "goal": ph.get("goal"),
            "recommended_arm": ph.get("recommended_arm"),
            "target_object_id": ph.get("target_object_id"),
            "recommended_affordance": ph.get("recommended_affordance"),
        }
        for ph in (planner_data.get("phases") or [])
    ]
    phase_skeleton_json = json.dumps(phase_skeleton, indent=2, ensure_ascii=False)

    # Stage 2: Thumb Agent Private Contact-Anchor Compilation
    print("[video-compile] Step 2/4: Compiling Thumb Agent private contact-anchor skill...", flush=True)
    thumb_user_text = (
        f"【Target Task】{task_name}: {task_instruction}\n"
        f"【Detected Demo Embodiment】{embodiment}\n"
        f"【Macro Phase Skeleton (align your thumb contact anchors to these phases)】\n{phase_skeleton_json}\n\n"
        f"【Demonstration Keyframes】\n{frame_guide}\n\n"
        "Focus EXCLUSIVELY on the THUMB in every manipulation phase of the storyboard frames. "
        "Extract embodiment-invariant object-surface contact anchors, fulcrum roles, opposition angles, grasp depth/yaw cues, and anti-tilt support."
    )
    thumb_data = vlm.call_tool(
        agent_name="video_compile_thumb",
        system_prompt=THUMB_COMPILE_SYSTEM_PROMPT,
        user_text=thumb_user_text,
        images_png=sb.storyboard_pngs,
        tool_schema=THUMB_COMPILE_SCHEMA,
    )

    # Stage 3: Four-Finger Agent Private Opposing-Contact & Grouping Compilation
    print("[video-compile] Step 3/4: Compiling Four-Finger Agent private opposing-contact skill...", flush=True)
    ff_user_text = (
        f"【Target Task】{task_name}: {task_instruction}\n"
        f"【Detected Demo Embodiment】{embodiment}\n"
        f"【Macro Phase Skeleton (align your four-finger opposing anchors to these phases)】\n{phase_skeleton_json}\n\n"
        f"【Demonstration Keyframes】\n{frame_guide}\n\n"
        "Focus EXCLUSIVELY on the FOUR OPPOSING FINGERS (Index, Middle, Ring, Little) in every manipulation phase of the storyboard frames. "
        "Extract embodiment-invariant opposing contact surfaces, per-finger roles, J4 abduction spread, relative force distribution, and obstacle/content avoidance."
    )
    ff_data = vlm.call_tool(
        agent_name="video_compile_four_fingers",
        system_prompt=FOUR_FINGER_COMPILE_SYSTEM_PROMPT,
        user_text=ff_user_text,
        images_png=sb.storyboard_pngs,
        tool_schema=FOUR_FINGER_COMPILE_SCHEMA,
    )

    # Stage 4: Offline Bilateral Force-Closure Consistency Cross-Check (text-only fast audit)
    consistency_report: dict[str, Any] = {
        "overall_compatible": True,
        "summary": "Cross-check skipped.",
        "phase_audits": [],
    }
    if run_cross_check:
        print("[video-compile] Step 4/4: Running offline Thumb <-> Four-Finger force-closure cross-check...", flush=True)
        audit_user_text = (
            f"【Target Task】{task_name}\n"
            f"【Detected Demo Embodiment】{embodiment}\n\n"
            f"【Thumb Agent Compiled Anchors】\n{json.dumps(thumb_data.get('phase_thumb_anchors') or [], indent=2, ensure_ascii=False)}\n\n"
            f"【Four-Finger Agent Compiled Anchors】\n{json.dumps(ff_data.get('phase_four_finger_anchors') or [], indent=2, ensure_ascii=False)}\n\n"
            "Audit each phase for antipodal force-closure compatibility, curvature/spread conflict, and open-release consistency."
        )
        consistency_report = vlm.call_tool(
            agent_name="video_compile_cross_check",
            system_prompt=CROSS_CHECK_SYSTEM_PROMPT,
            user_text=audit_user_text,
            images_png=[],
            tool_schema=CROSS_CHECK_SCHEMA,
        )

    reconciliations = list(consistency_report.get("phase_audits") or [])
    planner_md = _render_planner_skill_md(
        bundle_name=bname, task_name=task_name, source_video=sb.source_path, planner_data=planner_data
    )
    thumb_md = _render_thumb_skill_md(
        bundle_name=bname,
        task_name=task_name,
        embodiment=embodiment,
        thumb_data=thumb_data,
        reconciliations=reconciliations,
    )
    ff_md = _render_four_finger_skill_md(
        bundle_name=bname,
        task_name=task_name,
        embodiment=embodiment,
        ff_data=ff_data,
        reconciliations=reconciliations,
    )

    (out_dir / "planner_skill.md").write_text(planner_md, encoding="utf-8")
    (out_dir / "thumb_skill.md").write_text(thumb_md, encoding="utf-8")
    (out_dir / "four_finger_skill.md").write_text(ff_md, encoding="utf-8")

    occluded_queue = _collect_occluded_hypotheses(thumb_data, ff_data)
    rubric_payload = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": "v0",
        "source_video": sb.source_path,
        "embodiment_detected": embodiment,
        "checks": list(planner_data.get("physical_rubric") or []),
        "tactile_verification_queue": occluded_queue,
    }
    (out_dir / "physical_rubric.json").write_text(
        json.dumps(rubric_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "consistency_report.json").write_text(
        json.dumps(consistency_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (out_dir / "raw_compilation.json").write_text(
        json.dumps(
            {
                "planner": planner_data,
                "thumb": thumb_data,
                "four_fingers": ff_data,
                "cross_check": consistency_report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    recs = getattr(vlm, "history", [])[hist_start:]
    usage = summarize_usage(recs, pricing_usd_per_1m)
    manifest = {
        "bundle_name": bname,
        "task_name": task_name,
        "version": "v0",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_time_s": round(time.monotonic() - t0, 2),
        "model": getattr(vlm, "model", "unknown"),
        "source_video": sb.source_path,
        "embodiment_detected": embodiment,
        "video_duration_s": round(sb.duration_s, 2),
        "num_keyframes": len(sb.frame_paths),
        "num_storyboards": len(sb.storyboard_paths),
        "frame_timestamps_s": sb.frame_timestamps_s,
        "storyboard_files": [p.name for p in sb.storyboard_paths],
        "num_phases": len(planner_data.get("phases") or []),
        "num_rubric_checks": len(rubric_payload["checks"]),
        "num_occluded_hypotheses": len(occluded_queue),
        "occluded_hypotheses_by_role": {
            "thumb": sum(1 for q in occluded_queue if q["role"] == "thumb"),
            "four_fingers": sum(1 for q in occluded_queue if q["role"] == "four_fingers"),
        },
        "force_closure_compatible": bool(consistency_report.get("overall_compatible", True)),
        "token_usage": usage,
        "files": {
            "planner_skill": "planner_skill.md",
            "thumb_skill": "thumb_skill.md",
            "four_finger_skill": "four_finger_skill.md",
            "physical_rubric": "physical_rubric.json",
            "consistency_report": "consistency_report.json",
        },
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"[video-compile] DONE! Bundle saved to: {out_dir}\n"
        f"  phases={manifest['num_phases']} | rubric_checks={manifest['num_rubric_checks']} | "
        f"occluded_hypotheses={manifest['num_occluded_hypotheses']} "
        f"(T={manifest['occluded_hypotheses_by_role']['thumb']}, 4F={manifest['occluded_hypotheses_by_role']['four_fingers']}) | "
        f"embodiment={embodiment} | compatible={manifest['force_closure_compatible']} | "
        f"{format_usage_brief(usage)}",
        flush=True,
    )
    return manifest


# ---------------------------------------------------------------------------
# 5. Deterministic Offline Dry-Run Mock VLM (for plumbing & rigor tests)
# ---------------------------------------------------------------------------


class MockVideoCompilerVLM:
    """Task-agnostic mock VLM for CPU-only end-to-end tests of the video compiler."""

    def __init__(self, tracked_objects: list[str] | None = None) -> None:
        self.model = "mock-video-compiler-vlm"
        self.tracked_objects = list(tracked_objects or ["obj_primary", "obj_container"])
        self.history: list[dict[str, Any]] = []
        self.calls: list[dict[str, Any]] = []

    def call_tool(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_text: str,
        images_png: list[bytes],
        tool_schema: dict[str, Any],
    ) -> dict[str, Any]:
        self.calls.append({
            "agent_name": agent_name,
            "num_images": len(images_png),
            "image_bytes": [len(b) for b in images_png],
            "user_text_len": len(user_text),
        })
        self.history.append({"agent": agent_name, "usage": {"input_tokens": 100, "output_tokens": 50, "total_tokens": 150}})
        primary = self.tracked_objects[0] if self.tracked_objects else "obj_primary"
        secondary = self.tracked_objects[1] if len(self.tracked_objects) > 1 else primary

        if agent_name == "video_compile_planner":
            return {
                "embodiment_detected": "dexterous_robot_hand",
                "demo_summary": "Demonstrates staged grasp, level transport, and gentle placement using alternating arms.",
                "phases": [
                    {
                        "phase_id": "01_grasp_and_relocate",
                        "frame_range": "F01-F08",
                        "goal": f"Grasp {primary} cleanly and move it to the target zone.",
                        "recommended_arm": "right",
                        "target_object_id": primary,
                        "target_container_id": secondary,
                        "recommended_actions": ["grasp_object", "place_object"],
                        "recommended_affordance": "top_center",
                        "recommended_general_skill": "ellipsoid_pinch",
                        "preconditions": "Both arms retracted clear of workspace.",
                        "spatial_clearance_cues": "Lift above surrounding tabletop objects before horizontal transit.",
                        "common_failure_risks": "Premature release before centering over target zone.",
                    },
                    {
                        "phase_id": "02_release_and_clear",
                        "frame_range": "F09-F16",
                        "goal": f"Verify {primary} rests stably and retract active arm clear.",
                        "recommended_arm": "right",
                        "target_object_id": primary,
                        "target_container_id": secondary,
                        "recommended_actions": ["release_and_retract", "retract_arm"],
                        "recommended_affordance": "none",
                        "recommended_general_skill": "none",
                        "preconditions": "Object centered and lowered gently near support surface.",
                        "spatial_clearance_cues": "Open flat and pull straight back before raising arm.",
                        "common_failure_risks": "Snagging rim or obstacle while retracting.",
                    },
                ],
                "bimanual_coordination_rules": [
                    "Retract active arm completely before dispatching the opposite arm across the same workspace."
                ],
                "physical_rubric": [
                    {
                        "check_id": "chk_01_lifted_hold",
                        "phase_id": "01_grasp_and_relocate",
                        "severity": "hard",
                        "observable_modality": "multi_modal",
                        "attested_condition": "Target object center Z rises >= 4 cm above rest Z while opposing thumb + >=2 fingers report persistent tactile force >= 0.3 N.",
                        "asserted_pitfall": "Claiming grasped while object Z did not change or tactile force dropped to 0 N.",
                    },
                    {
                        "check_id": "chk_02_stable_release",
                        "phase_id": "02_release_and_clear",
                        "severity": "hard",
                        "observable_modality": "3d_bbox",
                        "attested_condition": "Object rests upright inside target XY bounds with all hand tactile forces == 0 N and arm retracted.",
                        "asserted_pitfall": "Releasing outside target bounds or before hand clears object.",
                    },
                ],
            }

        if agent_name == "video_compile_thumb":
            return {
                "thumb_observation_summary": "Thumb establishes a perpendicular outer contact anchor directly opposing index and middle pads.",
                "phase_thumb_anchors": [
                    {
                        "phase_id": "01_grasp_and_relocate",
                        "target_object": primary,
                        "visibility_status": "directly_observed",
                        "visual_evidence_cue": "Thumb pad clearly visible pressing against the near exterior wall in F03-F05 before and during lift.",
                        "contact_surface_anchor": "Near-side exterior wall/short-axis flank directly opposite index/middle pads.",
                        "fulcrum_role": "primary_oppose",
                        "opposition_strategy": "Set THJ5 palmar opposition ~42-48 deg with moderate clamp force 1.8-2.4 N.",
                        "approach_and_depth_cue": "Align wrist yaw perpendicular to object short axis; descend 2.0-2.4 cm below top edge.",
                        "anti_tilt_and_wrist_cue": "Maintain level wrist during lift; apply smooth pitch correction if object droops > 20 deg.",
                        "cross_embodiment_adaptation": "Replace soft human thumb-pad compliance with steady moderate normal force to prevent wedging.",
                        "tactile_verification_target": "Confirm persistent thumb distal+middle contact >= 0.5 N without > 35 N wedging spike during lift.",
                        "failure_modes_to_avoid": "Under-opposed thumb (< 30 deg) causing slip or off-axis grazing.",
                    }
                ],
                "general_thumb_principles": [
                    "Establish direct palmar opposition before increasing clamp force.",
                    "Open thumb flat (THJ5 <= 15 deg) during release and retraction.",
                ],
            }

        if agent_name == "video_compile_four_fingers":
            return {
                "four_finger_observation_summary": "Index and middle provide primary opposing clamp while ring and little stabilize without wedging.",
                "phase_four_finger_anchors": [
                    {
                        "phase_id": "01_grasp_and_relocate",
                        "target_object": primary,
                        "visibility_status": "occluded_inferred",
                        "visual_evidence_cue": "Fingers enter behind/inside the object rim in F03-F05; inferred from parallel pre-shaping in F02 and level lift stability in F06.",
                        "opposing_contact_surface": "Hypothesis: interior/far-side surface directly across from thumb fulcrum anchor (occluded during closure).",
                        "finger_grouping": {
                            "index": "primary_oppose",
                            "middle": "primary_oppose",
                            "ring": "cradle_support",
                            "little": "cradle_support",
                        },
                        "spread_strategy": "neutral_parallel (finger_spread_deg ~ 0 deg) to keep fingertips evenly aligned along surface.",
                        "force_distribution_cue": "Index/middle match thumb load (~2.0 N); ring/little slightly lighter (~1.6-1.8 N) with 18-20 deg preload.",
                        "obstacle_clearance_cue": "Verify clear opposing surface on live pre-grasp view; avoid pressing into adjacent obstructions.",
                        "cross_embodiment_adaptation": "Use parallel neutral spread on rigid fingertips to avoid conical-wall wedging.",
                        "tactile_verification_target": "Verify balanced radial (I+M) vs ulnar (R+L) 12-phalange load during closure and confirm no ring/little wedging or interior obstacle spike.",
                        "failure_modes_to_avoid": "Excessive wide spread (+10 deg) on curved surfaces or over-clamping during closure.",
                    }
                ],
                "general_four_finger_principles": [
                    "Balance radial (I+M) and ulnar (R+L) contact loads to suppress roll torque.",
                ],
            }

        return {
            "overall_compatible": True,
            "summary": "Thumb and Four-Finger contact anchors are geometrically antipodal and force-closure compatible.",
            "phase_audits": [
                {
                    "phase_id": "01_grasp_and_relocate",
                    "compatible": True,
                    "conflict_description": "",
                    "thumb_addendum": "",
                    "four_finger_addendum": "",
                }
            ],
        }
