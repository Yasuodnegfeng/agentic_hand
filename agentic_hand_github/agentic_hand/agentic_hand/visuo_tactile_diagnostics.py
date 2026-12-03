"""Role-Partitioned Visuo-Tactile Hotspot Mining & Diagnostic Sheet Renderer.

Zero-dependency pure-Python PNG canvas + `ffmpeg` RGB keyframe blitter (runs natively on
pure stdlib Python without PIL/numpy/matplotlib, matching `timeline_viz.py`).

Automatically identifies high-failure manipulation hotspots across a rollout group and renders
THREE strictly role-partitioned multimodal diagnostic sheets (RGB keyframes + anatomical tactile
representations) for the 3 Role Evolvers:

  1. Planner Sheet (`planner_visuo_tactile.png`):
     - Failure vs Winner macro RGB scene frames + macro contact-retention timeline
     - ZERO raw finger/phalange force breakdowns
  2. Thumb Sheet (`thumb_visuo_tactile.png`):
     - Failure vs Winner eye-in-hand wrist / probe-contact RGB close-ups at the top failure hotspot
     - Thumb 3-phalange (Distal / Middle / Proximal) anatomical contact heatmap (Probe vs Post-Lift)
     - Thumb closure -> post-lift force retention & parameter strip (depth, opp, F_cmd, rim)
     - STRICT PRIVACY: ZERO index/middle/ring/little values anywhere in text or pixels!
  3. Four-Finger Sheet (`four_fingers_visuo_tactile.png`):
     - Failure vs Winner eye-in-hand wrist / probe-contact RGB close-ups at the top failure hotspot
     - Four-Finger 4x3 (Index/Middle/Ring/Little x Tip/Mid/Prox) anatomical contact matrix heatmap
     - Four-Finger radial-vs-ulnar load balance & spread/preload strip
     - STRICT PRIVACY: ZERO thumb values anywhere in text or pixels!

100% task-agnostic with zero privileged task-stage oracle access.
"""

from __future__ import annotations

import collections
import math
import re
import shutil
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Any

from .sdk_spec import FOUR_FINGER_NAMES

# Complete crisp 5x7 ASCII bitmap font (uppercase + digits + punctuation)
_FONT5X7: dict[str, tuple[str, ...]] = {
    " ": (".....", ".....", ".....", ".....", ".....", ".....", "....."),
    "0": (".###.", "#...#", "#..##", "#.#.#", "##..#", "#...#", ".###."),
    "1": ("..#..", ".##..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "2": (".###.", "#...#", "....#", "..##.", ".#...", "#....", "#####"),
    "3": ("####.", "....#", "....#", ".###.", "....#", "....#", "####."),
    "4": ("...#.", "..##.", ".#.#.", "#..#.", "#####", "...#.", "...#."),
    "5": ("#####", "#....", "####.", "....#", "....#", "#...#", ".###."),
    "6": (".###.", "#....", "####.", "#...#", "#...#", "#...#", ".###."),
    "7": ("#####", "....#", "...#.", "..#..", ".#...", ".#...", ".#..."),
    "8": (".###.", "#...#", "#...#", ".###.", "#...#", "#...#", ".###."),
    "9": (".###.", "#...#", "#...#", ".####", "....#", "....#", ".###."),
    "A": (".###.", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "B": ("####.", "#...#", "#...#", "####.", "#...#", "#...#", "####."),
    "C": (".###.", "#...#", "#....", "#....", "#....", "#...#", ".###."),
    "D": ("####.", "#...#", "#...#", "#...#", "#...#", "#...#", "####."),
    "E": ("#####", "#....", "#....", "####.", "#....", "#....", "#####"),
    "F": ("#####", "#....", "#....", "####.", "#....", "#....", "#...."),
    "G": (".###.", "#...#", "#....", "#..##", "#...#", "#...#", ".###."),
    "H": ("#...#", "#...#", "#...#", "#####", "#...#", "#...#", "#...#"),
    "I": (".###.", "..#..", "..#..", "..#..", "..#..", "..#..", ".###."),
    "J": ("..###", "...#.", "...#.", "...#.", "#..#.", "#..#.", ".##.."),
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "Q": (".###.", "#...#", "#...#", "#...#", "#.#.#", "#..#.", ".##.#"),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#...#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "Z": ("#####", "....#", "...#.", "..#..", ".#...", "#....", "#####"),
    "-": (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    "+": (".....", "..#..", "..#..", "#####", "..#..", "..#..", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", "..#..", "..#.."),
    ",": (".....", ".....", ".....", ".....", "..#..", "..#..", ".#..."),
    ":": (".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."),
    "|": ("..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "(": ("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    ")": (".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
    "[": (".###.", ".#...", ".#...", ".#...", ".#...", ".#...", ".###."),
    "]": (".###.", "...#.", "...#.", "...#.", "...#.", "...#.", ".###."),
    "=": (".....", ".....", "#####", ".....", "#####", ".....", "....."),
    "/": ("....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."),
    "_": (".....", ".....", ".....", ".....", ".....", ".....", "#####"),
    "%": ("##..#", "##.#.", "..#..", "..#..", ".#.##", "#..##", "....."),
    "<": ("...#.", "..#..", ".#...", "#....", ".#...", "..#..", "...#."),
    ">": (".#...", "..#..", "...#.", "....#", "...#.", "..#..", ".#..."),
    "!": ("..#..", "..#..", "..#..", "..#..", "..#..", ".....", "..#.."),
    "#": (".#.#.", "#####", ".#.#.", ".#.#.", "#####", ".#.#.", "....."),
    "*": (".....", "#.#.#", ".###.", "#####", ".###.", "#.#.#", "....."),
}


class _Canvas:
    """Fast pure-Python RGB canvas + PNG encoder (zero external deps)."""

    def __init__(self, w: int, h: int, bg: tuple[int, int, int] = (248, 250, 252)) -> None:
        self.w = int(w)
        self.h = int(h)
        self.buf = bytearray(bytes(bg) * (self.w * self.h))

    def rect(self, x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int]) -> None:
        xa, xb = max(0, min(x0, x1)), min(self.w - 1, max(x0, x1))
        ya, yb = max(0, min(y0, y1)), min(self.h - 1, max(y0, y1))
        if xa > xb or ya > yb:
            return
        row = bytes(col) * (xb - xa + 1)
        row_len = len(row)
        w3 = self.w * 3
        xa3 = xa * 3
        for y in range(ya, yb + 1):
            start = y * w3 + xa3
            self.buf[start : start + row_len] = row

    def box(
        self,
        x0: int,
        y0: int,
        x1: int,
        y1: int,
        fill: tuple[int, int, int],
        outline: tuple[int, int, int] | None = None,
        width: int = 1,
    ) -> None:
        self.rect(x0, y0, x1, y1, fill)
        if outline is not None and width > 0:
            t = max(1, int(width))
            self.rect(x0, y0, x1, y0 + t - 1, outline)
            self.rect(x0, y1 - t + 1, x1, y1, outline)
            self.rect(x0, y0, x0 + t - 1, y1, outline)
            self.rect(x1 - t + 1, y0, x1, y1, outline)

    def blit_rgb(self, x0: int, y0: int, bw: int, bh: int, rgb: bytes) -> None:
        if len(rgb) < bw * bh * 3:
            return
        w3 = self.w * 3
        src_stride = bw * 3
        for dy in range(bh):
            yy = y0 + dy
            if yy < 0 or yy >= self.h:
                continue
            sx0 = 0
            dx0 = x0
            copy_w = bw
            if dx0 < 0:
                sx0 = -dx0
                copy_w += dx0
                dx0 = 0
            if dx0 + copy_w > self.w:
                copy_w = self.w - dx0
            if copy_w <= 0:
                continue
            dst_s = yy * w3 + dx0 * 3
            src_s = dy * src_stride + sx0 * 3
            self.buf[dst_s : dst_s + copy_w * 3] = rgb[src_s : src_s + copy_w * 3]

    def text(
        self,
        x: int,
        y: int,
        s: str,
        col: tuple[int, int, int],
        scale: int = 1,
        align: str = "left",
    ) -> None:
        sc = max(1, int(scale))
        char_w = 6 * sc
        total_w = max(0, len(s) * char_w - sc)
        if align == "center":
            x -= total_w // 2
        elif align == "right":
            x -= total_w
        w3 = self.w * 3
        c0, c1, c2 = col
        for idx, ch in enumerate(s):
            glyph = _FONT5X7.get(ch) or _FONT5X7.get(ch.upper()) or _FONT5X7[" "]
            gx = x + idx * char_w
            if gx >= self.w or gx + 5 * sc < 0:
                continue
            for row_i, row in enumerate(glyph):
                ry = y + row_i * sc
                for col_i, bit in enumerate(row):
                    if bit == "#":
                        rx = gx + col_i * sc
                        if sc == 1:
                            if 0 <= rx < self.w and 0 <= ry < self.h:
                                p = ry * w3 + rx * 3
                                self.buf[p] = c0
                                self.buf[p + 1] = c1
                                self.buf[p + 2] = c2
                        else:
                            self.rect(rx, ry, rx + sc - 1, ry + sc - 1, col)

    def to_png_bytes(self) -> bytes:
        stride = self.w * 3
        raw = bytearray()
        for y in range(self.h):
            raw.append(0)
            start = y * stride
            raw.extend(self.buf[start : start + stride])

        def chunk(tag: bytes, data: bytes) -> bytes:
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 2, 0, 0, 0)
        return (
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(bytes(raw), 6))
            + chunk(b"IEND", b"")
        )


def _force_heat_color(force_n: float, vmax: float = 12.0) -> tuple[int, int, int]:
    """Map force (N) smoothly from cool slate (0 N) -> emerald (2-4 N) -> amber (6 N) -> crimson (>=10 N)."""
    v = max(0.0, float(force_n))
    if v < 0.15:
        return (236, 240, 245)
    t = min(1.0, v / max(1.0, vmax))
    if t < 0.30:
        u = t / 0.30
        return (int(190 - 140 * u), int(235 - 55 * u), int(205 - 120 * u))
    if t < 0.60:
        u = (t - 0.30) / 0.30
        return (int(50 + 195 * u), int(180 - 20 * u), int(85 - 55 * u))
    u = (t - 0.60) / 0.40
    return (int(245 - 35 * u), int(160 - 125 * u), int(30 + 15 * u))


def _decode_and_fit_rgb_ffmpeg(img_path: Path, bw: int, bh: int) -> bytes | None:
    """Decode & letterbox-scale any PNG/JPG to exact (bw, bh) rgb24 via system `ffmpeg`."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg or not img_path.is_file() or bw <= 0 or bh <= 0:
        return None
    vf = (
        f"scale={bw}:{bh}:force_original_aspect_ratio=decrease:flags=lanczos,"
        f"pad={bw}:{bh}:(ow-iw)/2:(oh-ih)/2:color=#181C24"
    )
    cmd = [
        ffmpeg,
        "-v",
        "error",
        "-i",
        str(img_path),
        "-vf",
        vf,
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=6.0, check=False)
        if proc.returncode == 0 and len(proc.stdout) == bw * bh * 3:
            return proc.stdout
    except Exception:
        pass
    return None


def _paste_fit(canvas: _Canvas, img_path: Path | None, box: tuple[int, int, int, int], label: str) -> None:
    x0, y0, x1, y1 = box
    canvas.box(x0, y0, x1, y1, fill=(24, 28, 36), outline=(85, 95, 112), width=2)
    hdr_h = 24
    canvas.rect(x0 + 2, y0 + 2, x1 - 2, y0 + hdr_h, (38, 46, 60))
    canvas.text(x0 + 8, y0 + 8, label[:88], (240, 245, 255), scale=1)
    ix0, iy0, ix1, iy1 = x0 + 3, y0 + hdr_h + 2, x1 - 3, y1 - 3
    bw, bh = ix1 - ix0 + 1, iy1 - iy0 + 1
    if img_path is not None:
        rgb = _decode_and_fit_rgb_ffmpeg(img_path, bw, bh)
        if rgb is not None:
            canvas.blit_rgb(ix0, iy0, bw, bh, rgb)
            return
    canvas.text(ix0 + bw // 2, iy0 + bh // 2 - 4, "(NO KEYFRAME AVAILABLE)", (150, 160, 175), scale=1, align="center")


def _find_round_image(trial_dir: Path, round_num: int, preference: tuple[str, ...]) -> Path | None:
    for suffix in preference:
        p = trial_dir / f"round_{round_num:02d}_{suffix}.png"
        if p.is_file():
            return p
    return None


def _extract_thumb_phalanges(rd: dict[str, Any]) -> tuple[dict[str, float], dict[str, float]]:
    """Return (probe_or_closure_3phal, post_lift_3phal) for Thumb ONLY."""
    arm = str(rd.get("arm") or "right")
    info = rd.get("info") or {}
    ps = info.get("probe_summary") if isinstance(info.get("probe_summary"), dict) else {}
    # For successful rescued grasps, surface the post-rescue probe report (what actually succeeded!)
    use_retry_pr = bool(info.get("held_ok") and ps.get("retried") and isinstance(ps.get("retry_probe_report"), dict))
    pr = (ps.get("retry_probe_report") if use_retry_pr else ps.get("probe_report")) or {}
    if not isinstance(pr, dict):
        pr = {}

    if isinstance(pr.get("thumb_phalanges_n"), dict):
        tp_probe = {k: round(float(pr["thumb_phalanges_n"].get(k, 0.0)), 2) for k in ("distal", "middle", "proximal")}
    else:
        clos = info.get("forces_at_closure") or {}
        t_tot = float(pr.get("thumb_force_n", clos.get("thumb", 0.0))) if isinstance(clos, dict) else 0.0
        tp_probe = {"distal": round(t_tot, 2), "middle": 0.0, "proximal": 0.0}

    pal = info.get("phalanges_after_lift")
    if not isinstance(pal, dict):
        pal = rd.get("left_phalanges") if arm == "left" else rd.get("right_phalanges")
    if isinstance(pal, dict) and isinstance(pal.get("thumb"), dict):
        tp_lift = {k: round(float(pal["thumb"].get(k, 0.0)), 2) for k in ("distal", "middle", "proximal")}
    else:
        f_map = rd.get("left_forces") if arm == "left" else rd.get("right_forces")
        t_lift = float((f_map or {}).get("thumb", 0.0))
        tp_lift = {"distal": round(t_lift, 2), "middle": 0.0, "proximal": 0.0}
    return tp_probe, tp_lift


def _extract_ff_phalanges(rd: dict[str, Any]) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """Return (probe_or_closure_12phal, post_lift_12phal) for Four-Fingers ONLY."""
    arm = str(rd.get("arm") or "right")
    info = rd.get("info") or {}
    ps = info.get("probe_summary") if isinstance(info.get("probe_summary"), dict) else {}
    # For successful rescued grasps, surface the post-rescue probe report (what actually succeeded!)
    use_retry_pr = bool(info.get("held_ok") and ps.get("retried") and isinstance(ps.get("retry_probe_report"), dict))
    pr = (ps.get("retry_probe_report") if use_retry_pr else ps.get("probe_report")) or {}
    if not isinstance(pr, dict):
        pr = {}

    ff_probe: dict[str, dict[str, float]] = {}
    if isinstance(pr.get("ff_phalanges_n"), dict):
        for f in FOUR_FINGER_NAMES:
            d = pr["ff_phalanges_n"].get(f) or {}
            ff_probe[f] = {k: round(float(d.get(k, 0.0)), 2) for k in ("tip", "mid", "prox")}
    else:
        clos = info.get("forces_at_closure") or {}
        ff_tot = pr.get("ff_forces_n") if isinstance(pr.get("ff_forces_n"), dict) else (clos if isinstance(clos, dict) else {})
        for f in FOUR_FINGER_NAMES:
            ff_probe[f] = {"tip": round(float(ff_tot.get(f, 0.0)), 2), "mid": 0.0, "prox": 0.0}

    ff_lift: dict[str, dict[str, float]] = {}
    pal = info.get("phalanges_after_lift")
    if not isinstance(pal, dict):
        pal = rd.get("left_phalanges") if arm == "left" else rd.get("right_phalanges")
    if isinstance(pal, dict) and any(isinstance(pal.get(f), dict) for f in FOUR_FINGER_NAMES):
        for f in FOUR_FINGER_NAMES:
            d = pal.get(f) or {}
            ff_lift[f] = {k: round(float(d.get(k, 0.0)), 2) for k in ("tip", "mid", "prox")}
    else:
        f_map = rd.get("left_forces") if arm == "left" else rd.get("right_forces")
        for f in FOUR_FINGER_NAMES:
            ff_lift[f] = {"tip": round(float((f_map or {}).get(f, 0.0)), 2), "mid": 0.0, "prox": 0.0}
    return ff_probe, ff_lift


_OBJ_LINE_RE = re.compile(r"^\s*-\s+([A-Za-z0-9_]+)")
_OBJ_POS_RE = re.compile(
    r"pos=\(\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*,\s*([+-]?\d+(?:\.\d+)?)\s*\)\s*cm"
)
_OBJ_TILT_RE = re.compile(r"tilt=(\d+(?:\.\d+)?)deg")


def parse_observable_scene_objects(status_summary: str) -> dict[str, dict[str, Any]]:
    """Parse raw observable 3D object poses/tilts from a round's `status_summary` text.

    Strictly observable (reads ONLY the raw sensor lines already shown to Planner; zero oracle flags).
    """
    objs: dict[str, dict[str, Any]] = {}
    if not status_summary:
        return objs
    for line in status_summary.splitlines():
        m_id = _OBJ_LINE_RE.match(line)
        if not m_id:
            continue
        oid = m_id.group(1)
        m_pos = _OBJ_POS_RE.search(line)
        if not m_pos:
            continue
        m_tilt = _OBJ_TILT_RE.search(line)
        objs[oid] = {
            "x_cm": float(m_pos.group(1)),
            "y_cm": float(m_pos.group(2)),
            "z_cm": float(m_pos.group(3)),
            "tilt_deg": float(m_tilt.group(1)) if m_tilt else None,
        }
    return objs


def detect_step_observable_disturbances(
    cur_summary: str,
    next_summary: str,
    *,
    target_oid: str,
    action: str,
) -> list[dict[str, Any]]:
    """Detect observable collateral knockovers or post-release toppling between round R and R+1.

    100% task-agnostic & oracle-free: compares raw 3D positions and tilts across consecutive observations.
    """
    if not cur_summary or not next_summary:
        return []
    cur_objs = parse_observable_scene_objects(cur_summary)
    nxt_objs = parse_observable_scene_objects(next_summary)
    if not cur_objs or not nxt_objs:
        return []

    disturbances: list[dict[str, Any]] = []
    for oid, cur in cur_objs.items():
        nxt = nxt_objs.get(oid)
        if nxt is None:
            continue
        dxy = math.hypot(nxt["x_cm"] - cur["x_cm"], nxt["y_cm"] - cur["y_cm"])
        ct = cur.get("tilt_deg")
        nt = nxt.get("tilt_deg")
        if oid != target_oid:
            tilt_jumped = ct is not None and nt is not None and nt >= 26.0 and (nt - ct) >= 15.0
            if dxy >= 3.5 or tilt_jumped:
                disturbances.append({
                    "kind": "collateral_disturbed",
                    "object_id": oid,
                    "dxy_cm": round(dxy, 1),
                    "tilt_before": round(ct, 1) if ct is not None else None,
                    "tilt_after": round(nt, 1) if nt is not None else None,
                })
        elif action == "place_object":
            if nt is not None and nt >= 26.0:
                disturbances.append({
                    "kind": "post_release_toppled",
                    "object_id": oid,
                    "dxy_cm": round(dxy, 1),
                    "tilt_before": round(ct, 1) if ct is not None else None,
                    "tilt_after": round(nt, 1),
                })
    return disturbances


def mine_failure_hotspots(rollouts: list[Any], top_k: int = 3) -> list[dict[str, Any]]:
    """Automatically mine the highest-failure (object_id, action) bottlenecks across sanitized rollouts.

    Strictly observable — ZERO privileged oracle flags. Separates first-attempt upright grasps from
    post-disturbance recovery retries so healthy INITIAL recipes are never mislabeled as low-yield traps,
    and flags unreachable/toppling/colliding placements accurately.
    """
    buckets: dict[tuple[str, str], dict[str, Any]] = {}
    for ro in rollouts:
        seen_in_rollout: set[tuple[str, str]] = set()
        obs_rounds = ro.observable_rounds
        for r_idx, rd in enumerate(obs_rounds):
            act = str(rd.get("action") or "")
            oid = str(rd.get("object_id") or "")
            if act not in ("grasp_object", "open_door", "close_door", "reorient_held", "place_object"):
                continue
            key = (oid, act)
            b = buckets.setdefault(
                key,
                {
                    "object_id": oid,
                    "action": act,
                    "attempts": 0,
                    "successes": 0,
                    "failures": 0,
                    "initial_attempts": 0,
                    "initial_successes": 0,
                    "recovery_attempts": 0,
                    "recovery_successes": 0,
                    "vetoes": 0,
                    "retries": 0,
                    "rescues": 0,
                    "violations": collections.Counter(),
                    "place_issues": collections.Counter(),
                    "events": [],
                },
            )
            info = rd.get("info") or {}
            ps = info.get("probe_summary") if isinstance(info.get("probe_summary"), dict) else {}
            cur_summary = str(rd.get("status_summary") or "")
            nxt_summary = (
                str(obs_rounds[r_idx + 1].get("status_summary") or "")
                if r_idx + 1 < len(obs_rounds)
                else str(getattr(ro, "final_status_summary", "") or "")
            )
            cur_objs = parse_observable_scene_objects(cur_summary)
            cur_tilt = (cur_objs.get(oid) or {}).get("tilt_deg")
            disturbances = detect_step_observable_disturbances(
                cur_summary, nxt_summary, target_oid=oid, action=act
            )

            if act == "grasp_object":
                is_initial = (key not in seen_in_rollout) and (cur_tilt is None or float(cur_tilt) < 30.0)
            else:
                is_initial = key not in seen_in_rollout
            seen_in_rollout.add(key)

            b["attempts"] += 1
            if is_initial:
                b["initial_attempts"] += 1
            else:
                b["recovery_attempts"] += 1

            ok = False
            if act == "grasp_object":
                ok = bool(info.get("held_ok"))
            elif act in ("open_door", "close_door"):
                dr = info.get("door_result") or {}
                ok = bool(dr.get("opened") or dr.get("closed") or (dr.get("door_joint_rad") is not None and not info.get("verify_rejected")))
            elif act == "place_object":
                ik_unreach = bool(info.get("ik_unreachable")) or info.get("released") is False
                if ik_unreach:
                    b["place_issues"]["ik_unreachable"] += 1
                for dist in disturbances:
                    b["place_issues"][dist["kind"]] += 1
                ok = (
                    not bool(info.get("verify_rejected") or info.get("grasp_lost"))
                    and not ik_unreach
                    and not bool(disturbances)
                )
            else:
                ok = not bool(info.get("verify_rejected") or info.get("grasp_lost"))

            if ok:
                b["successes"] += 1
                if is_initial:
                    b["initial_successes"] += 1
                else:
                    b["recovery_successes"] += 1
            else:
                b["failures"] += 1
            if info.get("aborted_before_lift"):
                b["vetoes"] += 1
            if ps.get("retried"):
                b["retries"] += 1
                if ps.get("rescue_success"):
                    b["rescues"] += 1
            for v in ps.get("violations") or []:
                b["violations"][str(v).split("(")[0]] += 1

            b["events"].append({
                "rollout_id": ro.rollout_id,
                "trial_dir": ro.trial_dir,
                "round": int(rd.get("round") or 0),
                "arm": str(rd.get("arm") or "right"),
                "ok": ok,
                "is_initial": is_initial,
                "veto": bool(info.get("aborted_before_lift")),
                "retried": bool(ps.get("retried")),
                "disturbances": disturbances,
                "rd": rd,
            })

    ranked: list[dict[str, Any]] = []
    for b in buckets.values():
        att = max(1, b["attempts"])
        sr = b["successes"] / att
        init_att = b["initial_attempts"]
        init_sr = (b["initial_successes"] / init_att) if init_att > 0 else sr
        rec_att = b["recovery_attempts"]
        rec_sr = (b["recovery_successes"] / rec_att) if rec_att > 0 else 1.0

        if b["action"] == "grasp_object" and init_att >= 4:
            low_yield_trap = init_sr < 0.30
            recovery_only_trap = (init_sr >= 0.60) and (rec_att >= 4) and (rec_sr < 0.30)
        else:
            low_yield_trap = b["attempts"] >= 4 and sr < 0.30
            recovery_only_trap = False

        # Prioritize true initial/placement bottlenecks ahead of secondary recovery-only retries
        priority = b["failures"] * (1.15 - sr)
        if b["action"] == "place_object" and b["failures"] > 0:
            priority *= 1.5
        elif recovery_only_trap:
            priority *= 0.65

        ranked.append({
            "object_id": b["object_id"],
            "action": b["action"],
            "attempts": b["attempts"],
            "successes": b["successes"],
            "failures": b["failures"],
            "success_rate": round(sr, 3),
            "initial_attempts": init_att,
            "initial_successes": b["initial_successes"],
            "initial_success_rate": round(init_sr, 3),
            "recovery_attempts": rec_att,
            "recovery_successes": b["recovery_successes"],
            "recovery_success_rate": round(rec_sr, 3) if rec_att > 0 else None,
            "vetoes": b["vetoes"],
            "retries": b["retries"],
            "rescues": b["rescues"],
            "violations": dict(b["violations"]),
            "place_issues": dict(b["place_issues"]),
            "low_yield_trap": low_yield_trap,
            "recovery_only_trap": recovery_only_trap,
            "priority": round(priority, 2),
            "events": b["events"],
        })

    ranked.sort(key=lambda x: (-x["priority"], x["success_rate"], -x["attempts"]))
    return ranked[: max(1, int(top_k))]


def _pick_representative_events(hotspot: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Pick (worst_failure_event, best_winner_event) for a hotspot."""
    evts = hotspot.get("events") or []
    fails = [e for e in evts if not e["ok"]]
    wins = [e for e in evts if e["ok"]]

    def _fail_score(e: dict[str, Any]) -> tuple[int, int]:
        td = Path(e["trial_dir"])
        has_img = int(_find_round_image(td, e["round"], ("probe_contact", "pregrasp_wrist", "planner", "view0")) is not None)
        ps = ((e["rd"].get("info") or {}).get("probe_summary") or {})
        n_v = len(ps.get("violations") or [])
        return (has_img, n_v)

    def _win_score(e: dict[str, Any]) -> tuple[int, float]:
        td = Path(e["trial_dir"])
        has_img = int(_find_round_image(td, e["round"], ("pregrasp_wrist", "probe_contact", "planner", "view0")) is not None)
        lift = float((e["rd"].get("info") or {}).get("z_lifted_cm") or 0.0)
        return (has_img, lift)

    fail_ev = max(fails, key=_fail_score) if fails else None
    win_ev = max(wins, key=_win_score) if wins else None
    return fail_ev, win_ev


def _render_planner_sheet_png(rollouts: list[Any], hotspots: list[dict[str, Any]]) -> bytes:
    W, H = 1280, 680
    cv = _Canvas(W, H, (248, 250, 252))

    top_h = hotspots[0] if hotspots else None
    title = (
        f"PLANNER MACRO HOTSPOT | {top_h['action']}({top_h['object_id']}) "
        f"SR={top_h['successes']}/{top_h['attempts']} ({top_h['success_rate']*100:.0f}%)"
        if top_h
        else "PLANNER MACRO DIAGNOSTIC"
    )
    cv.rect(0, 0, W - 1, 42, (22, 33, 62))
    cv.text(16, 14, title[:102], (255, 255, 255), scale=2)

    fail_ev, win_ev = _pick_representative_events(top_h) if top_h else (None, None)
    fail_img = _find_round_image(Path(fail_ev["trial_dir"]), fail_ev["round"], ("planner", "view0")) if fail_ev else None
    win_img = _find_round_image(Path(win_ev["trial_dir"]), win_ev["round"], ("planner", "view0")) if win_ev else None
    _paste_fit(
        cv,
        fail_img,
        (16, 56, 632, 380),
        f"FAILURE: {fail_ev['rollout_id']} R{fail_ev['round']} ({top_h['action']})" if fail_ev and top_h else "FAILURE SCENE",
    )
    _paste_fit(
        cv,
        win_img,
        (648, 56, 1264, 380),
        f"SUCCESS: {win_ev['rollout_id']} R{win_ev['round']} ({top_h['action']})" if win_ev and top_h else "NO SUCCESS YET",
    )

    # Bottom panel: Macro Contact-Retention & Action Timeline across rollouts (ZERO private finger forces!)
    cv.box(16, 396, 1264, 664, fill=(255, 255, 255), outline=(190, 200, 215), width=2)
    cv.text(
        28,
        406,
        "MACRO ROUND TIMELINE (GREEN=G+ HELD | BLUE=PL PLACE | RED=G- FAIL | ORG=GV VETO | PURP=RO | GRAY=OTHER)",
        (30, 41, 59),
        scale=1,
    )
    y = 432
    max_rounds = max((len(r.observable_rounds) for r in rollouts), default=1)
    cell_w = max(18, min(46, int(1050 / max(1, max_rounds))))
    for ro in rollouts[:8]:
        cv.text(28, y + 7, ro.rollout_id[:20], (51, 65, 85), scale=1)
        x = 186
        for rd in ro.observable_rounds:
            act = str(rd.get("action") or "")
            inf = rd.get("info") or {}
            if act == "grasp_object":
                if inf.get("held_ok"):
                    col, ch = (34, 197, 94), "G+"
                elif inf.get("aborted_before_lift"):
                    col, ch = (249, 115, 22), "GV"
                else:
                    col, ch = (239, 68, 68), "G-"
            elif act == "place_object":
                col, ch = (59, 130, 246), "PL"
            elif act in ("open_door", "close_door"):
                col, ch = (14, 165, 233), "DR"
            elif act == "reorient_held":
                col, ch = (168, 85, 247), "RO"
            else:
                col, ch = (148, 163, 184), act[:2].upper()
            cv.rect(x, y, x + cell_w - 3, y + 21, col)
            if cell_w >= 20:
                cv.text(x + (cell_w - 3) // 2, y + 7, ch, (255, 255, 255), scale=1, align="center")
            x += cell_w
        y += 28

    return cv.to_png_bytes()


def _render_thumb_sheet_png(hotspots: list[dict[str, Any]]) -> bytes:
    """STRICTLY THUMB-PRIVATE Visuo-Tactile Sheet (3-Phalange Heatmap + Retention Strip; ZERO 4F data!)."""
    if not hotspots:
        return b""
    top_h = next((h for h in hotspots if h.get("action") == "grasp_object"), hotspots[0])
    W, H = 1280, 720
    cv = _Canvas(W, H, (248, 250, 252))

    if top_h.get("low_yield_trap"):
        trap_s = " [LOW-YIELD <30%]"
    elif top_h.get("recovery_only_trap"):
        trap_s = " [1ST-TRY OK, RECOVERY ONLY]"
    else:
        trap_s = ""
    cv.rect(0, 0, W - 1, 42, (127, 29, 29))
    hdr = f"THUMB PRIVATE VISUO-TACTILE | {top_h['object_id']} {top_h['successes']}/{top_h['attempts']} ({top_h['success_rate']*100:.0f}%){trap_s}"
    cv.text(16, 14, hdr[:102], (255, 255, 255), scale=2)

    fail_ev, win_ev = _pick_representative_events(top_h)
    fail_img = _find_round_image(Path(fail_ev["trial_dir"]), fail_ev["round"], ("probe_contact_thumb", "pregrasp_wrist_thumb", "probe_contact", "pregrasp_wrist", "view0")) if fail_ev else None
    win_img = _find_round_image(Path(win_ev["trial_dir"]), win_ev["round"], ("pregrasp_wrist_thumb", "probe_contact_thumb", "pregrasp_wrist", "probe_contact", "view0")) if win_ev else None

    _paste_fit(
        cv,
        fail_img,
        (16, 56, 616, 376),
        f"FAIL WRIST/PROBE: {fail_ev['rollout_id']} R{fail_ev['round']}" if fail_ev else "FAIL WRIST CLOSE-UP",
    )
    _paste_fit(
        cv,
        win_img,
        (16, 390, 616, 704),
        f"WIN WRIST/PROBE: {win_ev['rollout_id']} R{win_ev['round']}" if win_ev else "NO WINNING GRASP IN GROUP",
    )

    # Top-right: 3-Phalange Thumb Anatomical Contact Heatmap (Distal / Middle / Proximal)
    cv.box(632, 56, 1264, 344, fill=(255, 255, 255), outline=(190, 200, 215), width=2)
    cv.text(648, 68, "THUMB 3-PHALANGE HEATMAP (PROBE/CLOSURE VS POST-LIFT, N)", (30, 41, 59), scale=1)
    cols = ["DISTAL (TIP)", "MIDDLE", "PROXIMAL"]
    col_keys = ["distal", "middle", "proximal"]
    cx0, cw, ch = 824, 142, 44
    for ci, cname in enumerate(cols):
        cv.text(cx0 + ci * cw + (cw - 8) // 2, 94, cname, (71, 85, 105), scale=1, align="center")

    rows_data: list[tuple[str, dict[str, float]]] = []
    if fail_ev:
        fp_p, fp_l = _extract_thumb_phalanges(fail_ev["rd"])
        rows_data.append((f"FAIL PROBE R{fail_ev['round']}", fp_p))
        rows_data.append(("FAIL AFTER-LIFT", fp_l))
    if win_ev:
        wp_p, wp_l = _extract_thumb_phalanges(win_ev["rd"])
        rows_data.append((f"WIN PROBE R{win_ev['round']}", wp_p))
        rows_data.append(("WIN AFTER-LIFT", wp_l))

    ry = 114
    for rlabel, pdict in rows_data:
        cv.text(646, ry + 18, rlabel[:26], (30, 41, 59), scale=1)
        for ci, ck in enumerate(col_keys):
            val = float(pdict.get(ck, 0.0))
            col = _force_heat_color(val, vmax=12.0)
            x0 = cx0 + ci * cw
            cv.box(x0, ry, x0 + cw - 10, ry + ch - 4, fill=col, outline=(120, 130, 145), width=1)
            txt_col = (255, 255, 255) if val >= 6.5 else (15, 23, 42)
            cv.text(x0 + (cw - 10) // 2, ry + 14, f"{val:.2f}N", txt_col, scale=2, align="center")
        ry += ch + 8

    # Bottom-right: Thumb Force-Retention & Parameter Strip across hotspot attempts
    cv.box(632, 358, 1264, 704, fill=(255, 255, 255), outline=(190, 200, 215), width=2)
    cv.text(
        646,
        368,
        "ATTEMPTS: THUMB CLOSURE(GRAY) -> LIFT(GRN=HELD/RED=SLIP/ORG=VETO)",
        (30, 41, 59),
        scale=1,
    )
    evts = top_h.get("events") or []
    sample_evts = ([win_ev] if win_ev else []) + [e for e in evts if e is not win_ev][:7]
    by = 394
    max_f = 18.0
    for ev in sample_evts[:8]:
        rd = ev["rd"]
        tp_p, tp_l = _extract_thumb_phalanges(rd)
        f_clos = sum(tp_p.values())
        f_lift = sum(tp_l.values())
        neg = rd.get("negotiation") or {}
        th = neg.get("thumb") or {}
        fp = neg.get("fine_params") or {}
        ps = ((rd.get("info") or {}).get("probe_summary") or {}) if isinstance((rd.get("info") or {}).get("probe_summary"), dict) else {}
        rev = ps.get("revised_params") if (ps.get("retried") and isinstance(ps.get("revised_params"), dict)) else {}
        d_eff = rev.get("grasp_depth_cm", fp.get("grasp_depth_cm"))
        f_eff = rev.get("clamp_force_n", th.get("clamp_force_n"))
        o_eff = rev.get("thumb_opposition_deg", th.get("thumb_opposition_deg"))
        r_eff = rev.get("rim_angle_deg", fp.get("rim_angle_deg"))
        r_mark = "*" if rev else ""
        tag = ("HELD" if ev["ok"] else ("VETO" if ev["veto"] else "SLIP")) + r_mark
        lbl = f"{ev['rollout_id'][:7]} R{ev['round']:02d} d={d_eff} F={f_eff} o={o_eff} r={r_eff}"
        cv.text(646, by + 7, lbl[:50], (30, 41, 59), scale=1)
        bx0 = 964
        bw_max = 175
        w_c = int(min(1.0, f_clos / max_f) * bw_max)
        w_l = int(min(1.0, f_lift / max_f) * bw_max)
        cv.rect(bx0, by + 1, bx0 + max(2, w_c), by + 10, (100, 116, 139))
        l_col = (34, 197, 94) if ev["ok"] else ((249, 115, 22) if ev["veto"] else (239, 68, 68))
        cv.rect(bx0, by + 13, bx0 + max(2, w_l), by + 22, l_col)
        cv.text(bx0 + bw_max + 8, by + 8, f"{f_clos:.1f}->{f_lift:.1f} {tag}", l_col, scale=1)
        by += 36

    return cv.to_png_bytes()


def _render_four_finger_sheet_png(hotspots: list[dict[str, Any]]) -> bytes:
    """STRICTLY FOUR-FINGER-PRIVATE Visuo-Tactile Sheet (4x3 Matrix + Load Balance; ZERO Thumb data!)."""
    if not hotspots:
        return b""
    top_h = next((h for h in hotspots if h.get("action") == "grasp_object"), hotspots[0])
    W, H = 1280, 720
    cv = _Canvas(W, H, (248, 250, 252))

    if top_h.get("low_yield_trap"):
        trap_s = " [LOW-YIELD <30%]"
    elif top_h.get("recovery_only_trap"):
        trap_s = " [1ST-TRY OK, RECOVERY ONLY]"
    else:
        trap_s = ""
    cv.rect(0, 0, W - 1, 42, (15, 76, 129))
    hdr = f"FOUR-FINGER PRIVATE VISUO-TACTILE | {top_h['object_id']} {top_h['successes']}/{top_h['attempts']} ({top_h['success_rate']*100:.0f}%){trap_s}"
    cv.text(16, 14, hdr[:102], (255, 255, 255), scale=2)

    fail_ev, win_ev = _pick_representative_events(top_h)
    fail_img = _find_round_image(Path(fail_ev["trial_dir"]), fail_ev["round"], ("probe_contact_4f", "pregrasp_wrist_4f", "probe_contact", "pregrasp_wrist", "view0")) if fail_ev else None
    win_img = _find_round_image(Path(win_ev["trial_dir"]), win_ev["round"], ("pregrasp_wrist_4f", "probe_contact_4f", "pregrasp_wrist", "probe_contact", "view0")) if win_ev else None

    _paste_fit(
        cv,
        fail_img,
        (16, 56, 616, 376),
        f"FAIL WRIST/PROBE: {fail_ev['rollout_id']} R{fail_ev['round']}" if fail_ev else "FAIL WRIST CLOSE-UP",
    )
    _paste_fit(
        cv,
        win_img,
        (16, 390, 616, 704),
        f"WIN WRIST/PROBE: {win_ev['rollout_id']} R{win_ev['round']}" if win_ev else "NO WINNING GRASP IN GROUP",
    )

    # Top-right: 4x3 Anatomical Phalange Contact Matrix (FAIL Probe vs WIN Lift/Probe)
    cv.box(632, 56, 1264, 362, fill=(255, 255, 255), outline=(190, 200, 215), width=2)
    cv.text(646, 66, "4X3 PHALANGE MATRIX (I/M/R/L X TIP/MID/PROX, N) - LEFT: FAIL PROBE | RIGHT: WIN LIFT", (30, 41, 59), scale=1)

    def _draw_4x3(ox: int, oy: int, title_s: str, mat: dict[str, dict[str, float]] | None) -> None:
        cv.text(ox, oy, title_s[:42], (51, 65, 85), scale=1)
        cw, ch = 74, 46
        for ci, pk in enumerate(("TIP", "MID", "PROX")):
            cv.text(ox + 60 + ci * cw + (cw - 6) // 2, oy + 18, pk, (71, 85, 105), scale=1, align="center")
        for ri, fn in enumerate(FOUR_FINGER_NAMES):
            ry = oy + 34 + ri * (ch + 5)
            cv.text(ox + 2, ry + 18, fn[:5].upper(), (30, 41, 59), scale=1)
            fvals = (mat or {}).get(fn) or {}
            for ci, pk in enumerate(("tip", "mid", "prox")):
                val = float(fvals.get(pk, 0.0))
                col = _force_heat_color(val, vmax=12.0)
                x0 = ox + 58 + ci * cw
                cv.box(x0, ry, x0 + cw - 6, ry + ch - 4, fill=col, outline=(120, 130, 145), width=1)
                tcol = (255, 255, 255) if val >= 6.5 else (15, 23, 42)
                cv.text(x0 + (cw - 6) // 2, ry + 17, f"{val:.1f}N", tcol, scale=1, align="center")

    fail_p = _extract_ff_phalanges(fail_ev["rd"])[0] if fail_ev else None
    win_l = _extract_ff_phalanges(win_ev["rd"])[1] if win_ev else None
    _draw_4x3(646, 90, f"FAIL PROBE R{fail_ev['round']}" if fail_ev else "FAIL PROBE", fail_p)
    _draw_4x3(958, 90, f"WIN AFTER-LIFT R{win_ev['round']}" if win_ev else "WIN AFTER-LIFT (NONE)", win_l)

    # Bottom-right: Four-Finger Load Balance & Spread/Preload Strip
    cv.box(632, 376, 1264, 704, fill=(255, 255, 255), outline=(190, 200, 215), width=2)
    cv.text(
        646,
        386,
        "ATTEMPTS: 4F CLOSURE I/M/R/L(N) + SPREAD(S) + PRELOAD(P) | BARS=I/M/R/L -> LIFT SUM",
        (30, 41, 59),
        scale=1,
    )
    evts = top_h.get("events") or []
    sample_evts = ([win_ev] if win_ev else []) + [e for e in evts if e is not win_ev][:7]
    by = 412
    for ev in sample_evts[:8]:
        rd = ev["rd"]
        ff_p, ff_l = _extract_ff_phalanges(rd)
        c_vec = [round(sum(ff_p[f].values()), 1) for f in FOUR_FINGER_NAMES]
        l_sum = round(sum(sum(ff_l[f].values()) for f in FOUR_FINGER_NAMES), 1)
        fp = (rd.get("negotiation") or {}).get("fine_params") or {}
        ps = ((rd.get("info") or {}).get("probe_summary") or {}) if isinstance((rd.get("info") or {}).get("probe_summary"), dict) else {}
        rev = ps.get("revised_params") if (ps.get("retried") and isinstance(ps.get("revised_params"), dict)) else {}
        s_eff = rev.get("finger_spread_deg", fp.get("finger_spread_deg"))
        p_eff = rev.get("preload_bump_deg", fp.get("preload_bump_deg"))
        r_mark = "*" if rev else ""
        tag = ("HELD" if ev["ok"] else ("VETO" if ev["veto"] else "SLIP")) + r_mark
        tcol = (34, 197, 94) if ev["ok"] else ((249, 115, 22) if ev["veto"] else (239, 68, 68))
        c_str = "/".join(f"{v:.1f}" for v in c_vec)
        lbl = f"{ev['rollout_id'][:7]} R{ev['round']:02d} s={s_eff} p={p_eff} [{c_str}]"
        cv.text(646, by + 6, lbl[:61], (30, 41, 59), scale=1)
        bx = 1028
        fcols = [(37, 99, 235), (6, 182, 212), (245, 158, 11), (139, 92, 246)]
        for fi, val in enumerate(c_vec):
            bw = int(min(1.0, val / 14.0) * 32)
            cv.rect(bx + fi * 36, by + 2, bx + fi * 36 + max(2, bw), by + 18, fcols[fi])
        cv.text(1176, by + 6, f"L={l_sum:.0f} {tag}", tcol, scale=1)
        by += 35

    return cv.to_png_bytes()


def build_role_hotspot_diagnostics(
    rollouts: list[Any],
    *,
    out_dir: Path | None = None,
    top_k: int = 3,
) -> dict[str, Any]:
    """Mine failure hotspots & build strictly role-partitioned Visuo-Tactile Diagnostic packages.

    Returns:
      {
        "hotspots": [...],
        "planner": {"text": ..., "images_png": [...], "image_paths": [...]},
        "thumb": {"text": ..., "images_png": [...], "image_paths": [...]},
        "four_fingers": {"text": ..., "images_png": [...], "image_paths": [...]},
      }
    """
    hotspots = mine_failure_hotspots(rollouts, top_k=top_k)

    def _fmt_role_hotspot_text(role: str) -> str:
        if not hotspots:
            return "No manipulation failure hotspots detected."
        lines = ["【Mined Failure Hotspots & Anti-Survivor-Bias Audit】"]
        for idx, h in enumerate(hotspots, 1):
            init_att = int(h.get("initial_attempts") or 0)
            init_ok = int(h.get("initial_successes") or 0)
            init_pct = (100.0 * init_ok / init_att) if init_att > 0 else (h["success_rate"] * 100.0)
            rec_att = int(h.get("recovery_attempts") or 0)
            rec_ok = int(h.get("recovery_successes") or 0)

            if h["low_yield_trap"] and h["rescues"] >= 2:
                trap = (
                    f"  *** LOW-YIELD INITIAL BAND (<30% success) WITH {h['rescues']} REAL ONLINE RESCUES: "
                    "Do NOT keep the failing INITIAL parameters AND do NOT delete the section into vague prose "
                    "('no fixed recipe')! Instead, DISTILL the consistent winning `RESCUE_EXECUTED_*` parameters "
                    "(marked `*` on the PNG) directly into a CONCRETE, EXECUTABLE Phase-1 starting recipe! ***"
                )
            elif h["low_yield_trap"]:
                trap = (
                    "  *** LOW-YIELD TRAP (<30% success): DO NOT preserve this failing parameter band as a 'golden recipe' "
                    "just because 1-2 lucky trials succeeded! Grade its parent section as `misleading` or `wrong` and replace "
                    "it with a CONCRETE, EXECUTABLE, structurally stronger physical recipe (NEVER leave vague 'no fixed recipe' prose)! ***"
                )
            elif h.get("recovery_only_trap"):
                trap = (
                    f"  *** FIRST-ATTEMPT INITIAL RECIPE IS HIGH-YIELD ({init_ok}/{init_att} = {init_pct:.0f}%) — PRESERVE IT 100%! "
                    f"Failures occurred ONLY during post-disturbance / fallen recovery retries ({rec_ok}/{rec_att}). "
                    "Refine recovery/upstream placement ONLY; NEVER overwrite or degrade the working INITIAL recipe! ***"
                )
            else:
                trap = ""
            # Filter probe violations strictly by role privacy!
            raw_v = h.get("violations") or {}
            p_issues = h.get("place_issues") or {}
            if role == "planner":
                extra_p = f" place_issues={p_issues}" if p_issues else ""
                v_str = f"vetoes={h['vetoes']} retries={h['retries']} rescues={h['rescues']}{extra_p}"
            elif role == "thumb":
                th_v = {
                    k: v for k, v in raw_v.items()
                    if any(tok in k for tok in ("thumb", "prelift_object"))
                }
                v_str = f"thumb_probe_violations={th_v} vetoes={h['vetoes']} rescues={h['rescues']}/{h['retries']}"
            else:
                ff_v = {
                    k: v for k, v in raw_v.items()
                    if any(tok in k for tok in ("ff_", "4f", "prelift_object"))
                }
                v_str = f"4F_probe_violations={ff_v} vetoes={h['vetoes']} rescues={h['rescues']}/{h['retries']}"

            split_s = f" [1st_try={init_ok}/{init_att} ({init_pct:.0f}%), retry/recovery={rec_ok}/{rec_att}]" if init_att > 0 else ""
            lines.append(
                f"  #{idx} {h['action']}({h['object_id']}): {h['successes']}/{h['attempts']} "
                f"({h['success_rate']*100:.1f}% overall){split_s} | {v_str}"
            )
            if trap:
                lines.append(trap)
        return "\n".join(lines)

    p_png = _render_planner_sheet_png(rollouts, hotspots)
    t_png = _render_thumb_sheet_png(hotspots)
    f_png = _render_four_finger_sheet_png(hotspots)

    p_paths: list[str] = []
    t_paths: list[str] = []
    f_paths: list[str] = []
    if out_dir is not None:
        diag_dir = Path(out_dir) / "diagnostics"
        diag_dir.mkdir(parents=True, exist_ok=True)
        for png, fname, plist in (
            (p_png, "planner_visuo_tactile.png", p_paths),
            (t_png, "thumb_visuo_tactile.png", t_paths),
            (f_png, "four_fingers_visuo_tactile.png", f_paths),
        ):
            if png:
                fp = diag_dir / fname
                fp.write_bytes(png)
                plist.append(str(fp))

    return {
        "hotspots": [{k: v for k, v in h.items() if k != "events"} for h in hotspots],
        "planner": {
            "text": _fmt_role_hotspot_text("planner"),
            "images_png": [p_png] if p_png else [],
            "image_paths": p_paths,
        },
        "thumb": {
            "text": _fmt_role_hotspot_text("thumb"),
            "images_png": [t_png] if t_png else [],
            "image_paths": t_paths,
        },
        "four_fingers": {
            "text": _fmt_role_hotspot_text("four_fingers"),
            "images_png": [f_png] if f_png else [],
            "image_paths": f_paths,
        },
    }
