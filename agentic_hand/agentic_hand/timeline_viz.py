"""Lightweight, zero-dependency Tactile Force Timeline plotter (pure Python PNG, ~15 KB).

Aligned 1-to-1 with every decision round (`round_01_view0.png .. round_NN_view0.png`)
and its timestamp so the user can directly preview `tactile_timeline.png` in any
IDE / image viewer and compare with the vision frames.
"""

from __future__ import annotations

import ast
import json
import math
import re
import struct
import zlib
from pathlib import Path
from typing import Any

_FINGER_STYLES = [
    ("R-Thumb", "right", "thumb", (214, 39, 40), 3, False),
    ("R-Index", "right", "index", (31, 119, 180), 2, False),
    ("R-Mid", "right", "middle", (23, 190, 207), 2, False),
    ("R-Ring", "right", "ring", (255, 127, 14), 2, False),
    ("R-Lit", "right", "little", (148, 103, 189), 2, False),
    ("L-Thumb", "left", "thumb", (44, 160, 44), 2, True),
    ("L-4F", "left", "_four_sum", (110, 118, 129), 2, True),
]

# Crisp 5x7 bitmap font (uppercase, lowercase, digits, punctuation)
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
    "K": ("#...#", "#..#.", "#.#..", "##...", "#.#..", "#..#.", "#...#"),
    "L": ("#....", "#....", "#....", "#....", "#....", "#....", "#####"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#", "#...#", "#...#"),
    "O": (".###.", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "P": ("####.", "#...#", "#...#", "####.", "#....", "#....", "#...."),
    "R": ("####.", "#...#", "#...#", "####.", "#.#..", "#..#.", "#...#"),
    "S": (".####", "#....", "#....", ".###.", "....#", "....#", "####."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#...#", "#...#", "#...#", "#...#", "#...#", "#...#", ".###."),
    "V": ("#...#", "#...#", "#...#", "#...#", "#...#", ".#.#.", "..#.."),
    "W": ("#...#", "#...#", "#...#", "#...#", "#.#.#", "##.##", "#...#"),
    "X": ("#...#", "#...#", ".#.#.", "..#..", ".#.#.", "#...#", "#...#"),
    "Y": ("#...#", "#...#", ".#.#.", "..#..", "..#..", "..#..", "..#.."),
    "-": (".....", ".....", ".....", "#####", ".....", ".....", "....."),
    ".": (".....", ".....", ".....", ".....", ".....", "..#..", "..#.."),
    ":": (".....", "..#..", "..#..", ".....", "..#..", "..#..", "....."),
    "|": ("..#..", "..#..", "..#..", "..#..", "..#..", "..#..", "..#.."),
    "(": ("...#.", "..#..", ".#...", ".#...", ".#...", "..#..", "...#."),
    ")": (".#...", "..#..", "...#.", "...#.", "...#.", "..#..", ".#..."),
    "=": (".....", ".....", "#####", ".....", "#####", ".....", "....."),
    "/": ("....#", "...#.", "...#.", "..#..", ".#...", ".#...", "#...."),
    "_": (".....", ".....", ".....", ".....", ".....", ".....", "#####"),
    "s": (".....", ".....", ".####", "#....", ".###.", "....#", "####."),
}


class _Canvas:
    def __init__(self, w: int, h: int, bg: tuple[int, int, int] = (255, 255, 255)) -> None:
        self.w = w
        self.h = h
        self.buf = bytearray(bytes(bg) * (w * h))

    def px(self, x: int, y: int, col: tuple[int, int, int]) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            i = (y * self.w + x) * 3
            self.buf[i] = col[0]
            self.buf[i + 1] = col[1]
            self.buf[i + 2] = col[2]

    def rect(self, x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int]) -> None:
        xa, xb = max(0, min(x0, x1)), min(self.w - 1, max(x0, x1))
        ya, yb = max(0, min(y0, y1)), min(self.h - 1, max(y0, y1))
        if xa > xb or ya > yb:
            return
        row = bytes(col) * (xb - xa + 1)
        for y in range(ya, yb + 1):
            start = (y * self.w + xa) * 3
            self.buf[start : start + len(row)] = row

    def circle(self, cx: int, cy: int, r: int, col: tuple[int, int, int]) -> None:
        r2 = r * r
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                if dx * dx + dy * dy <= r2:
                    self.px(cx + dx, cy + dy, col)

    def line(
        self, x0: float, y0: float, x1: float, y1: float, col: tuple[int, int, int], width: int = 1, dashed: bool = False
    ) -> None:
        dist = math.hypot(x1 - x0, y1 - y0)
        steps = max(1, int(dist * 1.5))
        r = max(0, width // 2)
        for s in range(steps + 1):
            if dashed and (int(s * dist / steps) // 6) % 2 == 1:
                continue
            t = s / steps
            x = int(round(x0 + (x1 - x0) * t))
            y = int(round(y0 + (y1 - y0) * t))
            if r == 0:
                self.px(x, y, col)
            else:
                for dy in range(-r, r + 1):
                    for dx in range(-r, r + 1):
                        if dx * dx + dy * dy <= r * r + 1:
                            self.px(x + dx, y + dy, col)

    def text(
        self, x: int, y: int, s: str, col: tuple[int, int, int], scale: int = 1, align: str = "left"
    ) -> None:
        char_w = 6 * scale
        total_w = len(s) * char_w - scale
        if align == "center":
            x -= total_w // 2
        elif align == "right":
            x -= total_w
        for idx, ch in enumerate(s):
            glyph = _FONT5X7.get(ch) or _FONT5X7.get(ch.upper()) or _FONT5X7[" "]
            gx = x + idx * char_w
            for row_i, row in enumerate(glyph):
                for col_i, bit in enumerate(row):
                    if bit == "#":
                        if scale == 1:
                            self.px(gx + col_i, y + row_i, col)
                        else:
                            self.rect(
                                gx + col_i * scale,
                                y + row_i * scale,
                                gx + (col_i + 1) * scale - 1,
                                y + (row_i + 1) * scale - 1,
                                col,
                            )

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
        return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")


def _parse_forces_from_summary(text: str, prefix: str) -> dict[str, float]:
    m = re.search(rf"{re.escape(prefix)}\s*(\{{[^}}]+\}})", text)
    if not m:
        return {}
    try:
        d = ast.literal_eval(m.group(1))
        if isinstance(d, dict):
            return {str(k): float(v) for k, v in d.items()}
    except Exception:
        pass
    return {}


def _load_trial_records(trial_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    result_path = trial_dir / "result.json"
    result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}

    rows_by_round: dict[int, dict[str, Any]] = {}
    jsonl_path = trial_dir / "trace.jsonl"
    json_path = trial_dir / "trace.json"

    if jsonl_path.is_file():
        for line in jsonl_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            rnd = int(rec.get("round", 0))
            if rnd <= 0:
                continue
            entry = rows_by_round.setdefault(
                rnd,
                {"round": rnd, "action": "", "wall_s": None, "sim_time_s": None, "right_forces": {}, "left_forces": {}, "status": {}},
            )
            if rec.get("kind") == "negotiation":
                ss = str(rec.get("status_summary") or "")
                rf = _parse_forces_from_summary(ss, "Right hand forces (N):")
                lf = _parse_forces_from_summary(ss, "Left hand forces (N):")
                if rf and not entry["right_forces"]:
                    entry["right_forces"] = rf
                if lf and not entry["left_forces"]:
                    entry["left_forces"] = lf
            elif rec.get("kind") == "execution":
                entry["action"] = str(rec.get("action") or entry["action"])
                entry["status"] = rec.get("status") or entry["status"]
                if rec.get("wall_s") is not None:
                    entry["wall_s"] = float(rec["wall_s"])
                if rec.get("sim_time_s") is not None:
                    entry["sim_time_s"] = float(rec["sim_time_s"])
                if rec.get("right_forces"):
                    entry["right_forces"] = {k: float(v) for k, v in rec["right_forces"].items()}
                if rec.get("left_forces"):
                    entry["left_forces"] = {k: float(v) for k, v in rec["left_forces"].items()}
                info = rec.get("info") or {}
                if info.get("bowl_forces"):
                    entry["right_forces"] = {k: float(v) for k, v in info["bowl_forces"].items()}
                elif info.get("forces_at_closure") and "right" in entry["action"]:
                    if sum(entry["right_forces"].values()) < 0.05:
                        entry["right_forces"] = {k: float(v) for k, v in info["forces_at_closure"].items()}
                if info.get("baguette_forces"):
                    entry["left_forces"] = {k: float(v) for k, v in info["baguette_forces"].items()}
    elif json_path.is_file():
        for rec in json.loads(json_path.read_text(encoding="utf-8")):
            rnd = int(rec.get("round", 0))
            if rnd <= 0:
                continue
            info = rec.get("info") or {}
            rows_by_round[rnd] = {
                "round": rnd,
                "action": str(rec.get("action") or ""),
                "wall_s": rec.get("wall_s"),
                "sim_time_s": rec.get("sim_time_s"),
                "right_forces": info.get("bowl_forces") or rec.get("right_forces") or {},
                "left_forces": info.get("baguette_forces") or rec.get("left_forces") or {},
                "status": rec.get("status") or {},
            }

    rows = [rows_by_round[k] for k in sorted(rows_by_round)]
    mtimes: dict[int, float] = {}
    for r in rows:
        p = trial_dir / f"round_{r['round']:02d}_view0.png"
        if p.is_file():
            mtimes[r["round"]] = p.stat().st_mtime
    t0_mtime = min(mtimes.values()) if mtimes else 0.0
    total_wall = float(result.get("wall_time_s") or 0.0)
    n_rows = max(1, len(rows))
    for i, r in enumerate(rows):
        if r["sim_time_s"] is not None:
            r["t_label"] = f"{r['sim_time_s']:.1f}s"
        elif r["wall_s"] is not None:
            r["t_label"] = f"{r['wall_s']:.0f}s"
        elif r["round"] in mtimes:
            r["t_label"] = f"{max(0.0, mtimes[r['round']] - t0_mtime):.0f}s"
        elif total_wall > 0:
            r["t_label"] = f"{(total_wall * i / max(1, n_rows - 1)):.0f}s"
        else:
            r["t_label"] = ""
    return rows, result


def render_tactile_timeline(
    trial_dir: str | Path,
    out_path: str | Path | None = None,
) -> Path | None:
    """Render a crisp tactile-only timeline PNG aligned 1-to-1 with `round_XX_view0.png`."""
    tdir = Path(trial_dir)
    rows, result = _load_trial_records(tdir)
    if not rows:
        return None

    out = Path(out_path) if out_path else (tdir / "tactile_timeline.png")
    W, H = 1200, 400
    pad_l, pad_r, chart_top, chart_bot = 74, 34, 96, 326
    plot_w = W - pad_l - pad_r
    chart_h = chart_bot - chart_top
    c = _Canvas(W, H, (255, 255, 255))

    seed = result.get("seed", "?")
    succ = bool(result.get("success", False))
    badge_txt = "PASS" if succ else "FAIL"
    badge_bg = (27, 138, 90) if succ else (201, 59, 59)
    title = f"TACTILE FORCES (N)  |  SEED={seed}  |  {len(rows)} ROUNDS"
    c.text(pad_l, 22, title, (26, 29, 36), scale=2)
    c.rect(W - pad_r - 82, 16, W - pad_r, 42, badge_bg)
    c.text(W - pad_r - 41, 22, badge_txt, (255, 255, 255), scale=2, align="center")

    # Legend
    leg_x = pad_l
    for label, _, _, col, sw, dashed in _FINGER_STYLES:
        c.line(leg_x, 66, leg_x + 24, 66, col, width=sw, dashed=dashed)
        c.text(leg_x + 30, 62, label, (74, 85, 104), scale=1)
        leg_x += 120

    n = len(rows)
    def rx(idx: int) -> float:
        return pad_l + plot_w * (0.5 if n <= 1 else idx / (n - 1))

    series_vals: dict[str, list[float]] = {}
    max_f = 5.0
    for label, side, fk, _, _, _ in _FINGER_STYLES:
        vals: list[float] = []
        for r in rows:
            fmap = r["right_forces"] if side == "right" else r["left_forces"]
            if fk == "_four_sum":
                v = sum(float(fmap.get(k, 0.0)) for k in ("index", "middle", "ring", "little"))
            else:
                v = float(fmap.get(fk, 0.0))
            vals.append(v)
            if v > max_f:
                max_f = v
        series_vals[label] = vals
    y_max = max(5.0, float(int((max_f + 4.99) // 5) * 5))

    def fy(val: float) -> float:
        return chart_bot - (max(0.0, min(y_max, val)) / y_max) * chart_h

    # Horizontal grid + Y ticks
    for t in range(5):
        val = y_max * t / 4
        y = int(round(fy(val)))
        c.line(pad_l, y, W - pad_r, y, (235, 238, 245), width=1)
        c.text(pad_l - 10, y - 4, f"{val:.0f}N", (113, 128, 150), scale=1, align="right")

    # Milestone vertical markers
    milestones = [
        ("door_open", "DOOR OPEN", (49, 130, 206)),
        ("baguette_in_bowl", "BAG IN", (214, 158, 46)),
        ("bowl_in_microwave", "IN MW", (128, 90, 213)),
        ("official_success", "SUCCESS", (27, 138, 90)),
    ]
    used_x: list[float] = []
    for key, mlabel, mcol in milestones:
        for i, r in enumerate(rows):
            if (r.get("status") or {}).get(key):
                mx = rx(i)
                c.line(mx, chart_top, mx, chart_bot, mcol, width=1, dashed=True)
                ly = chart_top + 6 + (14 if any(abs(mx - ux) < 75 for ux in used_x) else 0)
                used_x.append(mx)
                if mx > W - pad_r - 70:
                    c.text(int(mx) - 5, ly, mlabel, mcol, scale=1, align="right")
                else:
                    c.text(int(mx) + 5, ly, mlabel, mcol, scale=1)
                break

    # Curves
    for label, _, _, col, sw, dashed in _FINGER_STYLES:
        vals = series_vals[label]
        for i in range(n - 1):
            c.line(rx(i), fy(vals[i]), rx(i + 1), fy(vals[i + 1]), col, width=sw, dashed=dashed)
        for i, v in enumerate(vals):
            if v >= 0.3:
                c.circle(int(round(rx(i))), int(round(fy(v))), 3, col)

    # X axis (every round R1..RN + timestamp aligned with round_XX_view0.png)
    c.line(pad_l, chart_bot, W - pad_r, chart_bot, (180, 190, 205), width=2)
    for i, r in enumerate(rows):
        x = int(round(rx(i)))
        c.line(x, chart_bot, x, chart_bot + 6, (140, 150, 165), width=1)
        c.text(x, chart_bot + 14, f"R{r['round']}", (45, 55, 72), scale=1, align="center")
        if r["t_label"]:
            c.text(x, chart_bot + 29, r["t_label"], (113, 128, 150), scale=1, align="center")

    out.write_bytes(c.to_png_bytes())
    return out


render_vision_tactile_timeline = render_tactile_timeline
