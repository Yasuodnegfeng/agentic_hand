"""Layer 1: Sim-to-Real Aligned Perception Encoder.

1. Annotated Dual-View Image Composer:
   - Left view: ``cam_wrist_right`` (eye-in-hand wrist camera)
   - Right view: ``cam_chest`` / ``cam_stereo_left`` digitally cropped around
     the robot's own FK palm projection (zero privileged object pose!).
   - Overlays 3D->2D FK fingertip anchors ``T / I / M / R / L``; markers turn
     into highlighted solid circles when that finger's real contact sensor > threshold.
2. Zero-Privilege Structured Proprioception & Tactile Status Card:
   - Reports only encoder joint angles (deg), blocking/tracking delta, and
     15-phalange + palm contact forces (N).
"""

from __future__ import annotations

import base64
import io
import math
import struct
import zlib
from typing import Any

from .sdk_spec import (
    CONTACT_PHALANGES,
    FINGER_TIP_LABELS,
    FOUR_FINGER_JOINTS,
    FOUR_FINGER_NAMES,
    HardwareObservation,
    SHADOW_RIGHT_JOINT_SPECS,
    THUMB_JOINTS,
)

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover - fallback pure-Python PNG renderer
    Image = None  # type: ignore[assignment]
    ImageDraw = None  # type: ignore[assignment]

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]


def project_point_world_to_pixel(
    point_w: list[float] | tuple[float, float, float],
    cam_meta: dict[str, Any],
) -> tuple[int, int] | None:
    """Project a 3D world point (from robot FK) onto 2D image coordinates.

    Supports both standard pinhole intrinsics and Bench2Dex equidistant fisheye
    wrist camera models using calibrated camera extrinsics ``T_cam_from_world``
    (or ``extrinsic`` world-from-cam / cam-from-world convention).
    """
    extrinsic = cam_meta.get("extrinsic_cam_from_w")
    intrinsic = cam_meta.get("intrinsic")
    width = int(cam_meta.get("width", 640))
    height = int(cam_meta.get("height", 480))
    if extrinsic is None or intrinsic is None:
        return None

    px, py, pz = float(point_w[0]), float(point_w[1]), float(point_w[2])
    xc = extrinsic[0][0] * px + extrinsic[0][1] * py + extrinsic[0][2] * pz + extrinsic[0][3]
    yc = extrinsic[1][0] * px + extrinsic[1][1] * py + extrinsic[1][2] * pz + extrinsic[1][3]
    zc = extrinsic[2][0] * px + extrinsic[2][1] * py + extrinsic[2][2] * pz + extrinsic[2][3]
    if zc <= 0.01:
        return None

    model = str(cam_meta.get("camera_model", "pinhole")).lower()
    fx = float(intrinsic[0][0])
    fy = float(intrinsic[1][1])
    cx = float(intrinsic[0][2])
    cy = float(intrinsic[1][2])

    if model == "fisheye":
        r = math.hypot(xc, yc)
        if r < 1e-8:
            u, v = cx, cy
        else:
            theta = math.atan2(r, zc)
            coeffs = cam_meta.get("distortion_coefficients") or [0.0, 0.0, 0.0, 0.0]
            k1, k2, k3, k4 = (float(coeffs[i]) if i < len(coeffs) else 0.0 for i in range(4))
            t2 = theta * theta
            theta_d = theta * (1.0 + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
            scale = theta_d / r
            u = fx * (xc * scale) + cx
            v = fy * (yc * scale) + cy
    else:
        u = fx * (xc / zc) + cx
        v = fy * (yc / zc) + cy

    ui, vi = int(round(u)), int(round(v))
    if 0 <= ui < width and 0 <= vi < height:
        return ui, vi
    return None


def finger_total_forces(obs: HardwareObservation, arm: str = "right") -> dict[str, float]:
    from .sdk_spec import LEFT_CONTACT_PHALANGES

    cmap = LEFT_CONTACT_PHALANGES if arm == "left" else CONTACT_PHALANGES
    fmap = obs.left_phalange_forces_n if arm == "left" else obs.phalange_forces_n
    totals: dict[str, float] = {}
    for finger, links in cmap.items():
        per_link = fmap.get(finger, {})
        totals[finger] = sum(max(0.0, float(per_link.get(link, 0.0))) for link in links)
    return totals


def build_tactile_status_card(
    obs: HardwareObservation,
    contact_threshold_n: float = 0.02,
    last_receipt_summary: str = "",
) -> str:
    """Build the zero-privilege Structured Proprioception & Tactile Status Card."""
    totals = finger_total_forces(obs)
    lines = [
        f"=== 灵巧手本体与触觉状态卡 (决策轮次 #{obs.step_index} | 运行时间 {obs.sim_time_s:.2f}s) ===",
    ]
    if last_receipt_summary:
        lines.append(f"[上一轮执行回执] {last_receipt_summary}")

    px, py, pz = obs.palm_pose_w[:3]
    lines.append(
        f"[手掌 FK 位姿] 世界系位置=({px:.3f}, {py:.3f}, {pz:.3f}) m | 掌心接触力={obs.palm_force_n:.3f} N"
    )
    lines.append("")
    lines.append("[大拇指 (Thumb) 真实电机读数与三节触觉]")
    lines.append(_format_finger_line("thumb", THUMB_JOINTS, obs, totals["thumb"], contact_threshold_n))

    lines.append("")
    lines.append("[其余四指 (Four Fingers) 真实电机读数与三节触觉]")
    for finger in FOUR_FINGER_NAMES:
        lines.append(
            _format_finger_line(finger, FOUR_FINGER_JOINTS[finger], obs, totals[finger], contact_threshold_n)
        )

    active_fingers = [f for f, force in totals.items() if force >= contact_threshold_n]
    lines.append("")
    lines.append(
        f"[接触汇总] 当前有效接触手指数={len(active_fingers)} ({', '.join(active_fingers) if active_fingers else '全悬空未接触'})"
    )
    lines.append("=================================================================")
    return "\n".join(lines)


def _format_finger_line(
    finger: str,
    joint_names: tuple[str, ...],
    obs: HardwareObservation,
    total_force_n: float,
    threshold_n: float,
) -> str:
    tag, _ = FINGER_TIP_LABELS[finger]
    j_parts = []
    blocked_joints = []
    for jname in joint_names:
        cur = float(obs.joint_pos_deg.get(jname, 0.0))
        cmd = float(obs.last_commanded_deg.get(jname, cur))
        lo, hi = obs.joint_limits_deg.get(
            jname, (SHADOW_RIGHT_JOINT_SPECS[jname].min_deg, SHADOW_RIGHT_JOINT_SPECS[jname].max_deg)
        )
        j_parts.append(f"{jname}={cur:.1f}°(量程[{lo:.0f}°,{hi:.0f}°])")
        if abs(cmd - cur) >= 4.0 and total_force_n >= threshold_n:
            blocked_joints.append(f"{jname}目标{cmd:.0f}°实停{cur:.0f}°")

    links = CONTACT_PHALANGES[finger]
    p_forces = obs.phalange_forces_n.get(finger, {})
    d_f = float(p_forces.get(links[0], 0.0))
    m_f = float(p_forces.get(links[1], 0.0))
    p_f = float(p_forces.get(links[2], 0.0))

    if total_force_n >= threshold_n:
        status = f"【已接触! 合力 {total_force_n:.2f}N】(指尖={d_f:.2f}N, 中节={m_f:.2f}N, 近节={p_f:.2f}N)"
    else:
        status = "未接触 (0.00N)"
    block_note = f" | 受阻贴合提示: {', '.join(blocked_joints)}" if blocked_joints else ""
    return f"- [{tag} {finger}] 关节: {', '.join(j_parts)} | 触觉: {status}{block_note}"


def compose_annotated_dual_view_png(
    obs: HardwareObservation,
    *,
    arm: str = "right",
    wrist_cam_id: str = "cam_wrist_right",
    external_cam_id: str = "cam_chest",
    fallback_external_cam_id: str = "cam_stereo_left",
    crop_half_size_px: int = 170,
    panel_size_px: tuple[int, int] = (480, 480),
    contact_threshold_n: float = 0.02,
    focus_point_w: list[float] | tuple[float, float, float] | None = None,
    tactile_fingers: set[str] | tuple[str, ...] | list[str] | None = None,
) -> bytes:
    """Compose left (wrist) + right (FK-palm / target-focused cropped chest/stereo) annotated PNG.

    When `tactile_fingers` is supplied (e.g. `{"thumb"}` for Thumb Agent or `{"index","middle","ring","little"}`
    for Four-Finger Agent), ONLY those fingers display tactile contact fill & `*` badges; all other fingers
    render strictly as neutral geometric FK outlines so cross-agent tactile readings NEVER leak visually.
    """
    totals = finger_total_forces(obs, arm=arm)
    allowed_tactile = set(tactile_fingers) if tactile_fingers is not None else None
    wrist_cam = obs.cameras.get(wrist_cam_id)
    ext_cam = obs.cameras.get(external_cam_id) or obs.cameras.get(fallback_external_cam_id)
    arm_tag = "L-HAND" if arm == "left" else "R-HAND"
    if allowed_tactile is None:
        priv_tag = ""
    elif allowed_tactile == {"thumb"}:
        priv_tag = " [Thumb-Tactile]"
    elif allowed_tactile == set(FOUR_FINGER_NAMES):
        priv_tag = " [4F-Tactile]"
    else:
        priv_tag = " [Scoped-Tactile]"

    if Image is not None and np is not None and (wrist_cam is not None or ext_cam is not None):
        left_img = _render_camera_panel_pil(
            wrist_cam, obs, totals, panel_size_px, crop_around_palm=False,
            crop_half_px=crop_half_size_px, threshold_n=contact_threshold_n,
            title=f"{arm_tag} Wrist Cam (Eye-in-Hand){priv_tag}", arm=arm,
            focus_point_w=focus_point_w,
            allowed_tactile_fingers=allowed_tactile,
        )
        ext_title = (
            f"{arm_tag} External Cam (Target+FK Zoom){priv_tag}"
            if focus_point_w is not None
            else f"{arm_tag} External Cam (FK Zoom){priv_tag}"
        )
        right_img = _render_camera_panel_pil(
            ext_cam, obs, totals, panel_size_px, crop_around_palm=True,
            crop_half_px=crop_half_size_px, threshold_n=contact_threshold_n,
            title=ext_title, arm=arm,
            focus_point_w=focus_point_w,
            allowed_tactile_fingers=allowed_tactile,
        )
        canvas = Image.new("RGB", (panel_size_px[0] * 2 + 8, panel_size_px[1]), (24, 26, 30))
        canvas.paste(left_img, (0, 0))
        canvas.paste(right_img, (panel_size_px[0] + 8, 0))
        buf = io.BytesIO()
        canvas.save(buf, format="PNG")
        return buf.getvalue()

    # If Pillow/NumPy is absent on the controller host, reuse matching server-rendered dual-view
    if allowed_tactile == {"thumb"}:
        pre_key = "__annotated_dual_view_left_thumb__" if arm == "left" else "__annotated_dual_view_thumb__"
    elif allowed_tactile == set(FOUR_FINGER_NAMES):
        pre_key = "__annotated_dual_view_left_4f__" if arm == "left" else "__annotated_dual_view_4f__"
    else:
        pre_key = "__annotated_dual_view_left__" if arm == "left" else "__annotated_dual_view__"
    pre_annotated = (obs.cameras.get(pre_key) or {}).get("rgb")
    if isinstance(pre_annotated, (bytes, bytearray)):
        return bytes(pre_annotated)

    # Pure-Python minimal PNG fallback (used when PIL/NumPy is absent in lightweight tests)
    return _pure_python_diagnostic_png(obs, totals, contact_threshold_n, allowed_tactile_fingers=allowed_tactile)


def _render_camera_panel_pil(
    cam_payload: dict[str, Any] | None,
    obs: HardwareObservation,
    totals: dict[str, float],
    panel_size: tuple[int, int],
    *,
    crop_around_palm: bool,
    crop_half_px: int,
    threshold_n: float,
    title: str,
    arm: str = "right",
    focus_point_w: list[float] | tuple[float, float, float] | None = None,
    allowed_tactile_fingers: set[str] | None = None,
) -> Any:
    pw, ph = panel_size
    if cam_payload is None or cam_payload.get("rgb") is None:
        panel = Image.new("RGB", (pw, ph), (36, 40, 48))
        draw = ImageDraw.Draw(panel)
        draw.text((16, 16), f"{title} [unavailable]", fill=(220, 220, 220))
        return panel

    rgb = cam_payload["rgb"]
    if isinstance(rgb, (bytes, bytearray)):
        base_img = Image.open(io.BytesIO(rgb)).convert("RGB")
    else:
        arr = np.asarray(rgb, dtype=np.uint8)
        base_img = Image.fromarray(arr[..., :3], mode="RGB")

    palm_pose = obs.left_palm_pose_w if (arm == "left" and obs.left_palm_pose_w) else obs.palm_pose_w
    tip_map = obs.left_fingertip_pos_w if (arm == "left" and obs.left_fingertip_pos_w) else obs.fingertip_pos_w

    src_w, src_h = base_img.size
    crop_box = (0, 0, src_w, src_h)
    if crop_around_palm and (palm_pose or focus_point_w is not None):
        crop_anchor_w: list[float] | None = None
        if focus_point_w is not None and len(focus_point_w) >= 3:
            fp = [float(focus_point_w[0]), float(focus_point_w[1]), float(focus_point_w[2])]
            if palm_pose and len(palm_pose) >= 3:
                dist = math.sqrt(sum((float(palm_pose[i]) - fp[i]) ** 2 for i in range(3)))
                # When hand is near target (e.g. pre-grasp hover or holding), frame midpoint of hand + target;
                # when hand is still far/retracted, center directly on the target object so it is never cut off.
                crop_anchor_w = [0.5 * (float(palm_pose[i]) + fp[i]) for i in range(3)] if dist <= 0.30 else fp
            else:
                crop_anchor_w = fp
        elif palm_pose:
            crop_anchor_w = [float(palm_pose[0]), float(palm_pose[1]), float(palm_pose[2])]
        anchor_px = project_point_world_to_pixel(crop_anchor_w, cam_payload) if crop_anchor_w is not None else None
        cx, cy = anchor_px if anchor_px is not None else (src_w // 2, src_h // 2)
        half = min(crop_half_px, min(src_w, src_h) // 2)
        x0 = max(0, min(src_w - 2 * half, cx - half))
        y0 = max(0, min(src_h - 2 * half, cy - half))
        crop_box = (x0, y0, x0 + 2 * half, y0 + 2 * half)

    cropped = base_img.crop(crop_box).resize((pw, ph))
    draw = ImageDraw.Draw(cropped)
    scale_x = pw / max(1, crop_box[2] - crop_box[0])
    scale_y = ph / max(1, crop_box[3] - crop_box[1])

    # Optional observable target center crosshair ('OBJ') when focus_point_w is supplied
    if focus_point_w is not None and len(focus_point_w) >= 3:
        obj_uv = project_point_world_to_pixel(focus_point_w, cam_payload)
        if obj_uv is not None:
            ox = int((obj_uv[0] - crop_box[0]) * scale_x)
            oy = int((obj_uv[1] - crop_box[1]) * scale_y)
            if 0 <= ox < pw and 0 <= oy < ph:
                draw.ellipse((ox - 7, oy - 7, ox + 7, oy + 7), outline=(70, 235, 255), width=2)
                draw.line((ox - 10, oy, ox + 10, oy), fill=(70, 235, 255), width=1)
                draw.line((ox, oy - 10, ox, oy + 10), fill=(70, 235, 255), width=1)
                draw.text((ox + 9, oy - 6), "OBJ", fill=(70, 235, 255))

    # Project palm center 'P' + 5 fingertips 'T/I/M/R/L' strictly from robot FK
    palm_uv = project_point_world_to_pixel(palm_pose[:3], cam_payload) if palm_pose else None
    if palm_uv is not None:
        px = int((palm_uv[0] - crop_box[0]) * scale_x)
        py = int((palm_uv[1] - crop_box[1]) * scale_y)
        if 0 <= px < pw and 0 <= py < ph:
            draw.ellipse((px - 5, py - 5, px + 5, py + 5), outline=(255, 255, 255), width=2)
            draw.text((px + 7, py - 6), "P", fill=(255, 255, 255))

    for finger, (label, color) in FINGER_TIP_LABELS.items():
        pt_w = tip_map.get(finger)
        if pt_w is None:
            continue
        uv = project_point_world_to_pixel(pt_w, cam_payload)
        if uv is None:
            continue
        x = int((uv[0] - crop_box[0]) * scale_x)
        y = int((uv[1] - crop_box[1]) * scale_y)
        if not (0 <= x < pw and 0 <= y < ph):
            continue
        tactile_visible = (allowed_tactile_fingers is None) or (finger in allowed_tactile_fingers)
        in_contact = tactile_visible and (totals.get(finger, 0.0) >= threshold_n)
        radius = 9 if in_contact else 7
        if in_contact:
            draw.ellipse((x - radius - 2, y - radius - 2, x + radius + 2, y + radius + 2), fill=(255, 255, 255))
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        else:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color, width=3)
        draw.text((x + radius + 3, y - 6), f"{label}{'*' if in_contact else ''}", fill=color)

    draw.rectangle((0, 0, pw, 24), fill=(15, 18, 24))
    draw.text((8, 6), title, fill=(240, 240, 240))
    return cropped


_FONT_5X7: dict[str, tuple[int, ...]] = {
    "0": (0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E),
    "1": (0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E),
    "2": (0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F),
    "3": (0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E),
    "4": (0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02),
    "5": (0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E),
    "6": (0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E),
    "7": (0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08),
    "8": (0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E),
    "9": (0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C),
    "+": (0x00, 0x04, 0x04, 0x1F, 0x04, 0x04, 0x00),
    "-": (0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00),
    "X": (0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11),
    "C": (0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E),
    "M": (0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11),
    " ": (0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00),
}


def _decode_rgb_png(png_bytes: bytes) -> tuple[int, int, bytearray] | None:
    """Pure-Python decoder for standard 8-bit RGB PNGs (supports all 5 PNG scanline filters 0..4)."""
    if not png_bytes.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    pos = 8
    w = h = bd = ct = 0
    idat = bytearray()
    n_bytes = len(png_bytes)
    while pos + 12 <= n_bytes:
        ln = struct.unpack(">I", png_bytes[pos : pos + 4])[0]
        tag = png_bytes[pos + 4 : pos + 8]
        body = png_bytes[pos + 8 : pos + 8 + ln]
        pos += 12 + ln
        if tag == b"IHDR":
            w, h, bd, ct = struct.unpack(">IIBB", body[:10])
        elif tag == b"IDAT":
            idat.extend(body)
        elif tag == b"IEND":
            break
    if bd != 8 or ct != 2 or w <= 0 or h <= 0:
        return None
    raw = zlib.decompress(bytes(idat))
    bpp = 3
    stride = w * bpp
    if len(raw) < h * (stride + 1):
        return None
    out = bytearray(h * stride)
    prev = bytearray(stride)
    for y in range(h):
        row_off = y * (stride + 1)
        flt = raw[row_off]
        src = raw[row_off + 1 : row_off + 1 + stride]
        cur = bytearray(src)
        if flt == 1:
            for i in range(bpp, stride):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif flt == 2:
            for i in range(stride):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif flt == 3:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif flt == 4:
            for i in range(stride):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                p = a + b - c
                pa = p - a if p >= a else a - p
                pb = p - b if p >= b else b - p
                pc = p - c if p >= c else c - p
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                cur[i] = (cur[i] + pr) & 0xFF
        elif flt != 0:
            return None
        out[y * stride : (y + 1) * stride] = cur
        prev = cur
    return w, h, out


def _encode_rgb_png(w: int, h: int, buf: bytearray) -> bytes:
    stride = w * 3
    raw = bytearray(h * (stride + 1))
    for y in range(h):
        dst = y * (stride + 1)
        raw[dst] = 0
        raw[dst + 1 : dst + 1 + stride] = buf[y * stride : (y + 1) * stride]

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 5)) + chunk(b"IEND", b"")


def _draw_ruler_onto_rgb_buf(
    buf: bytearray,
    img_w: int,
    img_h: int,
    cam_meta: dict[str, Any],
    *,
    ruler_z_m: float = 0.88,
    y_near_m: float = -0.06,
    y_far_m: float = 0.25,
) -> None:
    """Draw calibrated world-X ruler lines & legible labels directly onto an RGB buffer (overview region)."""
    cam_w = min(img_w, int(cam_meta.get("width", 640)))
    cam_h = min(img_h, int(cam_meta.get("height", 480)))
    stride = img_w * 3

    def put_px(x: int, y: int, col: tuple[int, int, int]) -> None:
        if 0 <= x < cam_w and 0 <= y < cam_h:
            idx = y * stride + x * 3
            buf[idx] = col[0]
            buf[idx + 1] = col[1]
            buf[idx + 2] = col[2]

    def fill_rect(x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int]) -> None:
        xa, xb = max(0, x0), min(cam_w, x1)
        ya, yb = max(0, y0), min(cam_h, y1)
        row = bytes(col) * max(0, xb - xa)
        for yy in range(ya, yb):
            off = yy * stride + xa * 3
            buf[off : off + len(row)] = row

    def draw_line(x0: int, y0: int, x1: int, y1: int, col: tuple[int, int, int], width: int = 2) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for k in range(steps + 1):
            t = k / steps
            x = int(round(x0 + (x1 - x0) * t))
            y = int(round(y0 + (y1 - y0) * t))
            put_px(x, y, col)
            if width >= 2:
                put_px(x + 1, y, col)

    def draw_text(x0: int, y0: int, text: str, col: tuple[int, int, int], scale: int = 1) -> None:
        cx = x0
        for ch in text:
            rows = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for ry, bits in enumerate(rows):
                for rx in range(5):
                    if bits & (1 << (4 - rx)):
                        for sy in range(scale):
                            for sx in range(scale):
                                put_px(cx + rx * scale + sx, y0 + ry * scale + sy, col)
            cx += 6 * scale

    for x_cm in (-30, -20, -10, 0, 10, 20, 30):
        x_m = x_cm / 100.0
        p0 = project_point_world_to_pixel((x_m, y_near_m, ruler_z_m), cam_meta)
        p1 = project_point_world_to_pixel((x_m, y_far_m, ruler_z_m), cam_meta)
        if p0 is None or p1 is None:
            continue
        col = (255, 235, 60) if x_cm == 0 else (70, 235, 255)
        n_seg = 12
        for s in range(0, n_seg, 2):
            t0 = s / n_seg
            t1 = min(1.0, (s + 1) / n_seg)
            u0 = int(round(p0[0] + (p1[0] - p0[0]) * t0))
            v0 = int(round(p0[1] + (p1[1] - p0[1]) * t0))
            u1 = int(round(p0[0] + (p1[0] - p0[0]) * t1))
            v1 = int(round(p0[1] + (p1[1] - p0[1]) * t1))
            draw_line(u0, v0, u1, v1, col, width=1)
        lbl = f"{x_cm:+d}" if x_cm != 0 else "0"
        sc = 1
        tw = len(lbl) * 6 * sc - sc
        th = 7 * sc
        # Place crisp non-overlapping pill cleanly above the far tick (front plane of appliances)
        lx = max(2, min(cam_w - tw - 4, p1[0] - tw // 2))
        ly = max(20, min(cam_h - th - 4, p1[1] - th - 6))
        fill_rect(lx - 2, ly - 2, lx + tw + 2, ly + th + 2, (12, 16, 22))
        draw_text(lx, ly, lbl, col, scale=sc)
    # Compact legend next to OVERVIEW badge
    fill_rect(98, 0, 174, 18, (15, 18, 24))
    draw_text(104, 5, "X CM", (70, 235, 255), scale=1)


def overlay_world_x_ruler_on_png(
    png_bytes: bytes,
    cam_meta: dict[str, Any] | None,
    *,
    ruler_z_m: float = 0.88,
    y_near_m: float = -0.06,
    y_far_m: float = 0.25,
) -> bytes:
    """Overlay calibrated world-X ruler onto an existing OVERVIEW or triple-view PNG (works with or without Pillow)."""
    if not png_bytes or cam_meta is None:
        return png_bytes
    if PIL_AVAILABLE:
        try:
            im = Image.open(io.BytesIO(png_bytes)).convert("RGB")
            w, h = im.size
            buf = bytearray(im.tobytes())
            _draw_ruler_onto_rgb_buf(buf, w, h, cam_meta, ruler_z_m=ruler_z_m, y_near_m=y_near_m, y_far_m=y_far_m)
            out_im = Image.frombytes("RGB", (w, h), bytes(buf))
            out_b = io.BytesIO()
            out_im.save(out_b, format="PNG")
            return out_b.getvalue()
        except Exception:
            return png_bytes
    dec = _decode_rgb_png(png_bytes)
    if dec is None:
        return png_bytes
    w, h, buf = dec
    _draw_ruler_onto_rgb_buf(buf, w, h, cam_meta, ruler_z_m=ruler_z_m, y_near_m=y_near_m, y_far_m=y_far_m)
    return _encode_rgb_png(w, h, buf)


def _draw_world_x_ruler(
    img: Any,
    cam_meta: dict[str, Any] | None,
    *,
    ruler_z_m: float = 0.88,
    y_near_m: float = -0.06,
    y_far_m: float = 0.25,
) -> None:
    """Pillow wrapper around `_draw_ruler_onto_rgb_buf`."""
    if cam_meta is None or Image is None:
        return
    w, h = img.size
    buf = bytearray(img.tobytes())
    _draw_ruler_onto_rgb_buf(buf, w, h, cam_meta, ruler_z_m=ruler_z_m, y_near_m=y_near_m, y_far_m=y_far_m)
    img.paste(Image.frombytes("RGB", (w, h), bytes(buf)), (0, 0))


def compose_bimanual_planner_triple_view_png(
    obs: HardwareObservation,
    *,
    ruler_z_m: float | None = 0.88,
) -> bytes | None:
    """Compose 1 compact triple-view PNG (OVERVIEW with calibrated world-X ruler + L-WRIST + R-WRIST) for Planner."""
    if not PIL_AVAILABLE:
        return None
    ov_cam = obs.cameras.get("cam_stereo_left") or {}
    ov_b = ov_cam.get("rgb")
    if not isinstance(ov_b, (bytes, bytearray)):
        return None
    lw_b = (obs.cameras.get("cam_wrist_left") or {}).get("rgb")
    rw_b = (obs.cameras.get("cam_wrist_right") or {}).get("rgb")
    ov_im = Image.open(io.BytesIO(ov_b)).convert("RGB")
    if ruler_z_m is not None:
        _draw_world_x_ruler(ov_im, ov_cam, ruler_z_m=float(ruler_z_m))
    w, h = ov_im.size
    sw, sh = max(1, w // 2), max(1, h // 2)
    tri = Image.new("RGB", (w + sw, h), (18, 20, 26))
    tri.paste(ov_im, (0, 0))
    dr = ImageDraw.Draw(tri)
    dr.rectangle((0, 0, 178, 18), fill=(15, 18, 24))
    dr.text((6, 3), "OVERVIEW (X ruler cm)", fill=(240, 245, 255))
    for idx_w, (wb, lbl) in enumerate(((lw_b, "L-WRIST"), (rw_b, "R-WRIST"))):
        y0 = idx_w * sh
        if isinstance(wb, (bytes, bytearray)):
            sub = Image.open(io.BytesIO(wb)).convert("RGB").resize((sw, sh))
            tri.paste(sub, (w, y0))
        dr.rectangle((w, y0, w + 76, y0 + 18), fill=(15, 18, 24))
        dr.text((w + 6, y0 + 3), lbl, fill=(240, 245, 255))
    buf = io.BytesIO()
    tri.save(buf, format="PNG")
    return buf.getvalue()


def png_to_data_url(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")


PIL_AVAILABLE = Image is not None and np is not None


def build_vision_images(obs: HardwareObservation, perception_cfg: dict[str, Any]) -> list[bytes]:
    """Return the PNG image list sent to the VLM for one decision round.

    With Pillow+NumPy: a single annotated dual-view PNG (FK anchors + contact highlight).
    Without them: the raw wrist / external camera PNGs (no overlay) so the
    controller still runs in a minimal Python environment.
    """
    wrist_id = perception_cfg.get("wrist_camera_id", "cam_wrist_right")
    ext_id = perception_cfg.get("external_camera_id", "cam_chest")
    fb_id = perception_cfg.get("fallback_external_camera_id", "cam_stereo_left")
    if PIL_AVAILABLE:
        return [
            compose_annotated_dual_view_png(
                obs,
                wrist_cam_id=wrist_id,
                external_cam_id=ext_id,
                fallback_external_cam_id=fb_id,
                crop_half_size_px=int(perception_cfg.get("crop_half_size_px", 170)),
                panel_size_px=tuple(perception_cfg.get("panel_size_px", (480, 480))),
                contact_threshold_n=float(perception_cfg.get("contact_highlight_threshold_n", 0.02)),
            )
        ]
    # If controller Python lacks Pillow, prefer pre-rendered annotated dual-view from hardware server
    pre_annotated = (obs.cameras.get("__annotated_dual_view__") or {}).get("rgb")
    if isinstance(pre_annotated, (bytes, bytearray)):
        return [bytes(pre_annotated)]
    images: list[bytes] = []
    for cam_id in (wrist_id, ext_id if ext_id in obs.cameras else fb_id):
        rgb = (obs.cameras.get(cam_id) or {}).get("rgb")
        if isinstance(rgb, (bytes, bytearray)):
            images.append(bytes(rgb))
    if not images:
        images.append(_pure_python_diagnostic_png(obs, finger_total_forces(obs), 0.02))
    return images


def _pure_python_diagnostic_png(
    obs: HardwareObservation,
    totals: dict[str, float],
    threshold_n: float,
    *,
    allowed_tactile_fingers: set[str] | None = None,
) -> bytes:
    """Encode a valid small RGB PNG without third-party imaging libraries."""
    width, height = 160, 80
    buf = bytearray([30, 34, 42] * (width * height))

    def put_dot(cx: int, cy: int, color: tuple[int, int, int], filled: bool) -> None:
        for dy in range(-5, 6):
            for dx in range(-5, 6):
                d2 = dx * dx + dy * dy
                if (filled and d2 <= 25) or (not filled and 14 <= d2 <= 25):
                    x, y = cx + dx, cy + dy
                    if 0 <= x < width and 0 <= y < height:
                        idx = (y * width + x) * 3
                        buf[idx : idx + 3] = bytes(color)

    for idx, (finger, (_, color)) in enumerate(FINGER_TIP_LABELS.items()):
        tactile_visible = (allowed_tactile_fingers is None) or (finger in allowed_tactile_fingers)
        in_contact = tactile_visible and (totals.get(finger, 0.0) >= threshold_n)
        put_dot(20 + idx * 28, 40, color, filled=in_contact)

    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)
        raw_rows.extend(buf[y * stride : (y + 1) * stride])

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw_rows))) + chunk(b"IEND", b"")
