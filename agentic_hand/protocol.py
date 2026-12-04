"""Hardware-Decoupled Length-Prefixed JSON-RPC Protocol.

Ensures complete process isolation between the Agentic Hand controller and the
underlying robot hardware / Bench2Dex simulator. Works with or without NumPy.
"""

from __future__ import annotations

import base64
import json
import socket
import struct
from typing import Any, Callable

try:
    import numpy as np
except ImportError:  # pragma: no cover - pure Python fallback
    np = None  # type: ignore[assignment]


class WireCodec(json.JSONEncoder):
    """JSON encoder supporting raw bytes and optional NumPy arrays."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, (bytes, bytearray)):
            return {
                "__bytes__": True,
                "data": base64.b64encode(bytes(obj)).decode("ascii"),
            }
        if np is not None:
            if isinstance(obj, np.ndarray):
                return {
                    "__ndarray__": True,
                    "data": base64.b64encode(obj.tobytes()).decode("ascii"),
                    "dtype": str(obj.dtype),
                    "shape": list(obj.shape),
                }
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.bool_):
                return bool(obj)
        return super().default(obj)


def _decode_hook(item: dict[str, Any]) -> Any:
    if item.get("__bytes__"):
        return base64.b64decode(item["data"])
    if item.get("__ndarray__"):
        raw = base64.b64decode(item["data"])
        if np is not None:
            return np.frombuffer(raw, dtype=np.dtype(item["dtype"])).reshape(item["shape"]).copy()
        return {"raw_bytes": raw, "dtype": item["dtype"], "shape": item["shape"]}
    return item


def encode_packet(payload: Any) -> bytes:
    body = json.dumps(payload, cls=WireCodec).encode("utf-8")
    return struct.pack(">I", len(body)) + body


def recv_packet(sock: socket.socket) -> Any | None:
    header = _recv_exact(sock, 4)
    if not header:
        return None
    (length,) = struct.unpack(">I", header)
    body = _recv_exact(sock, length)
    if body is None:
        raise ConnectionError("Truncated RPC frame from hardware endpoint.")
    return json.loads(body.decode("utf-8"), object_hook=_decode_hook)


def _recv_exact(sock: socket.socket, count: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < count:
        chunk = sock.recv(min(65536, count - len(buf)))
        if not chunk:
            if not buf:
                return None
            raise ConnectionError("Socket closed mid-frame.")
        buf.extend(chunk)
    return bytes(buf)


class HardwareRPCClient:
    """Client used by Harness & RuntimeLoop to talk to an external robot/sim server."""

    def __init__(self, host: str = "127.0.0.1", port: int = 19090, timeout_s: float = 120.0) -> None:
        self.host = host
        self.port = port
        self.timeout_s = timeout_s
        self._sock: socket.socket | None = None

    def connect(self) -> None:
        if self._sock is not None:
            return
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(self.timeout_s)
        sock.connect((self.host, self.port))
        self._sock = sock

    def call(self, method: str, **params: Any) -> Any:
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        self._sock.sendall(encode_packet({"method": method, "params": params}))
        reply = recv_packet(self._sock)
        if reply is None:
            raise ConnectionError("Hardware server closed connection unexpectedly.")
        if reply.get("error"):
            raise RuntimeError(f"Hardware RPC error in {method}: {reply['error']}")
        return reply.get("result")

    def reset_episode(self, *, seed: int = 0, jitter_cm: float = 0.0, record_video: bool = True) -> dict[str, Any]:
        return self.call("reset_episode", seed=seed, jitter_cm=jitter_cm, record_video=record_video)

    def get_observation(
        self,
        *,
        include_cameras: bool = True,
        focus_point_w: list[float] | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"include_cameras": include_cameras}
        if focus_point_w is not None:
            params["focus_point_w"] = [float(v) for v in focus_point_w[:3]]
        return self.call("get_observation", **params)

    def evaluate_benchmark(self) -> dict[str, Any]:
        """Dedicated benchmark-judge RPC strictly separated from robot sensor observations."""
        return self.call("evaluate_benchmark")

    def get_scene_identity(self) -> dict[str, Any]:
        """Server-authoritative scene identity (actual generalization profile / split / eval seed / sampled assets)."""
        try:
            out = self.call("get_scene_identity")
            return dict(out) if isinstance(out, dict) else {}
        except RuntimeError:
            return {}

    def set_video_hud(self, *, round_idx: int, stage: str, palm_action: str, thumb_role: str, finger_roles: dict[str, str], note: str = "") -> dict[str, Any]:
        return self.call(
            "set_video_hud",
            round_idx=round_idx,
            stage=stage,
            palm_action=palm_action,
            thumb_role=thumb_role,
            finger_roles=finger_roles,
            note=note,
        )

    def export_episode_video(self) -> dict[str, Any]:
        return self.call("export_episode_video")

    def execute_sdk_frame(
        self,
        *,
        active_joint_targets_deg: dict[str, float],
        finger_max_force_n: dict[str, float],
        duration_s: float,
        speed_level: str = "slow",
        check_lift_hold: bool = False,
        hold_duration_s: float = 5.0,
        arm: str = "right",
    ) -> dict[str, Any]:
        return self.call(
            "execute_sdk_frame",
            active_joint_targets_deg=active_joint_targets_deg,
            finger_max_force_n=finger_max_force_n,
            duration_s=duration_s,
            speed_level=speed_level,
            check_lift_hold=check_lift_hold,
            hold_duration_s=hold_duration_s,
            arm=arm,
        )

    def execute_tactile_grasp(
        self,
        *,
        thumb_opposition_deg: float = 42.0,
        finger_roles: dict[str, str] | None = None,
        contact_force_n: float = 0.3,
        clamp_force_n: float = 1.8,
        max_seek_s: float = 1.8,
        closure_s: float = 0.45,
        arm: str = "right",
        finger_clamp_forces_n: dict[str, float] | None = None,
        finger_spread_deg: float | None = None,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "thumb_opposition_deg": thumb_opposition_deg,
            "finger_roles": dict(finger_roles or {}),
            "contact_force_n": contact_force_n,
            "clamp_force_n": clamp_force_n,
            "max_seek_s": max_seek_s,
            "closure_s": closure_s,
            "arm": arm,
        }
        if finger_clamp_forces_n is not None:
            params["finger_clamp_forces_n"] = dict(finger_clamp_forces_n)
        if finger_spread_deg is not None:
            params["finger_spread_deg"] = float(finger_spread_deg)
        return self.call("execute_tactile_grasp", **params)

    def close(self) -> None:
        """Disconnect only; the hardware server keeps running for the next session."""
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def shutdown_server(self) -> None:
        """Explicitly ask the hardware server process to exit."""
        if self._sock is None:
            self.connect()
        assert self._sock is not None
        try:
            self._sock.sendall(encode_packet({"method": "shutdown", "params": {}}))
            recv_packet(self._sock)
        finally:
            self.close()


class HardwareRPCServer:
    """Single-client sequential RPC server base for Bench2Dex or real robot hardware."""

    def __init__(self, host: str, port: int, handlers: dict[str, Callable[..., Any]]) -> None:
        self.host = host
        self.port = port
        self.handlers = handlers
        self._server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._server_sock.bind((host, port))
        self._server_sock.listen(1)
        self.bound_port = self._server_sock.getsockname()[1]

    def serve_forever(self) -> None:
        try:
            while True:
                conn, _ = self._server_sock.accept()
                should_quit = self._handle_client(conn)
                if should_quit:
                    break
        finally:
            self._server_sock.close()

    def _handle_client(self, conn: socket.socket) -> bool:
        with conn:
            while True:
                req = recv_packet(conn)
                if req is None:
                    return False
                method = req.get("method", "")
                params = req.get("params") or {}
                if method == "shutdown":
                    conn.sendall(encode_packet({"result": {"ok": True}}))
                    return True
                handler = self.handlers.get(method)
                if handler is None:
                    conn.sendall(encode_packet({"error": f"Unknown RPC method: {method}"}))
                    continue
                try:
                    result = handler(**params)
                    conn.sendall(encode_packet({"result": result}))
                except Exception as exc:
                    conn.sendall(encode_packet({"error": f"{type(exc).__name__}: {exc}"}))
        return False
