"""OpenAI-compatible multimodal LLM client with forced function calling.

Dependency-free (urllib only) so the controller process can run in any Python
>= 3.10 environment. Works with any endpoint exposing ``/chat/completions``
(OpenAI, Azure-compatible gateways, vLLM, etc.).
"""

from __future__ import annotations

import contextlib
import fcntl
import getpass
import hashlib
import json
import math
import os
import random
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Protocol

from .perception import png_to_data_url


def _resolve_slot_dir() -> Path | None:
    """Find a fast local writable directory for cross-process API concurrency lockfiles."""
    candidates: list[Path] = []
    env_dir = os.environ.get("AGENTIC_LLM_SLOT_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        Path("/dev/shm/agentic_hand_llm_slots"),
        Path("/tmp/agentic_hand_llm_slots"),
        Path(__file__).resolve().parents[1] / "outputs" / ".llm_slots",
    ])
    for d in candidates:
        try:
            d.mkdir(parents=True, exist_ok=True)
            probe = d / f".probe_{os.getpid()}"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            return d
        except OSError:
            continue
    return None


@contextlib.contextmanager
def _api_concurrency_slot(max_slots: int) -> Iterator[None]:
    """Cross-process + cross-thread global concurrency semaphore via kernel flock().

    Guarantees total simultaneous in-flight HTTP calls across all GPU worker processes
    and Thumb/Four-Finger threads never exceed ``max_slots`` (auto-released on crash).
    """
    if max_slots <= 0:
        yield
        return
    slot_dir = _resolve_slot_dir()
    if slot_dir is None:
        yield
        return
    fd: int | None = None
    indices = list(range(max_slots))
    try:
        while fd is None:
            random.shuffle(indices)
            for idx in indices:
                lock_path = slot_dir / f"slot_{idx}.lock"
                cur_fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o666)
                try:
                    fcntl.flock(cur_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fd = cur_fd
                    break
                except BlockingIOError:
                    os.close(cur_fd)
            if fd is None:
                time.sleep(0.05 + random.uniform(0.0, 0.03))
        yield
    finally:
        if fd is not None:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)


def _estimate_png_high_detail_tokens(png_bytes: bytes) -> int:
    """Estimate OpenAI high-detail vision tokens from PNG IHDR dimensions."""
    try:
        if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
            w, h = struct.unpack(">II", png_bytes[16:24])
            if w > 0 and h > 0:
                if max(w, h) > 2048:
                    scale = 2048.0 / max(w, h)
                    w, h = int(round(w * scale)), int(round(h * scale))
                patch32_est = math.ceil(w / 32.0) * math.ceil(h / 32.0)
                w_tile, h_tile = w, h
                if min(w_tile, h_tile) > 768:
                    scale = 768.0 / min(w_tile, h_tile)
                    w_tile, h_tile = int(round(w_tile * scale)), int(round(h_tile * scale))
                tiles = math.ceil(w_tile / 512.0) * math.ceil(h_tile / 512.0)
                tile_est = 85 + 170 * max(1, tiles)
                return max(tile_est, patch32_est)
    except Exception:
        pass
    return 1450


def _estimate_request_input_tokens(
    system_prompt: str,
    user_text: str,
    images_png: list[bytes],
    tool_schema: dict[str, Any],
) -> int:
    """Conservative upper-ish token estimate for a single stateless multimodal tool call."""
    text = f"{system_prompt}\n{user_text}\n{json.dumps(tool_schema, ensure_ascii=False)}"
    ascii_word = sum(1 for ch in text if ord(ch) < 128 and (ch.isalpha() or ch in " \t\n"))
    ascii_sym = sum(1 for ch in text if ord(ch) < 128) - ascii_word
    non_ascii_chars = sum(1 for ch in text if ord(ch) >= 128)
    text_tokens = int(ascii_word / 3.6 + ascii_sym / 2.0 + non_ascii_chars * 1.25)
    img_tokens = sum(_estimate_png_high_detail_tokens(p) for p in images_png)
    return max(500, text_tokens + img_tokens + 250)


def _detect_dirty_channel(
    usage: dict[str, Any] | None,
    est_input_tokens: int,
    *,
    reasoning_effort: str | None,
) -> str | None:
    """Detect upstream relay contamination (context bloat / spoofed zero-reasoning channel).

    Returns a short diagnostic reason string if the reply violates stateless token bounds,
    or ``None`` when the upstream channel looks clean.
    """
    if not isinstance(usage, dict) or not usage:
        return None
    in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
    if in_tok <= 0:
        return None
    in_det = usage.get("input_tokens_details") or usage.get("prompt_tokens_details") or {}
    out_det = usage.get("output_tokens_details") or usage.get("completion_tokens_details") or {}
    cached_tok = int(in_det.get("cached_tokens") or 0) if isinstance(in_det, dict) else 0
    reason_tok = int(out_det.get("reasoning_tokens") or 0) if isinstance(out_det, dict) else 0

    # Signature A: massive hidden context/session prefix injected by relay (physically impossible for store=False)
    if in_tok > max(int(est_input_tokens * 2.2), est_input_tokens + 10_000):
        return f"context_bloat(in={in_tok:,}, cache={cached_tok:,}, rt={reason_tok}, est≈{est_input_tokens:,})"
    if cached_tok > max(int(est_input_tokens * 1.4), est_input_tokens + 4_000):
        return f"impossible_cache(in={in_tok:,}, cache={cached_tok:,}, rt={reason_tok}, est≈{est_input_tokens:,})"

    # Signature B: degraded/spoofed upstream model (inflated input tokenization + zero reasoning when medium/high/xhigh requested)
    effort_norm = str(reasoning_effort or "").strip().lower()
    if (
        effort_norm in ("medium", "high", "xhigh")
        and reason_tok == 0
        and in_tok > max(int(est_input_tokens * 1.32), est_input_tokens + 2_000)
    ):
        return f"zero_reasoning_inflated_input(in={in_tok:,}, cache={cached_tok:,}, rt=0, est≈{est_input_tokens:,})"

    return None


class VLMClient(Protocol):
    def call_tool(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_text: str,
        images_png: list[bytes],
        tool_schema: dict[str, Any],
    ) -> dict[str, Any]: ...


@dataclass
class LLMCallRecord:
    agent_name: str
    latency_s: float
    arguments: dict[str, Any]
    usage: dict[str, Any] = field(default_factory=dict)
    raw_content: str = ""


def summarize_usage(
    records: list[Any],
    pricing_usd_per_1m: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate token usage (OpenAI Responses/Chat + relay customer_usage) and estimate USD cost."""
    in_tok = cached_tok = out_tok = reason_tok = total_tok = fixed_ded = 0
    for rec in records:
        u = rec.usage if isinstance(rec, LLMCallRecord) else (rec.get("usage") if isinstance(rec, dict) else {})
        if not isinstance(u, dict):
            continue
        i = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
        o = int(u.get("output_tokens") or u.get("completion_tokens") or 0)
        t = int(u.get("total_tokens") or (i + o))
        in_det = u.get("input_tokens_details") or u.get("prompt_tokens_details") or {}
        out_det = u.get("output_tokens_details") or u.get("completion_tokens_details") or {}
        c = int(in_det.get("cached_tokens") or 0) if isinstance(in_det, dict) else 0
        r = int(out_det.get("reasoning_tokens") or 0) if isinstance(out_det, dict) else 0
        cust = u.get("customer_usage") or {}
        fd = int(cust.get("fixed_deduction_tokens") or 0) if isinstance(cust, dict) else 0
        in_tok += i
        cached_tok += c
        out_tok += o
        reason_tok += r
        total_tok += t
        fixed_ded += fd

    pricing = pricing_usd_per_1m or {}
    p_in = float(pricing.get("input", 2.5))
    p_cached = float(pricing.get("cached_input", p_in * 0.1))
    p_out = float(pricing.get("output", 15.0))
    billable_in = max(0, in_tok - cached_tok)
    cost_usd = (billable_in * p_in + cached_tok * p_cached + out_tok * p_out) / 1_000_000.0

    return {
        "calls": len(records),
        "input_tokens": in_tok,
        "cached_tokens": cached_tok,
        "output_tokens": out_tok,
        "reasoning_tokens": reason_tok,
        "total_tokens": total_tok,
        "fixed_deduction_tokens": fixed_ded,
        "estimated_cost_usd": round(cost_usd, 6),
        "pricing_usd_per_1m": {"input": p_in, "cached_input": p_cached, "output": p_out},
    }


def format_usage_brief(stats: dict[str, Any]) -> str:
    """One-line human-readable token & estimated USD cost summary."""
    base = (
        f"in={stats.get('input_tokens', 0):,}(cache={stats.get('cached_tokens', 0):,}) "
        f"out={stats.get('output_tokens', 0):,}(reason={stats.get('reasoning_tokens', 0):,}) "
        f"total={stats.get('total_tokens', 0):,}"
    )
    fd = int(stats.get("fixed_deduction_tokens", 0))
    if fd > 0:
        base += f" | 通道折算={fd:,}"
    base += f" | 估算≈${float(stats.get('estimated_cost_usd', 0.0)):.4f}"
    return base


class OpenAICompatibleVLM:
    """Calls a vision-capable chat model and forces exactly one tool call."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.model = cfg.get("model", "gpt-6.1")
        # Priority: explicit value in config  >  environment variable  >  OpenAI default URL
        self.base_url = (
            cfg.get("base_url")
            or os.environ.get(cfg.get("base_url_env", "OPENAI_BASE_URL"), "")
            or "https://api.openai.com/v1"
        ).rstrip("/")
        self.api_key = cfg.get("api_key") or os.environ.get(cfg.get("api_key_env", "OPENAI_API_KEY"), "")
        if not self.api_key and sys.stdin is not None and sys.stdin.isatty():
            prompt = f"请输入 API Key ({self.base_url} | model={self.model}, 输入不回显): "
            try:
                self.api_key = getpass.getpass(prompt).strip()
            except Exception:
                self.api_key = input(prompt).strip()
        # "responses" -> POST /responses (OpenAI Responses API); "chat" -> POST /chat/completions
        self.wire_api = str(cfg.get("wire_api", "chat")).lower()
        self.reasoning_effort = cfg.get("reasoning_effort")
        self.store = bool(cfg.get("store", False))
        self.stream = bool(cfg.get("stream", True if self.wire_api == "responses" else False))
        self.temperature = cfg.get("temperature")
        self.max_tokens = int(cfg.get("max_tokens", 1600))
        self.timeout_s = float(cfg.get("timeout_s", 60.0))
        self.max_retries = int(cfg.get("max_retries", 3))
        env_guard = os.environ.get("AGENTIC_CHANNEL_GUARD", "").strip().lower()
        if env_guard in ("0", "false", "no", "off"):
            self.channel_guard = False
        elif env_guard in ("1", "true", "yes", "on"):
            self.channel_guard = True
        else:
            self.channel_guard = bool(cfg.get("channel_guard", True))
        self.dirty_channel_max_retries = int(
            os.environ.get("AGENTIC_DIRTY_MAX_RETRIES") or cfg.get("dirty_channel_max_retries", 8)
        )
        self.dirty_channel_circuit_breaker = int(
            os.environ.get("AGENTIC_DIRTY_CIRCUIT_BREAKER") or cfg.get("dirty_channel_circuit_breaker", 12)
        )
        raw_max_conc = os.environ.get("AGENTIC_MAX_API_CONCURRENCY")
        if raw_max_conc is not None and raw_max_conc.strip() != "":
            self.max_api_concurrency = int(raw_max_conc)
        else:
            self.max_api_concurrency = int(cfg.get("max_api_concurrency", 8))
        raw_pck = os.environ.get("AGENTIC_PROMPT_CACHE_KEY", "").strip().lower()
        if raw_pck in ("0", "false", "no", "off"):
            self._use_prompt_cache_key = False
        elif raw_pck in ("1", "true", "yes", "on"):
            self._use_prompt_cache_key = True
        else:
            self._use_prompt_cache_key = bool(cfg.get("prompt_cache_key", True))
        self._consecutive_dirty_hits = 0
        self.dirty_channel_events: list[dict[str, Any]] = []
        self.history: list[LLMCallRecord] = []
        self._history_lock = threading.Lock()
        if not self.api_key:
            raise RuntimeError(
                f"Missing API key: run interactively to type it in, set llm.api_key, or export {cfg.get('api_key_env', 'OPENAI_API_KEY')}=..."
            )

    def call_tool(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_text: str,
        images_png: list[bytes],
        tool_schema: dict[str, Any],
    ) -> dict[str, Any]:
        tool_name = tool_schema["function"]["name"]
        est_in = _estimate_request_input_tokens(system_prompt, user_text, images_png, tool_schema)
        path = "/responses" if self.wire_api == "responses" else "/chat/completions"

        def _cache_key_for(sys_p: str) -> str | None:
            if not self._use_prompt_cache_key:
                return None
            # Hash the leading static prefix (covers system instructions + compiled role skill, and
            # still rotates immediately when dirty-channel retry prepends `[stateless_retry:<salt>]`).
            h = hashlib.sha256(f"{self.model}\0{agent_name}\0{tool_name}\0{sys_p[:2400]}".encode("utf-8")).hexdigest()[:20]
            return f"ah_{agent_name[:20]}_{h}"

        cur_sys_prompt = system_prompt

        def _make_body(sys_p: str) -> dict[str, Any]:
            ckey = _cache_key_for(sys_p)
            if self.wire_api == "responses":
                return self._responses_body(sys_p, user_text, images_png, tool_schema, prompt_cache_key=ckey)
            return self._chat_body(sys_p, user_text, images_png, tool_schema, prompt_cache_key=ckey)

        body = _make_body(cur_sys_prompt)
        last_err: Exception | None = None
        dirty_retries = 0
        error_attempts = 0
        attempt = 0
        max_total_attempts = self.max_retries + self.dirty_channel_max_retries
        for attempt in range(1, max_total_attempts + 1):
            t0 = time.monotonic()
            try:
                reply = self._post(path, body)
                if self.wire_api == "responses":
                    args, raw = _extract_responses_tool_arguments(reply, tool_name)
                else:
                    args, raw = _extract_tool_arguments(reply, tool_name)
                _validate_tool_arguments(args, tool_schema, tool_name)
                usage = reply.get("usage") or {}
                if self.channel_guard:
                    dirty_reason = _detect_dirty_channel(
                        usage,
                        est_in,
                        reasoning_effort=self.reasoning_effort,
                    )
                    if dirty_reason is not None:
                        dirty_retries += 1
                        with self._history_lock:
                            self.history.append(
                                LLMCallRecord(
                                    f"{agent_name}[dirty_channel_rejected]",
                                    time.monotonic() - t0,
                                    args,
                                    usage,
                                    raw,
                                )
                            )
                            self._consecutive_dirty_hits += 1
                            consec = self._consecutive_dirty_hits
                            self.dirty_channel_events.append(
                                {
                                    "agent": agent_name,
                                    "reason": dirty_reason,
                                    "consecutive_hits": consec,
                                    "usage": usage,
                                }
                            )
                        if self.dirty_channel_circuit_breaker > 0 and consec >= self.dirty_channel_circuit_breaker:
                            raise RuntimeError(
                                f"[{agent_name}] 上游 API 连续 {consec} 次命中脏渠道 ({dirty_reason})，已自动熔断中止"
                                f"以防继续浪费费用和污染实验数据！请更换干净通道或设置 AGENTIC_CHANNEL_GUARD=0 临时关闭。"
                            )
                        last_err = RuntimeError(f"Dirty upstream channel detected: {dirty_reason}")
                        if dirty_retries > self.dirty_channel_max_retries:
                            print(
                                f"    [LLM 脏渠道拦截] ({agent_name}) 连续 {dirty_retries} 次命中脏渠道 ({dirty_reason})，停止重试并报错。",
                                flush=True,
                            )
                            break
                        wait_s = min(15.0, 2.0 * dirty_retries) + random.uniform(0.5, 2.0)
                        salt = f"{random.getrandbits(32):08x}"
                        # Break relay prompt-prefix sticky routing on dirty-channel retries only
                        cur_sys_prompt = f"[stateless_retry:{salt}]\n{system_prompt}"
                        body = _make_body(cur_sys_prompt)
                        print(
                            f"    [LLM 脏渠道拦截 {dirty_retries}/{self.dirty_channel_max_retries}] ({agent_name}) "
                            f"{dirty_reason} — 疑似上游中转混流/注入上下文，换盐值({salt})等待 {wait_s:.1f}s 后重试...",
                            flush=True,
                        )
                        time.sleep(wait_s)
                        continue
                with self._history_lock:
                    self._consecutive_dirty_hits = 0
                    self.history.append(
                        LLMCallRecord(agent_name, time.monotonic() - t0, args, usage, raw)
                    )
                return args
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", "replace")[:500]
                if (
                    exc.code == 400
                    and self._use_prompt_cache_key
                    and ("prompt_cache_key" in detail.lower() or "unrecognized" in detail.lower() or "unknown" in detail.lower())
                ):
                    self._use_prompt_cache_key = False
                    body = _make_body(cur_sys_prompt)
                    continue
                last_err = RuntimeError(f"HTTP {exc.code}: {detail}")
                if exc.code in (400, 401, 403, 404):
                    break  # request/auth problems will not fix themselves on retry
                error_attempts += 1
                if error_attempts >= self.max_retries:
                    break
                wait_s = min(30.0, 3.0 * (2 ** (error_attempts - 1))) + random.uniform(0.0, 2.5)
                print(f"    [LLM 重试 {error_attempts}/{self.max_retries}] HTTP {exc.code}，等待 {wait_s:.1f}s 后重试...", flush=True)
                time.sleep(wait_s)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                last_err = exc
                error_attempts += 1
                if error_attempts >= self.max_retries:
                    break
                wait_s = min(30.0, 3.0 * (2 ** (error_attempts - 1))) + random.uniform(0.0, 2.5)
                err_note = str(exc).replace("\n", " ")[:160]
                print(
                    f"    [LLM 重试 {error_attempts}/{self.max_retries}] {type(exc).__name__} ({err_note})，等待 {wait_s:.1f}s 后重试...",
                    flush=True,
                )
                time.sleep(wait_s)
        raise RuntimeError(f"[{agent_name}] LLM tool call failed after {attempt} attempt(s): {last_err}")

    def _chat_body(
        self,
        system_prompt: str,
        user_text: str,
        images_png: list[bytes],
        tool_schema: dict[str, Any],
        *,
        prompt_cache_key: str | None = None,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        for png in images_png:
            content.append({"type": "image_url", "image_url": {"url": png_to_data_url(png), "detail": "high"}})
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "tools": [tool_schema],
            "tool_choice": {"type": "function", "function": {"name": tool_schema["function"]["name"]}},
        }
        if prompt_cache_key:
            body["prompt_cache_key"] = prompt_cache_key
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        if self.temperature is not None:
            body["temperature"] = float(self.temperature)
        return body

    def _responses_body(
        self,
        system_prompt: str,
        user_text: str,
        images_png: list[bytes],
        tool_schema: dict[str, Any],
        *,
        prompt_cache_key: str | None = None,
    ) -> dict[str, Any]:
        fn = tool_schema["function"]
        content: list[dict[str, Any]] = [{"type": "input_text", "text": user_text}]
        for png in images_png:
            content.append({"type": "input_image", "image_url": png_to_data_url(png), "detail": "high"})
        body: dict[str, Any] = {
            "model": self.model,
            "instructions": system_prompt,
            "input": [{"role": "user", "content": content}],
            "tools": [{
                "type": "function",
                "name": fn["name"],
                "description": fn.get("description", ""),
                "parameters": fn["parameters"],
            }],
            "tool_choice": {"type": "function", "name": fn["name"]},
            "max_output_tokens": self.max_tokens,
            "store": self.store,
            "stream": self.stream,
        }
        if prompt_cache_key:
            body["prompt_cache_key"] = prompt_cache_key
        if self.reasoning_effort:
            body["reasoning"] = {"effort": self.reasoning_effort}
        if self.temperature is not None:
            body["temperature"] = float(self.temperature)
        return body

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        accept = "text/event-stream, application/json" if body.get("stream") else "application/json"
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Accept": accept,
                "Authorization": f"Bearer {self.api_key}",
                "User-Agent": "openai-python/1.68.0",
            },
            method="POST",
        )
        with _api_concurrency_slot(self.max_api_concurrency):
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "text/event-stream" in ctype or body.get("stream"):
                    chunks: list[str] = []
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", "replace")
                        chunks.append(line)
                        s = line.strip()
                        if s == "data: [DONE]":
                            break
                        if s.startswith("data:") and (
                            '"type":"response.completed"' in s
                            or '"type": "response.completed"' in s
                            or '"type":"response.failed"' in s
                            or '"type": "response.failed"' in s
                        ):
                            break
                    text = "".join(chunks).strip()
                else:
                    text = resp.read().decode("utf-8", "replace").strip()
        if "text/event-stream" in ctype or text.startswith("event:") or text.startswith("data:"):
            return _parse_sse_response(text)
        return json.loads(text)


def _parse_sse_response(sse_text: str) -> dict[str, Any]:
    """Reconstruct a Responses API reply object from an SSE event stream."""
    completed_resp: dict[str, Any] | None = None
    output_items: list[dict[str, Any]] = []
    text_chunks: list[str] = []
    arg_buffers: dict[str, str] = {}
    fn_names: dict[str, str] = {}
    sse_errors: list[str] = []

    for line in sse_text.splitlines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if not payload or payload == "[DONE]":
            continue
        try:
            evt = json.loads(payload)
        except ValueError:
            continue
        etype = evt.get("type", "")
        if etype in ("error", "response.failed", "response.incomplete"):
            sse_errors.append(f"{etype}:{json.dumps(evt, ensure_ascii=False)[:200]}")
        if etype == "response.completed" and isinstance(evt.get("response"), dict):
            completed_resp = evt["response"]
        elif etype == "response.output_item.added":
            item = evt.get("item") or {}
            item_id = str(item.get("id") or evt.get("output_index", ""))
            if item.get("type") == "function_call" and item.get("name"):
                fn_names[item_id] = item["name"]
        elif etype == "response.function_call_arguments.delta":
            key = str(evt.get("item_id") or evt.get("output_index", ""))
            arg_buffers[key] = arg_buffers.get(key, "") + str(evt.get("delta", ""))
        elif etype == "response.function_call_arguments.done":
            key = str(evt.get("item_id") or evt.get("output_index", ""))
            if evt.get("arguments"):
                arg_buffers[key] = str(evt["arguments"])
            if evt.get("name"):
                fn_names[key] = str(evt["name"])
        elif etype == "response.output_item.done" and isinstance(evt.get("item"), dict):
            output_items.append(evt["item"])
        elif etype == "response.output_text.delta":
            text_chunks.append(str(evt.get("delta", "")))
        elif "output" in evt and isinstance(evt["output"], list):
            completed_resp = evt

    if completed_resp is not None and completed_resp.get("output"):
        return completed_resp
    if not output_items and arg_buffers:
        for item_id, args_str in arg_buffers.items():
            output_items.append({
                "type": "function_call",
                "name": fn_names.get(item_id, ""),
                "arguments": args_str,
            })
    return {
        "status": (completed_resp or {}).get("status") or ("error" if sse_errors else "completed"),
        "output": output_items,
        "output_text": "".join(text_chunks),
        "usage": (completed_resp or {}).get("usage") or {},
        "_sse_error": "; ".join(sse_errors) if sse_errors else (sse_text.strip()[:160] if not output_items else ""),
    }


def _extract_responses_tool_arguments(reply: dict[str, Any], tool_name: str) -> tuple[dict[str, Any], str]:
    raw_text = ""
    for item in reply.get("output") or []:
        if item.get("type") == "function_call" and item.get("name") == tool_name:
            return json.loads(item.get("arguments") or "{}"), raw_text
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") in ("output_text", "text"):
                    raw_text += part.get("text", "")
    raw_text = raw_text or reply.get("output_text", "")
    start, end = raw_text.find("{"), raw_text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(raw_text[start : end + 1]), raw_text
    detail = reply.get("_sse_error") or (raw_text[:160] if raw_text else "")
    extra = f" detail={detail}" if detail else ""
    raise ValueError(f"Responses reply did not contain a `{tool_name}` function_call (status={reply.get('status')}).{extra}")


def _extract_tool_arguments(reply: dict[str, Any], tool_name: str) -> tuple[dict[str, Any], str]:
    message = reply["choices"][0]["message"]
    raw_content = message.get("content") or ""
    for call in message.get("tool_calls") or []:
        fn = call.get("function") or {}
        if fn.get("name") == tool_name:
            return json.loads(fn.get("arguments") or "{}"), raw_content
    # Fallback: some gateways return JSON in plain content
    text = raw_content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{") :]
    start, end = text.find("{"), text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1]), raw_content
    raise ValueError(f"Model reply did not contain a `{tool_name}` call.")


_NONEMPTY_REQUIRED_TEXT_KEYS = frozenset({
    "updated_skill_markdown",
    "joint_credit_assignment",
    "planner_directive",
    "thumb_directive",
    "four_finger_directive",
})


def _validate_tool_arguments(args: Any, tool_schema: dict[str, Any], tool_name: str) -> None:
    """Validate that parsed tool-call arguments contain every top-level required field.

    Catches rare malformed/corrupted JSON tool outputs that still parse as partial dicts
    (e.g., stray `},{` collapsing sibling fields and dropping `updated_skill_markdown`),
    raising `ValueError` so `call_tool()` automatically retries instead of silently accepting garbage.
    """
    if not isinstance(args, dict):
        raise ValueError(f"Tool `{tool_name}` arguments must be a JSON object, got {type(args).__name__}.")
    params = (tool_schema.get("function") or {}).get("parameters") or {}
    required = params.get("required") or []
    missing = [k for k in required if k not in args or args[k] is None]
    if missing:
        raise ValueError(
            f"Tool `{tool_name}` reply missing required field(s): {missing} (got keys={list(args.keys())})"
        )
    for k in required:
        if k in _NONEMPTY_REQUIRED_TEXT_KEYS and not str(args.get(k) or "").strip():
            raise ValueError(f"Tool `{tool_name}` reply returned empty required text field `{k}`.")
