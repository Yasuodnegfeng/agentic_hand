#!/usr/bin/env python3
"""Zero-LLM-cost 20 FPS 1x real-time video recorder via exact trace replay.

Replays an already-verified successful episode's 3-Agent tool calls (`trace.jsonl`)
through the exact same BimanualRuntimeLoop + Verify + BimanualPrimitives stack
against a single Isaac Sim server launched with `--video-stride 5 --video-fps 20`,
producing a silky 20 FPS 1x real-time MP4 (and an accompanying smooth 2x MP4).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agentic_hand.bimanual_runtime import BimanualRuntimeLoop
from agentic_hand.llm_client import LLMCallRecord
from agentic_hand.protocol import HardwareRPCClient


class ReplayVLM:
    """Drop-in zero-cost VLM stub that replays recorded 3-Agent tool calls in exact order."""

    def __init__(self, trace_jsonl_path: Path) -> None:
        self.history: list[LLMCallRecord] = []
        self._queue: list[tuple[str, dict[str, Any]]] = []
        with trace_jsonl_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if rec.get("kind") != "negotiation":
                    continue
                for item in rec.get("transcript") or []:
                    agent = str(item.get("agent") or "")
                    output = dict(item.get("output") or {})
                    self._queue.append((agent, output))
        self._cursor = 0
        self.model = "trace-replay"
        self.wire_api = "replay"

    @property
    def total_calls(self) -> int:
        return len(self._queue)

    def call_tool(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        user_text: str,
        images_png: list[bytes],
        tool_schema: dict[str, Any],
    ) -> dict[str, Any]:
        if self._cursor >= len(self._queue):
            raise RuntimeError(
                f"ReplayVLM exhausted after {self._cursor} calls (requested {agent_name!r})."
            )
        rec_agent, out = self._queue[self._cursor]
        self._cursor += 1
        if rec_agent != agent_name and not (
            rec_agent.startswith("thumb") and agent_name.startswith("thumb")
        ):
            print(
                f"[replay] Warning: call #{self._cursor} expected {rec_agent!r}, got {agent_name!r}; continuing.",
                flush=True,
            )
        self.history.append(LLMCallRecord(agent_name=agent_name, latency_s=0.0, arguments=out, usage={}))
        return dict(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-trial",
        type=Path,
        required=True,
        help="Path to an existing successful trial dir containing trace.jsonl and result.json",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for 20 FPS demo")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "default_config.json")
    parser.add_argument("--task", type=str, required=True, help="Task key under `tasks` in config")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=19098)
    args = parser.parse_args()

    src_dir = args.source_trial.resolve()
    trace_jsonl = src_dir / "trace.jsonl"
    result_json = src_dir / "result.json"
    if not trace_jsonl.exists():
        raise FileNotFoundError(f"Missing trace.jsonl in {src_dir}")
    src_res = json.loads(result_json.read_text(encoding="utf-8")) if result_json.exists() else {}
    seed = int(src_res.get("seed", 623))
    n_rounds = int(src_res.get("rounds", 18))

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    cfg["tasks"][args.task]["max_agent_rounds"] = max(n_rounds, 1)
    cfg.setdefault("video", {})["enabled"] = True

    vlm = ReplayVLM(trace_jsonl)
    print(
        f"[replay] Loaded {vlm.total_calls} recorded 3-Agent tool calls from {trace_jsonl} "
        f"(seed={seed}, rounds={n_rounds}).",
        flush=True,
    )

    client = HardwareRPCClient(host=args.host, port=args.port, timeout_s=600.0)
    runtime = BimanualRuntimeLoop(
        cfg=cfg,
        task_name=args.task,
        client=client,
        vlm=vlm,
        output_dir=args.output_dir,
    )
    res = runtime.run_trial(trial_idx=0, seed=seed)

    trial_out = args.output_dir / "trial_000"
    mp4_1x = trial_out / "episode.mp4"
    mp4_2x = trial_out / "episode_2x_smooth.mp4"
    if mp4_1x.exists() and shutil.which("ffmpeg"):
        subprocess.run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", str(mp4_1x),
                "-filter:v", "setpts=0.5*PTS",
                "-r", "30",
                "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                str(mp4_2x),
            ],
            check=False,
        )

    print(
        f"\n[replay] DONE: success={res.get('success')} | rounds={res.get('rounds')} | "
        f"1x_20fps={mp4_1x} | 2x_smooth={mp4_2x}",
        flush=True,
    )


if __name__ == "__main__":
    main()
