#!/usr/bin/env python3
"""Run parallel Agentic-Hand evaluation across multiple GPUs (default: 8 GPUs, ports 19090..19097).

Example:
    export OPENAI_API_KEY=...
    /mnt/hwdata/zly/miniconda3/bin/python scripts/run_8gpu_eval.py \
        --task microwave_bowl_loading --trials 48 --seed 413 --max-rounds 10
"""

from __future__ import annotations

import argparse
import getpass
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def wait_port(host: str, port: int, timeout_s: float = 180.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with socket.create_connection((host, port), timeout=1.5):
                return True
        except OSError:
            time.sleep(2.0)
    return False


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return (max(0.0, center - half), min(1.0, center + half))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="microwave_bowl_loading")
    parser.add_argument("--trials", type=int, default=48, help="Total trials across all GPUs (default: 48)")
    parser.add_argument("--seed", type=int, default=413, help="Starting seed (consecutive seeds per trial)")
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="Comma-separated GPU IDs")
    parser.add_argument("--base-port", type=int, default=19090, help="Port = base_port + gpu_id")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--max-rounds", type=int, default=18)
    parser.add_argument("--model", default=None)
    parser.add_argument("--skill-mode", choices=["human", "compiled", "compiled_shared", "none"], default=None)
    parser.add_argument("--role-skills-dir", type=Path, default=None)
    parser.add_argument("--no-general-skills", action="store_true")
    parser.add_argument("--negotiation-mode", choices=["econ_tactile_equilibrium", "serial"], default=None)
    parser.add_argument("--no-tactile-probe", action="store_true")
    parser.add_argument("--no-fast-path", action="store_true")
    parser.add_argument("--no-video", action="store_true")
    parser.add_argument("--perception-mode", choices=["sim_gt", "sam3_multiview"], default=None)
    parser.add_argument("--sam3-url", default=None)
    parser.add_argument("--eval-split", choices=["dev", "test"], default=None)
    parser.add_argument("--require-frozen-bundle", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip() != ""]
    n_workers = len(gpus)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = args.output or (ROOT / "outputs" / args.task / f"8gpu-{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify all sim servers are listening
    ports = [args.base_port + g for g in gpus]
    print(f"[8gpu-eval] Checking {n_workers} sim servers on ports {ports}...", flush=True)
    for g, p in zip(gpus, ports):
        if not wait_port(args.host, p, timeout_s=180.0):
            raise RuntimeError(f"Sim server for GPU {g} on {args.host}:{p} not ready within 180s!")
    print(f"[8gpu-eval] All {n_workers} sim servers READY!", flush=True)

    # 2. Partition trials evenly across GPUs
    base_k, rem = divmod(args.trials, n_workers)
    shards: list[tuple[int, int, int, int]] = []  # (gpu, port, k_trials, start_seed)
    cur_seed = args.seed
    for idx, (g, p) in enumerate(zip(gpus, ports)):
        k = base_k + (1 if idx < rem else 0)
        if k > 0:
            shards.append((g, p, k, cur_seed))
            cur_seed += k

    # 2b. Prompt for API key ONCE in parent and pass to all 8 workers cleanly (no shared-stdin race!)
    worker_env = os.environ.copy()
    if not worker_env.get("OPENAI_API_KEY"):
        key = getpass.getpass("Enter OPENAI_API_KEY (shared across all 8 GPUs, input hidden): ").strip()
        if not key:
            raise RuntimeError("Empty OPENAI_API_KEY")
        worker_env["OPENAI_API_KEY"] = key

    # 3. Launch all workers concurrently
    procs: list[tuple[int, Path, subprocess.Popen]] = []
    t_start = time.monotonic()
    for g, p, k, s in shards:
        sub_out = out_dir / f"gpu{g}"
        sub_out.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / f"gpu{g}.log"
        cmd = [
            sys.executable,
            str(ROOT / "scripts" / "run_agentic_episode.py"),
            "--task", args.task,
            "--host", args.host,
            "--port", str(p),
            "--trials", str(k),
            "--seed", str(s),
            "--max-rounds", str(args.max_rounds),
            "--output", str(sub_out),
        ]
        if args.model:
            cmd += ["--model", args.model]
        if args.skill_mode:
            cmd += ["--skill-mode", args.skill_mode]
        if args.role_skills_dir is not None:
            cmd += ["--role-skills-dir", str(args.role_skills_dir)]
        if args.no_general_skills:
            cmd.append("--no-general-skills")
        if args.negotiation_mode:
            cmd += ["--negotiation-mode", args.negotiation_mode]
        if args.no_tactile_probe:
            cmd.append("--no-tactile-probe")
        if args.no_fast_path:
            cmd.append("--no-fast-path")
        if args.no_video:
            cmd.append("--no-video")
        if args.perception_mode:
            cmd += ["--perception-mode", args.perception_mode]
        if args.sam3_url:
            cmd += ["--sam3-url", args.sam3_url]
        if args.eval_split:
            cmd += ["--eval-split", args.eval_split]
        if args.require_frozen_bundle:
            cmd.append("--require-frozen-bundle")
        print(f"[8gpu-eval] Starting GPU {g} (port {p}): {k} trials, seeds {s}..{s + k - 1} -> {sub_out}", flush=True)
        fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, env=worker_env)
        procs.append((g, sub_out, proc))

    # 4. Wait & report progress
    exit_codes: dict[int, int] = {}
    for g, _, proc in procs:
        exit_codes[g] = proc.wait()
        print(f"[8gpu-eval] GPU {g} finished (exit_code={exit_codes[g]})", flush=True)

    # 5. Aggregate all trial results across the 8 shards
    all_trials: list[dict] = []
    total_tokens = 0
    total_cost = 0.0
    for g, sub_out, _ in procs:
        summ_path = sub_out / "summary.json"
        if summ_path.is_file():
            data = json.loads(summ_path.read_text(encoding="utf-8"))
            for t in data.get("trials", []):
                t["gpu"] = g
                all_trials.append(t)
                tu = t.get("token_usage") or {}
                total_tokens += int(tu.get("total_tokens", 0))
                total_cost += float(tu.get("estimated_cost_usd", 0.0))

    n_done = len(all_trials)
    n_succ = sum(1 for t in all_trials if t.get("success"))
    n_req = int(args.trials)
    workers_ok = bool(exit_codes) and all(int(v) == 0 for v in exit_codes.values())
    batch_complete = (n_done >= n_req) and workers_ok
    lo, hi = wilson_ci(n_succ, n_done)
    lo_req, hi_req = wilson_ci(n_succ, n_req)
    mean_rounds = sum(float(t.get("rounds", 0)) for t in all_trials) / max(1, n_done)
    combined = {
        "task": args.task,
        "gpus": gpus,
        "requested_trials": n_req,
        "completed_trials": n_done,
        "missing_trials": max(0, n_req - n_done),
        "coverage": round(n_done / max(1, n_req), 4),
        "batch_status": "COMPLETE" if batch_complete else "INCOMPLETE_INVALID",
        "batch_complete": batch_complete,
        "successes": n_succ,
        # Headline success rate is ONLY defined for a complete batch (denominator = requested episodes).
        "success_rate": round(n_succ / max(1, n_req), 4) if batch_complete else None,
        "wilson_95_ci": [round(lo_req, 4), round(hi_req, 4)] if batch_complete else None,
        # Diagnostic-only views for incomplete batches (never publish as the benchmark success rate):
        "success_rate_completed_only": round(n_succ / max(1, n_done), 4),
        "wilson_95_ci_completed_only": [round(lo, 4), round(hi, 4)],
        "success_rate_missing_as_failure": round(n_succ / max(1, n_req), 4),
        "mean_rounds": round(mean_rounds, 2),
        "total_tokens": total_tokens,
        "estimated_cost_usd": round(total_cost, 4),
        "wall_time_s": round(time.monotonic() - t_start, 1),
        "worker_exit_codes": exit_codes,
        "trials": all_trials,
    }
    (out_dir / "combined_summary.json").write_text(
        json.dumps(combined, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n================ 8-GPU COMBINED SUMMARY ================", flush=True)
    print(json.dumps({k: v for k, v in combined.items() if k != "trials"}, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved to: {out_dir / 'combined_summary.json'}", flush=True)
    if not batch_complete:
        print(
            f"\n[8gpu-eval] ERROR: INCOMPLETE batch ({n_done}/{n_req} trials, worker_exit_codes={exit_codes}). "
            "success_rate is withheld (null); re-run the missing episode identities before reporting.",
            flush=True,
        )
        sys.exit(2)


if __name__ == "__main__":
    main()
