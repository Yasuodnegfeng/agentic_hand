#!/usr/bin/env python3
"""Generate lightweight Tactile Force Timeline SVG aligned 1-to-1 with round_XX_view0.png."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agentic_hand.timeline_viz import render_tactile_timeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial_dir", type=Path, help="Path to trial_XXX directory")
    parser.add_argument("--out", type=Path, default=None, help="Optional output SVG path")
    args = parser.parse_args()
    out = render_tactile_timeline(args.trial_dir, args.out)
    if out is None:
        raise SystemExit(f"No trace records found in {args.trial_dir}")
    print(f"Saved tactile timeline ({out.stat().st_size} bytes): {out}")


if __name__ == "__main__":
    main()
