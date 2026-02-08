#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import numpy as np

from bench.io import save_json
from bench.positives import build_positives, positives_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build positives list from query/db positions")
    parser.add_argument("--q_pos", type=Path, required=True, help="Path to q_pos.npy")
    parser.add_argument("--db_pos", type=Path, required=True, help="Path to db_pos.npy")
    parser.add_argument("--radius_m", type=float, default=25.0, help="Positive radius in meters")

    dim_group = parser.add_mutually_exclusive_group()
    dim_group.add_argument("--use_xy", action="store_true", help="Use XY distance (default)")
    dim_group.add_argument("--use_xyz", action="store_true", help="Use XYZ distance")

    parser.add_argument(
        "--out",
        type=Path,
        default=Path("positives.json"),
        help="Output positives JSON path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    q_pos = np.load(args.q_pos).astype(np.float64, copy=False)
    db_pos = np.load(args.db_pos).astype(np.float64, copy=False)

    use_dim = "xyz" if args.use_xyz else "xy"

    positives = build_positives(
        q_pos=q_pos,
        db_pos=db_pos,
        radius_m=args.radius_m,
        use_dim=use_dim,
    )

    save_json(args.out, positives)

    stats = positives_stats(positives)
    print(f"Saved positives to {args.out}")
    print(f"num_query={stats['num_query']}")
    print(f"num_empty={stats['num_empty']}")
    print(f"empty_ratio={stats['empty_ratio']:.6f}")
    print(f"avg_positives_per_query={stats['avg_positives_per_query']:.3f}")


if __name__ == "__main__":
    main()
