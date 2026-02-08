#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Helper wrapper to run failure analysis and plot text cards",
    )
    parser.add_argument("--results", required=True)
    parser.add_argument("--manifest_q", required=True)
    parser.add_argument("--manifest_db", required=True)
    parser.add_argument("--positives", required=True)
    parser.add_argument("--out_dir", default="assets/failures")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--r_far", type=float, default=50.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cmd = [
        sys.executable,
        "scripts/analyze_failures.py",
        "--results",
        args.results,
        "--manifest_q",
        args.manifest_q,
        "--manifest_db",
        args.manifest_db,
        "--positives",
        args.positives,
        "--out_dir",
        args.out_dir,
        "--topk",
        str(args.topk),
        "--r_far",
        str(args.r_far),
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
