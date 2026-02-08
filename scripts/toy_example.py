#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import argparse

from bench.evaluator import evaluate_place_recognition
from bench.positives import build_positives


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a toy evaluator sanity-check example.")
    parser.add_argument("--num_db", type=int, default=200)
    parser.add_argument("--num_q", type=int, default=20)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--radius_m", type=float, default=25.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)

    n_db = int(args.num_db)
    n_q = int(args.num_q)
    d = int(args.dim)

    db_desc = rng.normal(size=(n_db, d)).astype(np.float32)
    db_desc /= np.linalg.norm(db_desc, axis=1, keepdims=True) + 1e-12

    gt_indices = rng.integers(low=0, high=n_db, size=(n_q,))
    q_desc = db_desc[gt_indices] + 0.01 * rng.normal(size=(n_q, d)).astype(np.float32)

    db_pos = rng.uniform(low=-100.0, high=100.0, size=(n_db, 3)).astype(np.float64)
    q_pos = db_pos[gt_indices] + rng.normal(scale=1.0, size=(n_q, 3)).astype(np.float64)

    positives = build_positives(q_pos=q_pos, db_pos=db_pos, radius_m=float(args.radius_m), use_dim="xy")

    results = evaluate_place_recognition(
        db_desc=db_desc,
        q_desc=q_desc,
        db_pos=db_pos,
        q_pos=q_pos,
        positives=positives,
        metric="cosine",
        topk=25,
    )

    print("[toy] recall@1:", f"{results['recall@1']:.6f}")
    print("[toy] recall@1%:", f"{results['recall@1%']:.6f}")
    if "mAP" in results:
        print("[toy] mAP:", f"{results['mAP']:.6f}")


if __name__ == "__main__":
    main()
