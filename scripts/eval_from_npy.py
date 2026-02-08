#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import numpy as np

from bench.evaluator import evaluate_place_recognition
from bench.io import load_json, save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate place recognition from npy descriptors and positives.",
    )
    parser.add_argument("--db_desc", type=Path, required=True, help="Path to db_desc.npy")
    parser.add_argument("--q_desc", type=Path, required=True, help="Path to q_desc.npy")
    parser.add_argument("--db_pos", type=Path, required=True, help="Path to db_pos.npy")
    parser.add_argument("--q_pos", type=Path, required=True, help="Path to q_pos.npy")
    parser.add_argument(
        "--positives",
        type=Path,
        required=True,
        help="Path to positives.json (list[list[int]])",
    )
    parser.add_argument(
        "--q_ids",
        type=Path,
        default=None,
        help="Optional JSON list[str] query IDs",
    )
    parser.add_argument(
        "--db_ids",
        type=Path,
        default=None,
        help="Optional JSON list[str] db IDs",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="cosine",
        choices=["cosine", "l2"],
        help="Retrieval metric",
    )
    parser.add_argument("--topk", type=int, default=25, help="Top-K results to save per query")
    parser.add_argument("--batch_size", type=int, default=1024, help="Batch size for similarity computation")
    parser.add_argument(
        "--no_map",
        action="store_true",
        help="Disable mAP computation",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("results.json"),
        help="Output results JSON path (default: results.json)",
    )
    parser.add_argument(
        "--results_json",
        type=Path,
        default=None,
        help="Deprecated alias of --out",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    db_desc = np.load(args.db_desc).astype(np.float32, copy=False)
    q_desc = np.load(args.q_desc).astype(np.float32, copy=False)
    db_pos = np.load(args.db_pos).astype(np.float64, copy=False)
    q_pos = np.load(args.q_pos).astype(np.float64, copy=False)

    positives_raw = load_json(args.positives)
    if isinstance(positives_raw, dict) and "positives" in positives_raw:
        positives_raw = positives_raw["positives"]
    if not isinstance(positives_raw, list):
        raise ValueError("positives json must be list[list[int]] or {'positives': list[list[int]]}")

    positives: list[list[int]] = []
    for row in positives_raw:
        if row is None:
            positives.append([])
            continue
        if not isinstance(row, list):
            raise ValueError("each positives row must be a list")
        positives.append([int(v) for v in row])

    q_ids = load_json(args.q_ids) if args.q_ids is not None else None
    db_ids = load_json(args.db_ids) if args.db_ids is not None else None

    results = evaluate_place_recognition(
        db_desc=db_desc,
        q_desc=q_desc,
        db_pos=db_pos,
        q_pos=q_pos,
        positives=positives,
        q_ids=q_ids,
        db_ids=db_ids,
        metric=args.metric,
        topk=args.topk,
        batch_size=args.batch_size,
        compute_map=not args.no_map,
    )

    out_path = args.results_json if args.results_json is not None else args.out

    print(f"[eval] metric={results['metric']}")
    print(f"[eval] num_db={results['num_db']} num_query={results['num_query']}")
    print(f"[eval] recall@1={results['recall@1']:.6f}")
    print(f"[eval] recall@1%={results['recall@1%']:.6f} (k={results['one_percent_k']})")
    if "mAP" in results:
        print(f"[eval] mAP={results['mAP']:.6f}")

    save_json(out_path, results)
    print(f"[eval] saved: {out_path}")


if __name__ == "__main__":
    main()
