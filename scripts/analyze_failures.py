#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
import csv
from typing import Any

import numpy as np

from bench.io import load_json, save_json
from bench.manifest import load_manifest


def _euclidean(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def _draw_failure_card(output_path: Path, payload: dict[str, Any]) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for failure card rendering") from exc

    lines = [
        f"Query: {payload['query_id']}  idx={payload['query_index']}",
        f"Query pos: {payload['query_pos']}",
        f"Top1: {payload['top1_id']}  idx={payload['top1_index']}",
        f"Top1 pos: {payload['top1_pos']}",
        f"Top1 score: {payload['top1_score']:.6f}",
        f"Top1 pos distance: {payload['top1_pos_distance']:.3f} m",
        f"Nearest positive distance: {payload['nearest_positive_distance']:.3f} m",
        f"Failure tags: {', '.join(payload['tags']) if payload['tags'] else 'none'}",
        "",
        "TopK:",
    ]
    for row in payload["topk"]:
        lines.append(
            f"  - rank={row['rank']} id={row['id']} score={row['score']:.6f} pos_dist={row['pos_distance']:.3f}m"
        )

    fig = plt.figure(figsize=(11, 6), dpi=140)
    ax = fig.add_subplot(111)
    ax.axis("off")
    ax.text(0.01, 0.99, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=10)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze failure cases from retrieval results.")
    parser.add_argument("--results", required=True, help="results.json from evaluator")
    parser.add_argument("--manifest_q", required=True, help="query manifest json")
    parser.add_argument("--manifest_db", required=True, help="db manifest json")
    parser.add_argument("--positives", required=True, help="positives json")
    parser.add_argument("--out_dir", default="assets/failures")
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--r_far", type=float, default=50.0)
    parser.add_argument("--aliasing_cosine_min", type=float, default=0.8)
    parser.add_argument("--aliasing_l2_max", type=float, default=1.0)
    parser.add_argument("--dynamic_thr", type=float, default=0.3)
    parser.add_argument("--sparse_npoints_thr", type=int, default=30000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    results = load_json(args.results)
    manifest_q = load_manifest(args.manifest_q)
    manifest_db = load_manifest(args.manifest_db)
    positives = load_json(args.positives)

    if not isinstance(positives, list):
        raise ValueError("positives must be a list")

    metric = str(results.get("metric", "cosine"))
    per_query = results.get("per_query", [])
    if not isinstance(per_query, list):
        raise ValueError("results.per_query must be a list")

    failure_rows: list[dict[str, Any]] = []

    for item in per_query:
        q_idx = int(item["query_index"])
        q_sample = manifest_q[q_idx]

        pos_indices = item.get("positives")
        if pos_indices is None and q_idx < len(positives):
            pos_indices = positives[q_idx]
        pos_indices = [int(v) for v in (pos_indices or [])]

        topk_indices = [int(v) for v in item.get("topk_indices", [])]
        topk_scores = [float(v) for v in item.get("topk_scores", [])]
        if not topk_indices:
            continue

        top1_idx = topk_indices[0]
        top1_score = topk_scores[0] if topk_scores else float("nan")
        if top1_idx in set(pos_indices):
            continue

        q_pos = np.asarray(q_sample.pos[:3], dtype=np.float64)
        db_top1 = manifest_db[top1_idx]
        top1_pos = np.asarray(db_top1.pos[:3], dtype=np.float64)
        top1_dist = _euclidean(q_pos, top1_pos)

        nearest_positive_distance = float("inf")
        if pos_indices:
            for pidx in pos_indices:
                db_pos = np.asarray(manifest_db[pidx].pos[:3], dtype=np.float64)
                nearest_positive_distance = min(nearest_positive_distance, _euclidean(q_pos, db_pos))
        else:
            nearest_positive_distance = float("nan")

        tags: list[str] = []

        is_sparse = False
        if q_sample.bucket is not None:
            is_sparse = q_sample.bucket == "sparse"
        elif q_sample.npoints is not None:
            is_sparse = q_sample.npoints < args.sparse_npoints_thr
        if is_sparse:
            tags.append("sparse")

        is_aliasing = False
        if top1_dist > args.r_far:
            if metric == "cosine":
                is_aliasing = top1_score >= args.aliasing_cosine_min
            elif metric == "l2":
                is_aliasing = top1_score <= args.aliasing_l2_max
            else:
                is_aliasing = True
        if is_aliasing:
            tags.append("aliasing_proxy")

        if q_sample.dynamic_ratio is not None and q_sample.dynamic_ratio >= args.dynamic_thr:
            tags.append("dynamic_proxy")

        topk_payload: list[dict[str, Any]] = []
        for rank, db_idx in enumerate(topk_indices[: args.topk], start=1):
            db_sample = manifest_db[db_idx]
            db_pos = np.asarray(db_sample.pos[:3], dtype=np.float64)
            dist = _euclidean(q_pos, db_pos)
            topk_payload.append(
                {
                    "rank": rank,
                    "id": db_sample.id,
                    "index": db_idx,
                    "score": topk_scores[rank - 1] if rank - 1 < len(topk_scores) else float("nan"),
                    "pos_distance": dist,
                }
            )

        failure_rows.append(
            {
                "query_index": q_idx,
                "query_id": q_sample.id,
                "query_pos": q_sample.pos[:3],
                "top1_index": top1_idx,
                "top1_id": db_top1.id,
                "top1_pos": db_top1.pos[:3],
                "top1_score": top1_score,
                "top1_pos_distance": top1_dist,
                "nearest_positive_distance": nearest_positive_distance,
                "num_positives": len(pos_indices),
                "tags": tags,
                "topk": topk_payload,
            }
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "query_index",
                "query_id",
                "top1_index",
                "top1_id",
                "top1_score",
                "top1_pos_distance",
                "nearest_positive_distance",
                "num_positives",
                "tags",
            ],
        )
        writer.writeheader()
        for row in failure_rows:
            writer.writerow(
                {
                    "query_index": row["query_index"],
                    "query_id": row["query_id"],
                    "top1_index": row["top1_index"],
                    "top1_id": row["top1_id"],
                    "top1_score": row["top1_score"],
                    "top1_pos_distance": row["top1_pos_distance"],
                    "nearest_positive_distance": row["nearest_positive_distance"],
                    "num_positives": row["num_positives"],
                    "tags": "|".join(row["tags"]),
                }
            )

    for row in failure_rows:
        _draw_failure_card(out_dir / f"fail_q{row['query_index']:06d}.png", row)

    num_queries = len(per_query)
    num_failures = len(failure_rows)
    failure_rate = float(num_failures / num_queries) if num_queries else 0.0

    slices = {
        "sparse": sum(1 for row in failure_rows if "sparse" in row["tags"]),
        "aliasing_proxy": sum(1 for row in failure_rows if "aliasing_proxy" in row["tags"]),
        "dynamic_proxy": sum(1 for row in failure_rows if "dynamic_proxy" in row["tags"]),
    }

    summary = {
        "num_queries": num_queries,
        "num_failures": num_failures,
        "failure_rate": failure_rate,
        "slices": slices,
        "summary_csv": str(summary_csv),
        "cards_dir": str(out_dir),
    }
    save_json(out_dir / "summary.json", summary)

    print(f"[failures] queries={num_queries} failures={num_failures} failure_rate={failure_rate:.6f}")
    print(
        f"[failures] sparse={slices['sparse']} aliasing={slices['aliasing_proxy']} dynamic={slices['dynamic_proxy']}"
    )
    print(f"[failures] summary: {summary_csv}")
    print(f"[failures] cards:   {out_dir}")


if __name__ == "__main__":
    main()

