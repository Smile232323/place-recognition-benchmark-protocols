#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from time import perf_counter
from typing import Any

import numpy as np
import yaml

from bench.datasets.mulran import MulRanAdapter, MulRanConfig
from bench.datasets.oxford import OxfordAdapter, OxfordConfig
from bench.datasets.common import PoseParseConfig
from bench.evaluator import evaluate_place_recognition
from bench.io import save_json
from bench.manifest import (
    filter_samples,
    infer_buckets_from_npoints,
    load_manifest,
    manifest_ids,
    manifest_pos,
)
from bench.positives import build_positives


def _elapsed_ms(start_time: float) -> float:
    return float((perf_counter() - start_time) * 1000.0)


def _load_protocol(path: str) -> tuple[str, dict[str, Any]]:
    with Path(path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Protocol YAML must parse to a dict")
    return str(cfg.get("name", Path(path).stem)), cfg


def _prepare_domain(domain: str, cfg: dict[str, Any], out_db: str, out_q: str, force: bool) -> None:
    out_db_path = Path(out_db)
    out_q_path = Path(out_q)
    if out_db_path.exists() and out_q_path.exists() and not force:
        return

    pose_parse = PoseParseConfig(
        pose_format=str(cfg.get("pose_format", "auto")),
        csv_timestamp_col=str(cfg.get("timestamp_col", "timestamp")),
        csv_x_col=str(cfg.get("x_col", "x")),
        csv_y_col=str(cfg.get("y_col", "y")),
        csv_z_col=str(cfg.get("z_col", "z")),
        txt_delimiter=cfg.get("txt_delimiter"),
        txt_timestamp_index=(
            int(cfg["txt_timestamp_index"])
            if cfg.get("txt_timestamp_index") is not None
            else None
        ),
        txt_x_index=int(cfg.get("txt_x_index", 1)),
        txt_y_index=int(cfg.get("txt_y_index", 2)),
        txt_z_index=int(cfg.get("txt_z_index", 3)),
        npy_timestamp_index=(
            int(cfg["npy_timestamp_index"])
            if cfg.get("npy_timestamp_index") is not None
            else None
        ),
        npy_x_index=int(cfg.get("npy_x_index", 1)),
        npy_y_index=int(cfg.get("npy_y_index", 2)),
        npy_z_index=int(cfg.get("npy_z_index", 3)),
    )

    if domain == "oxford":
        adapter = OxfordAdapter(
            OxfordConfig(
                data_root=cfg["data_root"],
                sequences=list(cfg["sequences"]),
                pose_file_relpath=cfg.get("pose_file_relpath", "poses.csv"),
                scan_relpath=cfg.get("scan_relpath", "pointclouds"),
                scan_extensions=tuple(cfg.get("scan_ext", [".bin", ".pcd", ".ply"])),
                db_stride=int(cfg.get("db_stride", 10)),
                q_stride=int(cfg.get("q_stride", 10)),
                split_seed=int(cfg.get("split_seed", 42)),
                pose_parse=pose_parse,
            )
        )
    elif domain == "mulran":
        adapter = MulRanAdapter(
            MulRanConfig(
                data_root=cfg["data_root"],
                sequences=list(cfg["sequences"]),
                pose_file_relpath=cfg.get("pose_file_relpath", "poses.csv"),
                scan_relpath=cfg.get("scan_relpath", "Ouster"),
                scan_extensions=tuple(cfg.get("scan_ext", [".bin", ".pcd", ".ply"])),
                db_stride=int(cfg.get("db_stride", 10)),
                q_stride=int(cfg.get("q_stride", 10)),
                split_seed=int(cfg.get("split_seed", 42)),
                pose_parse=pose_parse,
            )
        )
    else:
        raise ValueError(f"Unsupported domain: {domain}")

    adapter.write_manifests(str(out_db_path), str(out_q_path))


def _bucketize(samples, bucketing_cfg: dict[str, Any]) -> list[str]:
    field = str(bucketing_cfg.get("field", "npoints"))
    if field == "bucket":
        return [sample.bucket if sample.bucket is not None else "unknown" for sample in samples]
    if field == "npoints":
        thresholds = bucketing_cfg.get("thresholds", {})
        dense_thr = int(thresholds.get("dense", 60000))
        medium_thr = int(thresholds.get("medium", 30000))
        return infer_buckets_from_npoints(samples, dense_thr=dense_thr, medium_thr=medium_thr)

    labels: list[str] = []
    for sample in samples:
        value = sample.extra.get(field)
        labels.append("unknown" if value is None else str(value))
    return labels


def _extract_manifest_float_field(samples, field: str, split_name: str) -> np.ndarray:
    values: list[float] = []
    for idx, sample in enumerate(samples):
        raw = sample.extra.get(field)
        if raw is None and hasattr(sample, field):
            raw = getattr(sample, field)
        if raw is None:
            raise ValueError(
                f"Yaw filter requires field '{field}' in {split_name} manifest. "
                f"Missing at sample index={idx}, id={sample.id}"
            )
        try:
            values.append(float(raw))
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Field '{field}' in {split_name} manifest must be numeric. "
                f"Got {raw!r} at sample index={idx}, id={sample.id}"
            ) from exc
    return np.asarray(values, dtype=np.float64)


def _resolve_yaw_filter(
    retrieval_cfg: dict[str, Any],
    db_samples,
    q_samples,
) -> tuple[np.ndarray | None, np.ndarray | None, float | None, str, str | None, str | None]:
    yaw_cfg = retrieval_cfg.get("yaw", {})

    if isinstance(yaw_cfg, dict) and yaw_cfg:
        enabled = bool(yaw_cfg.get("enabled", False))
        if not enabled:
            return None, None, None, "deg", None, None
        max_diff = yaw_cfg.get("max_diff_deg", yaw_cfg.get("max_yaw_diff_deg"))
        if max_diff is None:
            raise ValueError("retrieval.yaw.max_diff_deg (or max_yaw_diff_deg) is required")
        q_field = str(yaw_cfg.get("q_field", "yaw"))
        db_field = str(yaw_cfg.get("db_field", "yaw"))
        yaw_unit = str(yaw_cfg.get("unit", yaw_cfg.get("yaw_unit", "deg")))
    else:
        max_diff = retrieval_cfg.get("max_yaw_diff_deg")
        if max_diff is None:
            return None, None, None, "deg", None, None
        q_field = str(retrieval_cfg.get("q_yaw_field", "yaw"))
        db_field = str(retrieval_cfg.get("db_yaw_field", "yaw"))
        yaw_unit = str(retrieval_cfg.get("yaw_unit", "deg"))

    q_yaw = _extract_manifest_float_field(q_samples, q_field, split_name="query")
    db_yaw = _extract_manifest_float_field(db_samples, db_field, split_name="database")
    return q_yaw, db_yaw, float(max_diff), yaw_unit, q_field, db_field


def _evaluate(
    db_desc: np.ndarray,
    q_desc: np.ndarray,
    db_samples,
    q_samples,
    retrieval_cfg: dict[str, Any],
) -> dict[str, Any]:
    db_pos = manifest_pos(db_samples)
    q_pos = manifest_pos(q_samples)
    db_ids = manifest_ids(db_samples)
    q_ids = manifest_ids(q_samples)

    q_yaw, db_yaw, max_yaw_diff_deg, yaw_unit, q_field, db_field = _resolve_yaw_filter(
        retrieval_cfg=retrieval_cfg,
        db_samples=db_samples,
        q_samples=q_samples,
    )

    positives = build_positives(
        q_pos=q_pos,
        db_pos=db_pos,
        radius_m=float(retrieval_cfg.get("positives_radius_m", 25.0)),
        use_dim=str(retrieval_cfg.get("use_dim", "xy")),
        q_yaw=q_yaw,
        db_yaw=db_yaw,
        max_yaw_diff_deg=max_yaw_diff_deg,
        yaw_unit=yaw_unit,
    )

    out = evaluate_place_recognition(
        db_desc=db_desc,
        q_desc=q_desc,
        db_pos=db_pos,
        q_pos=q_pos,
        positives=positives,
        db_ids=db_ids,
        q_ids=q_ids,
        metric=str(retrieval_cfg.get("metric", "cosine")),
        topk=int(retrieval_cfg.get("topk", 25)),
        batch_size=int(retrieval_cfg.get("batch_size", 1024)),
        compute_map=bool(retrieval_cfg.get("compute_map", True)),
    )

    if max_yaw_diff_deg is not None:
        out["yaw_filter"] = {
            "enabled": True,
            "max_yaw_diff_deg": float(max_yaw_diff_deg),
            "yaw_unit": yaw_unit,
            "q_field": q_field,
            "db_field": db_field,
        }

    return out


def _run_cross_dataset(name: str, cfg: dict[str, Any], run_dir: Path, force_prepare: bool) -> dict[str, Any]:
    _ = str(cfg.get("train_domain", ""))
    test_domain = str(cfg["test_domain"])
    timings_ms: dict[str, float] = {}
    total_start = perf_counter()

    prepare_cfg_all = cfg.get("prepare", {})
    if test_domain not in prepare_cfg_all:
        raise KeyError(f"prepare section missing test domain config: {test_domain}")

    paths_cfg = cfg.get("paths", {})
    db_manifest = paths_cfg.get("db_manifest", f"data/{test_domain}/manifest_db.json")
    q_manifest = paths_cfg.get("q_manifest", f"data/{test_domain}/manifest_q.json")

    prepare_start = perf_counter()
    try:
        _prepare_domain(test_domain, prepare_cfg_all[test_domain], db_manifest, q_manifest, force_prepare)
    except Exception as exc:
        timings_ms["prepare"] = _elapsed_ms(prepare_start)
        timings_ms["total"] = _elapsed_ms(total_start)
        status = {
            "status": "skipped_prepare_failed",
            "protocol": name,
            "type": "cross_dataset",
            "error": str(exc),
            "runtime_ms": timings_ms,
        }
        save_json(run_dir / "metrics.json", status)
        return status
    timings_ms["prepare"] = _elapsed_ms(prepare_start)

    desc_cfg = cfg.get("descriptors", {})
    db_desc_path = desc_cfg.get("db")
    q_desc_path = desc_cfg.get("q")
    if not db_desc_path or not q_desc_path:
        raise ValueError("descriptors.db and descriptors.q are required")

    if not Path(db_desc_path).exists() or not Path(q_desc_path).exists():
        timings_ms["total"] = _elapsed_ms(total_start)
        status = {
            "status": "skipped_missing_descriptors",
            "missing": {"db": str(db_desc_path), "q": str(q_desc_path)},
            "protocol": name,
            "type": "cross_dataset",
            "runtime_ms": timings_ms,
        }
        save_json(run_dir / "metrics.json", status)
        return status

    load_start = perf_counter()
    db_samples = load_manifest(db_manifest)
    q_samples = load_manifest(q_manifest)
    db_desc = np.load(db_desc_path).astype(np.float32)
    q_desc = np.load(q_desc_path).astype(np.float32)
    if db_desc.shape[0] != len(db_samples):
        raise ValueError("db_desc rows do not match db manifest")
    if q_desc.shape[0] != len(q_samples):
        raise ValueError("q_desc rows do not match q manifest")
    timings_ms["load_inputs"] = _elapsed_ms(load_start)

    eval_start = perf_counter()
    metrics = _evaluate(
        db_desc=db_desc,
        q_desc=q_desc,
        db_samples=db_samples,
        q_samples=q_samples,
        retrieval_cfg=cfg.get("retrieval", {}),
    )
    timings_ms["evaluate"] = _elapsed_ms(eval_start)
    timings_ms["total"] = _elapsed_ms(total_start)

    metrics["protocol"] = name
    metrics["type"] = "cross_dataset"
    metrics["test_domain"] = test_domain
    metrics["runtime_ms"] = timings_ms
    save_json(run_dir / "metrics.json", metrics)
    return metrics


def _run_cross_distance(name: str, cfg: dict[str, Any], run_dir: Path, force_prepare: bool) -> dict[str, Any]:
    domain = str(cfg["domain"])
    timings_ms: dict[str, float] = {}
    total_start = perf_counter()

    prepare_cfg_all = cfg.get("prepare", {})
    prep_cfg = prepare_cfg_all[domain] if domain in prepare_cfg_all else prepare_cfg_all

    paths_cfg = cfg.get("paths", {})
    db_manifest = paths_cfg.get("db_manifest", f"data/{domain}/manifest_db.json")
    q_manifest = paths_cfg.get("q_manifest", f"data/{domain}/manifest_q.json")

    prepare_start = perf_counter()
    try:
        _prepare_domain(domain, prep_cfg, db_manifest, q_manifest, force_prepare)
    except Exception as exc:
        timings_ms["prepare"] = _elapsed_ms(prepare_start)
        timings_ms["total"] = _elapsed_ms(total_start)
        status = {
            "status": "skipped_prepare_failed",
            "protocol": name,
            "type": "cross_distance",
            "error": str(exc),
            "runtime_ms": timings_ms,
        }
        save_json(run_dir / "metrics.json", status)
        return status
    timings_ms["prepare"] = _elapsed_ms(prepare_start)

    desc_cfg = cfg.get("descriptors", {})
    db_desc_path = desc_cfg.get("db")
    q_desc_path = desc_cfg.get("q")
    if not db_desc_path or not q_desc_path:
        raise ValueError("descriptors.db and descriptors.q are required")

    if not Path(db_desc_path).exists() or not Path(q_desc_path).exists():
        timings_ms["total"] = _elapsed_ms(total_start)
        status = {
            "status": "skipped_missing_descriptors",
            "missing": {"db": str(db_desc_path), "q": str(q_desc_path)},
            "protocol": name,
            "type": "cross_distance",
            "runtime_ms": timings_ms,
        }
        save_json(run_dir / "metrics.json", status)
        return status

    load_start = perf_counter()
    db_samples = load_manifest(db_manifest)
    q_samples = load_manifest(q_manifest)
    db_desc_all = np.load(db_desc_path).astype(np.float32)
    q_desc_all = np.load(q_desc_path).astype(np.float32)
    if db_desc_all.shape[0] != len(db_samples):
        raise ValueError("db_desc rows do not match db manifest")
    if q_desc_all.shape[0] != len(q_samples):
        raise ValueError("q_desc rows do not match q manifest")
    timings_ms["load_inputs"] = _elapsed_ms(load_start)

    bucket_start = perf_counter()
    bucketing_cfg = cfg.get("bucketing", {})
    db_bucket_labels = _bucketize(db_samples, bucketing_cfg)
    q_bucket_labels = _bucketize(q_samples, bucketing_cfg)

    train_buckets = set(str(v) for v in bucketing_cfg.get("train_buckets", ["dense", "medium"]))
    test_buckets = set(str(v) for v in bucketing_cfg.get("test_buckets", ["sparse"]))

    db_keep = [idx for idx, label in enumerate(db_bucket_labels) if label in train_buckets]
    q_keep = [idx for idx, label in enumerate(q_bucket_labels) if label in test_buckets]
    timings_ms["bucket_filter"] = _elapsed_ms(bucket_start)

    if len(db_keep) == 0 or len(q_keep) == 0:
        timings_ms["total"] = _elapsed_ms(total_start)
        status = {
            "status": "skipped_empty_bucket_split",
            "protocol": name,
            "type": "cross_distance",
            "domain": domain,
            "db_buckets": sorted(train_buckets),
            "q_buckets": sorted(test_buckets),
            "num_db_after_bucket": len(db_keep),
            "num_q_after_bucket": len(q_keep),
            "unique_db_bucket_labels": sorted(set(db_bucket_labels)),
            "unique_q_bucket_labels": sorted(set(q_bucket_labels)),
            "hint": (
                "No samples left after bucketing. Add 'npoints' or explicit 'bucket' field "
                "to manifests, or adjust bucketing thresholds/lists."
            ),
            "runtime_ms": timings_ms,
        }
        save_json(run_dir / "metrics.json", status)
        return status

    db_samples_sub = filter_samples(db_samples, db_keep)
    q_samples_sub = filter_samples(q_samples, q_keep)
    db_desc = db_desc_all[db_keep]
    q_desc = q_desc_all[q_keep]

    eval_start = perf_counter()
    metrics = _evaluate(
        db_desc=db_desc,
        q_desc=q_desc,
        db_samples=db_samples_sub,
        q_samples=q_samples_sub,
        retrieval_cfg=cfg.get("retrieval", {}),
    )
    timings_ms["evaluate"] = _elapsed_ms(eval_start)
    timings_ms["total"] = _elapsed_ms(total_start)

    metrics["protocol"] = name
    metrics["type"] = "cross_distance"
    metrics["domain"] = domain
    metrics["db_buckets"] = sorted(train_buckets)
    metrics["q_buckets"] = sorted(test_buckets)
    metrics["num_db_after_bucket"] = len(db_samples_sub)
    metrics["num_q_after_bucket"] = len(q_samples_sub)
    metrics["runtime_ms"] = timings_ms
    save_json(run_dir / "metrics.json", metrics)
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run benchmarking protocol from YAML.")
    parser.add_argument("--protocol", required=True, help="Path to protocol YAML")
    parser.add_argument("--run_name", default=None, help="Optional run directory name")
    parser.add_argument("--force_prepare", action="store_true", help="Regenerate manifests")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    protocol_name, cfg = _load_protocol(args.protocol)
    run_name = args.run_name or protocol_name
    run_dir = Path("runs") / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    ptype = str(cfg.get("type", "cross_dataset"))
    if ptype == "cross_dataset":
        out = _run_cross_dataset(protocol_name, cfg, run_dir, args.force_prepare)
    elif ptype == "cross_distance":
        out = _run_cross_distance(protocol_name, cfg, run_dir, args.force_prepare)
    else:
        raise ValueError(f"Unsupported protocol type: {ptype}")

    print(f"[protocol] name={protocol_name} type={ptype}")
    if out.get("status") == "skipped_missing_descriptors":
        print("[protocol] skipped: descriptor files are missing")
    elif out.get("status") == "skipped_prepare_failed":
        print("[protocol] skipped: prepare failed")
        print(f"[protocol] error: {out.get('error', '')}")
    elif out.get("status") == "skipped_empty_bucket_split":
        print("[protocol] skipped: empty subset after bucket filtering")
        print(f"[protocol] hint: {out.get('hint', '')}")
    else:
        print(f"[protocol] recall@1={out['recall@1']:.6f}")
        print(f"[protocol] recall@1%={out['recall@1%']:.6f}")
        if "mAP" in out:
            print(f"[protocol] mAP={out['mAP']:.6f}")

    runtime_ms = out.get("runtime_ms", {})
    if isinstance(runtime_ms, dict) and "total" in runtime_ms:
        print(f"[protocol] runtime_total_ms={float(runtime_ms['total']):.3f}")

    print(f"[protocol] metrics saved: {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
