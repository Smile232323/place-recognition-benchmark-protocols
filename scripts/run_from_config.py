#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run prepare/extract/eval pipeline using a single local config file.",
    )
    parser.add_argument(
        "--config_module",
        default="bench.local_config",
        help="Python module exposing get_local_benchmark_config()",
    )
    parser.add_argument(
        "--baselines",
        default=None,
        help="Comma-separated baseline names (default: all enabled in config)",
    )
    parser.add_argument("--skip_prepare", action="store_true", help="Skip prepare stage")
    parser.add_argument("--skip_eval", action="store_true", help="Skip protocol eval stage")
    parser.add_argument("--dry_run", action="store_true", help="Print commands without executing")
    return parser.parse_args()


def _load_cfg(module_name: str) -> dict[str, Any]:
    module = importlib.import_module(module_name)
    fn = getattr(module, "get_local_benchmark_config", None)
    if not callable(fn):
        raise AttributeError(
            f"{module_name} must provide callable get_local_benchmark_config()"
        )
    cfg = fn()
    if not isinstance(cfg, dict):
        raise TypeError("get_local_benchmark_config() must return dict")
    return cfg


def _run(cmd: list[str], dry_run: bool) -> None:
    print("[run_from_config]", " ".join(cmd))
    if dry_run:
        return
    subprocess.run(cmd, check=True)


def _placeholder(path_text: str | None) -> bool:
    if path_text is None:
        return True
    text = str(path_text).strip()
    return text == "" or "CHANGE_ME" in text or ("<" in text and ">" in text)


def _prepare_cmd(dataset: str, cfg: dict[str, Any]) -> list[str]:
    if dataset == "oxford":
        script = "scripts/prepare_oxford.py"
    elif dataset == "mulran":
        script = "scripts/prepare_mulran.py"
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    cmd: list[str] = [
        sys.executable,
        script,
        "--data_root",
        str(cfg["data_root"]),
        "--sequences",
        *[str(v) for v in cfg["sequences"]],
        "--pose_file_relpath",
        str(cfg.get("pose_file_relpath", "poses.csv")),
        "--scan_relpath",
        str(cfg.get("scan_relpath", "pointclouds" if dataset == "oxford" else "Ouster")),
        "--db_stride",
        str(int(cfg.get("db_stride", 10))),
        "--q_stride",
        str(int(cfg.get("q_stride", 10))),
        "--split_seed",
        str(int(cfg.get("split_seed", 42))),
        "--pose_format",
        str(cfg.get("pose_format", "auto")),
        "--timestamp_col",
        str(cfg.get("timestamp_col", "timestamp")),
        "--x_col",
        str(cfg.get("x_col", "x")),
        "--y_col",
        str(cfg.get("y_col", "y")),
        "--z_col",
        str(cfg.get("z_col", "z")),
        "--txt_x_index",
        str(int(cfg.get("txt_x_index", 1))),
        "--txt_y_index",
        str(int(cfg.get("txt_y_index", 2))),
        "--txt_z_index",
        str(int(cfg.get("txt_z_index", 3))),
        "--npy_x_index",
        str(int(cfg.get("npy_x_index", 1))),
        "--npy_y_index",
        str(int(cfg.get("npy_y_index", 2))),
        "--npy_z_index",
        str(int(cfg.get("npy_z_index", 3))),
        "--out_db",
        str(cfg.get("out_db", f"data/{dataset}/manifest_db.json")),
        "--out_q",
        str(cfg.get("out_q", f"data/{dataset}/manifest_q.json")),
    ]

    if cfg.get("txt_delimiter") is not None:
        cmd.extend(["--txt_delimiter", str(cfg["txt_delimiter"])])

    if cfg.get("txt_timestamp_index") is not None:
        cmd.extend(["--txt_timestamp_index", str(int(cfg["txt_timestamp_index"]))])

    if cfg.get("npy_timestamp_index") is not None:
        cmd.extend(["--npy_timestamp_index", str(int(cfg["npy_timestamp_index"]))])

    scan_ext = cfg.get("scan_ext", [".bin", ".pcd", ".ply"])
    if isinstance(scan_ext, list) and scan_ext:
        cmd.extend(["--scan_ext", *[str(v) for v in scan_ext]])

    return cmd


def _extract_cmd(
    baseline: str,
    baseline_cfg: dict[str, Any],
    extract_cfg: dict[str, Any],
    manifest: str,
    out_npy: str,
) -> list[str]:
    cmd: list[str] = [
        sys.executable,
        "scripts/extract_desc.py",
        "--baseline",
        baseline,
        "--repo_root",
        str(baseline_cfg["repo_root"]),
        "--ckpt",
        str(baseline_cfg["ckpt"]),
        "--manifest",
        manifest,
        "--out",
        out_npy,
        "--device",
        str(extract_cfg.get("device", "auto")),
        "--batch_size",
        str(int(extract_cfg.get("batch_size", 8))),
        "--num_points",
        str(int(extract_cfg.get("num_points", 4096))),
        "--quantization_size",
        str(float(extract_cfg.get("quantization_size", 0.01))),
    ]

    if bool(extract_cfg.get("fp16", False)):
        cmd.append("--fp16")

    if baseline_cfg.get("config"):
        cmd.extend(["--config", str(baseline_cfg["config"])])
    if baseline_cfg.get("model_config"):
        cmd.extend(["--model_config", str(baseline_cfg["model_config"])])

    return cmd


def _materialize_protocol(
    protocol_path: str,
    db_desc: str,
    q_desc: str,
    manifest_db: str,
    manifest_q: str,
    baseline: str,
    out_path: Path,
) -> None:
    with Path(protocol_path).open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError("Protocol YAML must parse to dict")

    if "descriptors" not in cfg or not isinstance(cfg["descriptors"], dict):
        cfg["descriptors"] = {}
    cfg["descriptors"]["db"] = db_desc
    cfg["descriptors"]["q"] = q_desc

    if "paths" not in cfg or not isinstance(cfg["paths"], dict):
        cfg["paths"] = {}
    cfg["paths"]["db_manifest"] = manifest_db
    cfg["paths"]["q_manifest"] = manifest_q

    cfg["name"] = f"{cfg.get('name', 'protocol')}_{baseline}"

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def _select_baselines(cfg: dict[str, Any], arg_value: str | None) -> list[str]:
    all_cfg = cfg.get("baselines", {})
    if not isinstance(all_cfg, dict):
        raise TypeError("config['baselines'] must be dict")

    if arg_value:
        out = [v.strip() for v in arg_value.split(",") if v.strip()]
    else:
        out = [name for name, value in all_cfg.items() if isinstance(value, dict) and bool(value.get("enabled", True))]

    if not out:
        raise ValueError("No baselines selected")

    unknown = [b for b in out if b not in all_cfg]
    if unknown:
        raise ValueError(f"Unknown baselines in selection: {unknown}. Available: {list(all_cfg.keys())}")

    return out


def main() -> None:
    args = parse_args()
    cfg = _load_cfg(args.config_module)

    prepare_cfg_all = cfg.get("prepare", {})
    eval_cfg = cfg.get("evaluation", {})
    extract_cfg = cfg.get("extract", {})
    baselines_cfg = cfg.get("baselines", {})

    if not isinstance(prepare_cfg_all, dict):
        raise TypeError("config['prepare'] must be dict")
    if not isinstance(eval_cfg, dict):
        raise TypeError("config['evaluation'] must be dict")
    if not isinstance(extract_cfg, dict):
        raise TypeError("config['extract'] must be dict")
    if not isinstance(baselines_cfg, dict):
        raise TypeError("config['baselines'] must be dict")

    selected = _select_baselines(cfg, args.baselines)

    if not args.skip_prepare:
        for dataset in ["oxford", "mulran"]:
            dataset_cfg = prepare_cfg_all.get(dataset)
            if not isinstance(dataset_cfg, dict) or not bool(dataset_cfg.get("enabled", False)):
                continue
            cmd = _prepare_cmd(dataset, dataset_cfg)
            _run(cmd, args.dry_run)

    protocol_path = str(eval_cfg.get("protocol", "protocols/cross_dataset.yaml"))
    run_prefix = str(eval_cfg.get("run_prefix", "cross_dataset"))
    manifest_db = str(eval_cfg.get("manifest_db", "data/mulran/manifest_db.json"))
    manifest_q = str(eval_cfg.get("manifest_q", "data/mulran/manifest_q.json"))
    descriptors_dir = Path(str(eval_cfg.get("descriptors_dir", "runs/descriptors")))
    descriptors_dir.mkdir(parents=True, exist_ok=True)

    for baseline in selected:
        baseline_cfg = baselines_cfg[baseline]
        if not isinstance(baseline_cfg, dict):
            raise TypeError(f"config['baselines']['{baseline}'] must be dict")

        repo_root = str(baseline_cfg.get("repo_root", "")).strip()
        ckpt = str(baseline_cfg.get("ckpt", "")).strip()

        if _placeholder(repo_root):
            raise ValueError(
                f"Baseline {baseline} repo_root is placeholder. Edit {args.config_module}.get_local_benchmark_config()."
            )
        if _placeholder(ckpt):
            raise ValueError(
                f"Baseline {baseline} ckpt is placeholder. Edit {args.config_module}.get_local_benchmark_config()."
            )

        db_desc = str(descriptors_dir / f"{baseline}_db_desc.npy")
        q_desc = str(descriptors_dir / f"{baseline}_q_desc.npy")

        cmd_db = _extract_cmd(
            baseline=baseline,
            baseline_cfg=baseline_cfg,
            extract_cfg=extract_cfg,
            manifest=manifest_db,
            out_npy=db_desc,
        )
        _run(cmd_db, args.dry_run)

        cmd_q = _extract_cmd(
            baseline=baseline,
            baseline_cfg=baseline_cfg,
            extract_cfg=extract_cfg,
            manifest=manifest_q,
            out_npy=q_desc,
        )
        _run(cmd_q, args.dry_run)

        if args.skip_eval:
            continue

        tmp_protocol = Path("runs") / "_tmp_protocols" / f"{baseline}.yaml"
        _materialize_protocol(
            protocol_path=protocol_path,
            db_desc=db_desc,
            q_desc=q_desc,
            manifest_db=manifest_db,
            manifest_q=manifest_q,
            baseline=baseline,
            out_path=tmp_protocol,
        )

        run_name = f"{run_prefix}_{baseline}"
        cmd_eval = [
            sys.executable,
            "scripts/run_protocol.py",
            "--protocol",
            str(tmp_protocol),
            "--run_name",
            run_name,
        ]
        _run(cmd_eval, args.dry_run)

    print("[run_from_config] done")


if __name__ == "__main__":
    main()
