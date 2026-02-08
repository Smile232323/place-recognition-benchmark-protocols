from __future__ import annotations

from typing import Any


def get_local_benchmark_config() -> dict[str, Any]:
    """Return editable local config for end-to-end benchmark runs.

    Edit this file to update dataset paths, baseline repo/checkpoint paths,
    and default runtime options in one place.
    """
    return {
        "prepare": {
            "oxford": {
                "enabled": True,
                "data_root": "data/oxford_raw",
                "sequences": ["2015-08-14-14-54-57"],
                "pose_file_relpath": "poses.csv",
                "pose_format": "csv",
                "timestamp_col": "timestamp",
                "x_col": "x",
                "y_col": "y",
                "z_col": "z",
                "scan_relpath": "pointclouds",
                "scan_ext": [".bin", ".pcd", ".ply"],
                "db_stride": 10,
                "q_stride": 10,
                "split_seed": 42,
                "out_db": "data/oxford/manifest_db.json",
                "out_q": "data/oxford/manifest_q.json",
            },
            "mulran": {
                "enabled": True,
                "data_root": "data/mulran_raw",
                "sequences": ["KAIST01"],
                "pose_file_relpath": "global_pose.csv",
                "pose_format": "csv",
                "timestamp_col": "timestamp",
                "x_col": "x",
                "y_col": "y",
                "z_col": "z",
                "scan_relpath": "Ouster",
                "scan_ext": [".bin", ".pcd", ".ply"],
                "db_stride": 10,
                "q_stride": 10,
                "split_seed": 42,
                "out_db": "data/mulran/manifest_db.json",
                "out_q": "data/mulran/manifest_q.json",
            },
        },
        "evaluation": {
            "protocol": "protocols/cross_dataset.yaml",
            "run_prefix": "cross_dataset",
            "manifest_db": "data/mulran/manifest_db.json",
            "manifest_q": "data/mulran/manifest_q.json",
            "descriptors_dir": "runs/descriptors",
        },
        "extract": {
            "device": "auto",
            "batch_size": 8,
            "num_points": 4096,
            "quantization_size": 0.01,
            "fp16": False,
        },
        "baselines": {
            "minkloc3d": {
                "enabled": True,
                "repo_root": "../MinkLoc3D",
                "ckpt": "CHANGE_ME_MINKLOC3D_CKPT",
                "config": None,
                "model_config": None,
            },
            "transloc3d": {
                "enabled": True,
                "repo_root": "../TransLoc3D",
                "ckpt": "CHANGE_ME_TRANSLOC3D_CKPT",
                "config": "../TransLoc3D/configs/transloc3d_baseline_cfg.py",
                "model_config": None,
            },
            "casspr": {
                "enabled": True,
                "repo_root": "../CASSPR",
                "ckpt": "CHANGE_ME_CASSPR_CKPT",
                "config": "../CASSPR/config/config_oxford.txt",
                "model_config": "../CASSPR/config/model_config_oxford.txt",
            },
        },
    }
