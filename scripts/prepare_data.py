#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

from bench.datasets.common import PoseParseConfig
from bench.datasets.mulran import MulRanAdapter, MulRanConfig
from bench.datasets.oxford import OxfordAdapter, OxfordConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generic data preparation entrypoint.")
    parser.add_argument("--dataset", choices=["oxford", "mulran"], required=True)
    parser.add_argument("--data_root", required=True)
    parser.add_argument("--sequences", nargs="+", required=True)
    parser.add_argument("--db_stride", type=int, default=10)
    parser.add_argument("--q_stride", type=int, default=10)
    parser.add_argument("--split_seed", type=int, default=42)
    parser.add_argument("--pose_file_relpath", default="poses.csv")
    parser.add_argument("--pose_format", choices=["auto", "csv", "txt", "npy"], default="auto")
    parser.add_argument("--timestamp_col", default="timestamp")
    parser.add_argument("--x_col", default="x")
    parser.add_argument("--y_col", default="y")
    parser.add_argument("--z_col", default="z")
    parser.add_argument("--txt_delimiter", default=None)
    parser.add_argument("--txt_timestamp_index", type=int, default=0)
    parser.add_argument("--txt_x_index", type=int, default=1)
    parser.add_argument("--txt_y_index", type=int, default=2)
    parser.add_argument("--txt_z_index", type=int, default=3)
    parser.add_argument("--npy_timestamp_index", type=int, default=0)
    parser.add_argument("--npy_x_index", type=int, default=1)
    parser.add_argument("--npy_y_index", type=int, default=2)
    parser.add_argument("--npy_z_index", type=int, default=3)
    parser.add_argument("--scan_relpath", default=None)
    parser.add_argument("--scan_ext", nargs="+", default=[".bin", ".pcd", ".ply"])
    parser.add_argument("--out_db", required=True)
    parser.add_argument("--out_q", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    pose_parse = PoseParseConfig(
        pose_format=args.pose_format,
        csv_timestamp_col=args.timestamp_col,
        csv_x_col=args.x_col,
        csv_y_col=args.y_col,
        csv_z_col=args.z_col,
        txt_delimiter=args.txt_delimiter,
        txt_timestamp_index=args.txt_timestamp_index,
        txt_x_index=args.txt_x_index,
        txt_y_index=args.txt_y_index,
        txt_z_index=args.txt_z_index,
        npy_timestamp_index=args.npy_timestamp_index,
        npy_x_index=args.npy_x_index,
        npy_y_index=args.npy_y_index,
        npy_z_index=args.npy_z_index,
    )

    if args.dataset == "oxford":
        cfg = OxfordConfig(
            data_root=args.data_root,
            sequences=list(args.sequences),
            pose_file_relpath=args.pose_file_relpath,
            scan_relpath=args.scan_relpath or "pointclouds",
            scan_extensions=tuple(args.scan_ext),
            db_stride=int(args.db_stride),
            q_stride=int(args.q_stride),
            split_seed=int(args.split_seed),
            pose_parse=pose_parse,
        )
        OxfordAdapter(cfg).write_manifests(args.out_db, args.out_q)
    else:
        cfg = MulRanConfig(
            data_root=args.data_root,
            sequences=list(args.sequences),
            pose_file_relpath=args.pose_file_relpath,
            scan_relpath=args.scan_relpath or "Ouster",
            scan_extensions=tuple(args.scan_ext),
            db_stride=int(args.db_stride),
            q_stride=int(args.q_stride),
            split_seed=int(args.split_seed),
            pose_parse=pose_parse,
        )
        MulRanAdapter(cfg).write_manifests(args.out_db, args.out_q)

    print(f"[prepare_data] dataset={args.dataset}")
    print(f"[prepare_data] db manifest: {args.out_db}")
    print(f"[prepare_data] q manifest:  {args.out_q}")


if __name__ == "__main__":
    main()
