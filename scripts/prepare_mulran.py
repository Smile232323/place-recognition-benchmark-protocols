#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench.datasets.mulran import MulRanAdapter, MulRanConfig
from bench.datasets.common import PoseParseConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare MulRan manifests for descriptor retrieval evaluation.",
    )
    parser.add_argument("--data_root", required=True, help="MulRan dataset root")
    parser.add_argument(
        "--sequences",
        nargs="+",
        required=True,
        help="One or more sequence names (relative to data_root or absolute)",
    )
    parser.add_argument("--db_stride", type=int, default=10, help="DB stride")
    parser.add_argument("--q_stride", type=int, default=10, help="Query stride")
    parser.add_argument("--split_seed", type=int, default=42, help="Split seed (reserved)")

    parser.add_argument(
        "--pose_file_relpath",
        default="poses.csv",
        help="Pose file path relative to each sequence root. Supports csv/txt/npy by extension.",
    )
    parser.add_argument(
        "--scan_relpath",
        default="Ouster",
        help="Point cloud directory relative to each sequence root",
    )
    parser.add_argument(
        "--scan_ext",
        nargs="+",
        default=[".bin", ".pcd", ".ply"],
        help="Point cloud filename extensions",
    )

    parser.add_argument(
        "--pose_path_template",
        default=None,
        help="Compatibility alias. If set, '{sequence}/xxx' resolves to pose_file_relpath='xxx'.",
    )
    parser.add_argument(
        "--pose_format",
        choices=["auto", "csv", "txt", "npy"],
        default="auto",
        help="Pose format hint. Supported common formats: csv/txt/npy.",
    )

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

    parser.add_argument("--out_db", default="data/mulran/manifest_db.json")
    parser.add_argument("--out_q", default="data/mulran/manifest_q.json")
    return parser.parse_args()


def _resolve_pose_relpath(args: argparse.Namespace) -> str:
    if not args.pose_path_template:
        return args.pose_file_relpath

    template = str(args.pose_path_template)
    if template.startswith("{sequence}/"):
        return template[len("{sequence}/") :]
    return template


def main() -> None:
    args = parse_args()

    pose_file_relpath = _resolve_pose_relpath(args)
    if args.pose_path_template:
        print(
            "[mulran] NOTE: --pose_path_template mapped to --pose_file_relpath in minimal adapter."
        )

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

    cfg = MulRanConfig(
        data_root=args.data_root,
        sequences=list(args.sequences),
        pose_file_relpath=pose_file_relpath,
        scan_relpath=args.scan_relpath,
        scan_extensions=tuple(args.scan_ext),
        db_stride=int(args.db_stride),
        q_stride=int(args.q_stride),
        split_seed=int(args.split_seed),
        pose_parse=pose_parse,
    )

    adapter = MulRanAdapter(cfg)
    out_db, out_q = adapter.write_manifests(args.out_db, args.out_q)

    print(f"[mulran] db manifest: {out_db}")
    print(f"[mulran] q manifest:  {out_q}")


if __name__ == "__main__":
    main()
