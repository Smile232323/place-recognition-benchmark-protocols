#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse

import numpy as np

from bench.baselines import CASSPRWrapper, MinkLoc3DWrapper, TransLoc3DWrapper
from bench.baselines.base import ExtractionRequest
from bench.io import save_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract descriptors from a baseline model for a manifest.",
    )
    parser.add_argument(
        "--baseline",
        choices=["minkloc3d", "transloc3d", "casspr"],
        required=True,
        help="Baseline name",
    )
    parser.add_argument("--repo_root", required=True, help="Baseline repository root")
    parser.add_argument("--ckpt", required=True, help="Checkpoint path")
    parser.add_argument("--manifest", required=True, help="Manifest JSON path")
    parser.add_argument("--out", required=True, help="Output descriptor npy path")
    parser.add_argument(
        "--ids_out",
        default=None,
        help="Output IDs JSON path (default: <out>.ids.json)",
    )
    parser.add_argument(
        "--out_ids",
        default=None,
        help="Alias of --ids_out",
    )
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--fp16", action="store_true", help="Enable fp16 inference")
    parser.add_argument("--config", default=None, help="Optional baseline config path")
    parser.add_argument("--model_config", default=None, help="Optional model config path")
    parser.add_argument("--num_points", type=int, default=4096)
    parser.add_argument("--quantization_size", type=float, default=0.01)
    return parser.parse_args()


def _make_wrapper(name: str):
    if name == "minkloc3d":
        return MinkLoc3DWrapper()
    if name == "transloc3d":
        return TransLoc3DWrapper()
    if name == "casspr":
        return CASSPRWrapper()
    raise ValueError(f"Unsupported baseline: {name}")


def main() -> None:
    args = parse_args()

    ids_out = args.out_ids or args.ids_out or f"{args.out}.ids.json"

    request = ExtractionRequest(
        repo_root=args.repo_root,
        ckpt=args.ckpt,
        manifest_path=args.manifest,
        out_path=args.out,
        ids_out_path=ids_out,
        device=args.device,
        batch_size=int(args.batch_size),
        fp16=bool(args.fp16),
        config=args.config,
        model_config=args.model_config,
        num_points=int(args.num_points),
        quantization_size=float(args.quantization_size),
    )

    wrapper = _make_wrapper(args.baseline)
    result = wrapper.extract(request)

    desc = np.asarray(result.descriptors, dtype=np.float32)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    np.save(args.out, desc)
    save_json(ids_out, result.ids)

    print(f"[extract_desc] baseline={args.baseline}")
    print(f"[extract_desc] descriptors: shape={tuple(desc.shape)} saved={args.out}")
    print(f"[extract_desc] ids saved: {ids_out}")


if __name__ == "__main__":
    main()
