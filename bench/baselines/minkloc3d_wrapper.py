from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from ..manifest import load_manifest
from .base import BaselineWrapper, ExtractionRequest, ExtractionResult


class MinkLoc3DWrapper(BaselineWrapper):
    """Descriptor extraction wrapper for MinkLoc3D without repository modification."""

    name = "minkloc3d"

    def _import_repo_modules(self, repo_root: Path):
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        try:
            import torch  # type: ignore
            import MinkowskiEngine as ME  # type: ignore
            from misc.utils import MinkLocParams  # type: ignore
            from models.model_factory import model_factory  # type: ignore
        except Exception as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "Failed to import MinkLoc3D dependencies. "
                "Please install baseline requirements (including MinkowskiEngine)."
            ) from exc

        return torch, ME, MinkLocParams, model_factory

    @staticmethod
    def _load_points(path: str, num_points: int) -> np.ndarray:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Point cloud file not found: {p}")

        if p.suffix.lower() == ".npy":
            pts = np.load(p)
            if pts.ndim != 2 or pts.shape[1] < 3:
                raise ValueError(f"Invalid npy point cloud shape: {pts.shape} from {p}")
            xyz = pts[:, :3].astype(np.float32)
        else:
            data64 = np.fromfile(p, dtype=np.float64)
            if data64.size > 0 and data64.size % 3 == 0:
                xyz = data64.reshape(-1, 3).astype(np.float32)
            else:
                data32 = np.fromfile(p, dtype=np.float32)
                if data32.size > 0 and data32.size % 4 == 0:
                    xyz = data32.reshape(-1, 4)[:, :3].astype(np.float32)
                elif data32.size > 0 and data32.size % 3 == 0:
                    xyz = data32.reshape(-1, 3).astype(np.float32)
                else:
                    raise ValueError(
                        f"Cannot parse point cloud binary file {p}. "
                        "Expected float64 xyz or float32 xyz/xyzi layout."
                    )

        if xyz.shape[0] == 0:
            raise ValueError(f"Empty point cloud: {p}")

        if xyz.shape[0] > num_points:
            xyz = xyz[:num_points]
        elif xyz.shape[0] < num_points:
            pad = np.zeros((num_points - xyz.shape[0], 3), dtype=np.float32)
            xyz = np.concatenate([xyz, pad], axis=0)

        return xyz

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        repo_root = Path(request.repo_root)
        if not repo_root.exists():
            raise FileNotFoundError(f"MinkLoc3D repo_root not found: {repo_root}")

        torch, ME, MinkLocParams, model_factory = self._import_repo_modules(repo_root)

        config_path = request.config or str(repo_root / "config" / "config_baseline.txt")
        model_config_path = request.model_config or str(repo_root / "models" / "minkloc3d.txt")
        ckpt_path = Path(request.ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        params = MinkLocParams(config_path, model_config_path)
        params.num_points = int(request.num_points)
        params.model_params.mink_quantization_size = float(request.quantization_size)

        if request.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = request.device

        model = model_factory(params)
        state = torch.load(str(ckpt_path), map_location=device)
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        model.load_state_dict(state, strict=False)
        model.to(device)
        model.eval()

        manifest = load_manifest(request.manifest_path)
        ids = [sample.id for sample in manifest]

        if not manifest:
            return ExtractionResult(descriptors=np.zeros((0, 0), dtype=np.float32), ids=ids)

        desc_batches: list[np.ndarray] = []
        amp_enabled = bool(request.fp16 and device.startswith("cuda"))
        batch_size = max(1, int(request.batch_size))

        with torch.no_grad():
            for start in range(0, len(manifest), batch_size):
                batch_items = manifest[start : start + batch_size]
                all_coords = []
                all_feats = []

                for sample in batch_items:
                    xyz = self._load_points(sample.path, int(request.num_points))
                    xyz_t = torch.tensor(xyz, dtype=torch.float32)
                    coords = ME.utils.sparse_quantize(
                        coordinates=xyz_t,
                        quantization_size=float(params.model_params.mink_quantization_size),
                    )
                    feats = torch.ones((coords.shape[0], 1), dtype=torch.float32)
                    all_coords.append(coords)
                    all_feats.append(feats)

                bcoords = ME.utils.batched_coordinates(all_coords)
                feats_cat = torch.cat(all_feats, dim=0)

                batch = {
                    "coords": bcoords.to(device),
                    "features": feats_cat.to(device),
                }

                if amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        emb = model(batch)
                else:
                    emb = model(batch)

                emb = emb.detach().cpu().numpy().astype(np.float32)
                desc_batches.append(emb)

        descriptors = np.concatenate(desc_batches, axis=0).astype(np.float32, copy=False)
        if descriptors.shape[0] != len(ids):
            raise RuntimeError(
                f"Descriptor count mismatch: got {descriptors.shape[0]}, expected {len(ids)}"
            )

        return ExtractionResult(descriptors=descriptors, ids=ids)

