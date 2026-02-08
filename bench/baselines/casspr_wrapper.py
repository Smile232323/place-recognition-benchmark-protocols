from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..manifest import load_manifest
from .base import BaselineWrapper, ExtractionRequest, ExtractionResult


def _strip_prefix_if_present(state_dict: dict[str, Any], prefix: str) -> dict[str, Any]:
    keys = list(state_dict.keys())
    if not keys:
        return state_dict
    if all(k.startswith(prefix) for k in keys):
        return {k[len(prefix) :]: v for k, v in state_dict.items()}
    return state_dict


class CASSPRWrapper(BaselineWrapper):
    """CASSPR descriptor extraction wrapper (inference only).

    Notes:
    - Does not modify baseline repository source.
    - Dynamically imports baseline modules from `repo_root`.
    - Supports config/model_config overrides via CLI.
    """

    name = "casspr"

    @staticmethod
    def _resolve_default_file(repo_root: Path, candidates: list[str], label: str) -> Path:
        for rel in candidates:
            p = repo_root / rel
            if p.exists():
                return p
        tried = ", ".join(str(repo_root / rel) for rel in candidates)
        raise FileNotFoundError(
            f"Unable to find default {label} in CASSPR repo. Tried: {tried}. "
            f"Please provide --{label} explicitly."
        )

    @staticmethod
    def _pad_or_trim(points: np.ndarray, num_points: int) -> np.ndarray:
        if points.shape[0] > num_points:
            return points[:num_points]
        if points.shape[0] < num_points:
            pad = np.zeros((num_points - points.shape[0], points.shape[1]), dtype=points.dtype)
            return np.concatenate([points, pad], axis=0)
        return points

    @staticmethod
    def _load_points(path: str, num_points: int, prefer_four: bool = False) -> np.ndarray:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Point cloud file not found: {p}")

        arr: np.ndarray | None = None
        if p.suffix.lower() == ".npy":
            pts = np.load(p)
            if pts.ndim != 2 or pts.shape[1] < 3:
                raise ValueError(f"Invalid npy point cloud shape: {pts.shape} from {p}")
            if prefer_four and pts.shape[1] >= 4:
                arr = pts[:, :4].astype(np.float32)
            else:
                arr = pts[:, :3].astype(np.float32)
        else:
            dims_try = [4, 3] if prefer_four else [3, 4]
            for dtype in (np.float64, np.float32):
                raw = np.fromfile(p, dtype=dtype)
                if raw.size == 0:
                    continue
                for dim in dims_try:
                    if raw.size % dim == 0:
                        arr = raw.reshape(-1, dim).astype(np.float32)
                        break
                if arr is not None:
                    break

            if arr is None:
                raise ValueError(
                    f"Cannot parse point cloud binary file {p}. "
                    "Expected float64/float32 xyz or xyzi layout."
                )

        if arr.shape[0] == 0:
            raise ValueError(f"Empty point cloud: {p}")

        if prefer_four and arr.shape[1] < 4:
            arr = np.concatenate([arr[:, :3], np.zeros((arr.shape[0], 1), dtype=np.float32)], axis=1)
        elif not prefer_four:
            arr = arr[:, :3]

        arr = CASSPRWrapper._pad_or_trim(arr, num_points)
        return arr

    def _import_repo_modules(self, repo_root: Path):
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        try:
            import torch  # type: ignore
            import torch.nn.functional as F  # type: ignore
            import MinkowskiEngine as ME  # type: ignore
            from misc.utils import MinkLocParams  # type: ignore
            from models.model_factory import model_factory  # type: ignore
            try:
                from datasets.dataset_utils import to_spherical  # type: ignore
            except Exception:
                to_spherical = None
        except Exception as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "Failed to import CASSPR dependencies. "
                "Please install baseline requirements (including torch + MinkowskiEngine)."
            ) from exc

        return torch, F, ME, MinkLocParams, model_factory, to_spherical

    @staticmethod
    def _extract_state_dict(state: Any) -> dict[str, Any]:
        if not isinstance(state, dict):
            raise RuntimeError("Unsupported checkpoint format for CASSPR")

        if "model_state_dict" in state and isinstance(state["model_state_dict"], dict):
            state = state["model_state_dict"]
        elif "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]

        if not isinstance(state, dict):
            raise RuntimeError("Unsupported checkpoint format for CASSPR")
        return state

    @staticmethod
    def _forward_model(model, batch: dict[str, Any], me_module, device: str):
        feats = batch["features"].to(device)
        coords = batch["coords"].to(device)
        x = me_module.SparseTensor(feats, coords=coords)

        pnt_feats = None
        pnt_coords = None
        if getattr(model, "with_pntnet", False) or getattr(model, "with_cross_att", False):
            if "pnt_coords" not in batch:
                raise RuntimeError(
                    "CASSPR model requires pointnet branch input (`pnt_coords`) "
                    "but it is missing in wrapper batch construction."
                )
            pnt_coords = batch["pnt_coords"].to(device)
            pnt_feats = model.pointnet(pnt_coords.unsqueeze(dim=1))

        if getattr(model, "with_cross_att", False):
            assert pnt_coords is not None and pnt_feats is not None
            pnt_coord_list = [item for item in pnt_coords]
            pnt_sparse_coords = me_module.utils.batched_coordinates(pnt_coord_list).to(device)
            x, _ = model.backbone(
                x,
                pnt_sparse_coords,
                pnt_feats.squeeze(dim=-1).view(-1, model.planes[0]),
                time_file=None,
            )
        else:
            x, _ = model.backbone(x, time_file=None)

        emb = model.pooling(x)

        if getattr(model, "with_pntnet", False):
            assert pnt_feats is not None
            y = model.pntnet_pooling(
                pnt_feats.view(-1, model.num_points, model.feature_size)
            ).view(-1, model.feature_size)
            emb = emb + y

        return emb

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        repo_root = Path(request.repo_root)
        if not repo_root.exists():
            raise FileNotFoundError(f"CASSPR repo_root not found: {repo_root}")

        ckpt_path = Path(request.ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        torch, F, ME, MinkLocParams, model_factory, to_spherical = self._import_repo_modules(repo_root)

        config_path = Path(request.config) if request.config else self._resolve_default_file(
            repo_root,
            candidates=["config/config_oxford.txt", "config/config_usyd.txt", "config/config_tum.txt"],
            label="config",
        )
        model_config_path = (
            Path(request.model_config)
            if request.model_config
            else self._resolve_default_file(
                repo_root,
                candidates=["config/model_config_oxford.txt", "config/model_config_usyd.txt"],
                label="model_config",
            )
        )

        params = MinkLocParams(str(config_path), str(model_config_path))
        params.num_points = int(request.num_points)

        qsize = float(request.quantization_size)
        params.model_params.mink_quantization_size = [qsize, qsize, qsize]

        if request.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = request.device

        model = model_factory(params)
        state = torch.load(str(ckpt_path), map_location=device)
        state = self._extract_state_dict(state)
        state = _strip_prefix_if_present(state, "module.")
        model.load_state_dict(state, strict=False)
        model.to(device)
        model.eval()

        manifest = load_manifest(request.manifest_path)
        ids = [sample.id for sample in manifest]

        if not manifest:
            return ExtractionResult(descriptors=np.zeros((0, 0), dtype=np.float32), ids=ids)

        version = str(params.model_params.version)
        quantization_size = params.model_params.mink_quantization_size
        normalize_embeddings = bool(getattr(params, "normalize_embeddings", False))

        combine_params = getattr(params.model_params, "combine_params", {})
        include_pnt = False
        include_pnt2s = False
        if isinstance(combine_params, dict):
            for key in ("pointnet", "pointnet_cross_attention"):
                if key in combine_params:
                    include_pnt = True
                    value = combine_params[key]
                    if isinstance(value, dict) and bool(value.get("pnt2s", False)):
                        include_pnt2s = True

        batch_size = max(1, int(request.batch_size))
        num_points = int(request.num_points)
        amp_enabled = bool(request.fp16 and device.startswith("cuda"))

        desc_batches: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(manifest), batch_size):
                batch_items = manifest[start : start + batch_size]
                coords_list = []
                feats_list = []
                pnt_list = []

                for sample in batch_items:
                    prefer_four = version in {"MinkLoc3D-I", "MinkLoc3D-SI"}
                    pc = self._load_points(sample.path, num_points=num_points, prefer_four=prefer_four)

                    if version in {"MinkLoc3D-S", "MinkLoc3D-SI"} and to_spherical is not None:
                        try:
                            pc_q = np.asarray(to_spherical(pc, params.dataset_name), dtype=np.float32)
                            if pc_q.ndim != 2 or pc_q.shape[1] < 3:
                                pc_q = pc
                        except Exception:
                            pc_q = pc
                    else:
                        pc_q = pc

                    if version in {"MinkLoc3D", "MinkLoc3D-S"}:
                        coords = ME.utils.sparse_quantize(
                            coordinates=torch.tensor(pc_q[:, :3], dtype=torch.float32),
                            quantization_size=quantization_size,
                        )
                        feats = torch.ones((coords.shape[0], 1), dtype=torch.float32)
                    elif version in {"MinkLoc3D-I", "MinkLoc3D-SI"}:
                        if pc_q.shape[1] < 4:
                            pc_q = np.concatenate(
                                [pc_q[:, :3], np.zeros((pc_q.shape[0], 1), dtype=np.float32)],
                                axis=1,
                            )
                        coords, feats = ME.utils.sparse_quantize(
                            coordinates=torch.tensor(pc_q[:, :3], dtype=torch.float32),
                            features=torch.tensor(pc_q[:, 3].reshape([-1, 1]), dtype=torch.float32),
                            quantization_size=quantization_size,
                        )
                    else:
                        raise RuntimeError(f"Unsupported CASSPR model version: {version}")

                    coords_list.append(coords)
                    feats_list.append(feats)

                    if include_pnt:
                        pnt_src = pc_q if include_pnt2s else pc
                        pnt_src = self._pad_or_trim(pnt_src, num_points)
                        pnt_list.append(torch.tensor(pnt_src[:, :3], dtype=torch.float32))

                batch = {
                    "coords": ME.utils.batched_coordinates(coords_list),
                    "features": torch.cat(feats_list, dim=0),
                }
                if include_pnt:
                    batch["pnt_coords"] = torch.stack(pnt_list, dim=0)

                if amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        emb = self._forward_model(model, batch, ME, device)
                else:
                    emb = self._forward_model(model, batch, ME, device)

                if normalize_embeddings:
                    emb = F.normalize(emb, p=2, dim=1)

                desc_batches.append(emb.detach().cpu().numpy().astype(np.float32))

        descriptors = np.concatenate(desc_batches, axis=0).astype(np.float32, copy=False)
        if descriptors.shape[0] != len(ids):
            raise RuntimeError(
                f"Descriptor count mismatch: got {descriptors.shape[0]}, expected {len(ids)}"
            )

        return ExtractionResult(descriptors=descriptors, ids=ids)



def casspr_todo() -> list[str]:
    return [
        "CASSPR wrapper now attempts real inference path; verify config/model_config against your checkpoint.",
        "For MinkLoc3D-I/-SI variants, ensure point clouds provide valid intensity channel.",
        "If you enable pointnet/cross-attention branches, verify pnt_coords preprocessing matches upstream.",
    ]
