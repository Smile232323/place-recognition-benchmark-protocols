from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np

from ..manifest import load_manifest
from .base import BaselineWrapper, ExtractionRequest, ExtractionResult


class _DotDict(dict):
    """Simple dict with attribute access used for baseline configs."""

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value


def _to_dotdict(obj: Any) -> Any:
    if isinstance(obj, dict):
        return _DotDict({k: _to_dotdict(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_dotdict(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_dotdict(v) for v in obj)
    return obj


def _deep_merge(child: dict[str, Any], base: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in child.items():
        if key == "_base_":
            continue
        if (
            key in out
            and isinstance(out[key], dict)
            and isinstance(value, dict)
            and not bool(value.get("_delete_", False))
        ):
            out[key] = _deep_merge(value, out[key])
        else:
            out[key] = value
    return out


def _load_py_config_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    module_name = f"_transloc_cfg_{path.stem}_{abs(hash(str(path)))}"
    spec = importlib.util.spec_from_file_location(module_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load config module from: {path}")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    cfg = {
        key: value
        for key, value in vars(module).items()
        if not key.startswith("__")
    }

    base_cfg = cfg.get("_base_", None)
    if base_cfg is None:
        return cfg

    base_paths = [base_cfg] if isinstance(base_cfg, str) else list(base_cfg)
    merged_base: dict[str, Any] = {}
    for rel in base_paths:
        parent_cfg = _load_py_config_dict((path.parent / rel).resolve())
        merged_base = _deep_merge(parent_cfg, merged_base)

    return _deep_merge(cfg, merged_base)


def _strip_prefix_if_present(state_dict: dict[str, Any], prefix: str) -> dict[str, Any]:
    keys = list(state_dict.keys())
    if not keys:
        return state_dict
    if all(k.startswith(prefix) for k in keys):
        return {k[len(prefix) :]: v for k, v in state_dict.items()}
    return state_dict


class TransLoc3DWrapper(BaselineWrapper):
    """TransLoc3D descriptor extraction wrapper (inference only).

    This wrapper does not modify baseline repository source. It dynamically
    imports baseline modules and performs batched forward passes from manifest
    point-cloud paths.
    """

    name = "transloc3d"

    @staticmethod
    def _default_config_path(repo_root: Path) -> Path:
        return repo_root / "configs" / "transloc3d_baseline_cfg.py"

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

    def _import_repo_modules(self, repo_root: Path):
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        try:
            import torch  # type: ignore
            import torch.nn.functional as F  # type: ignore
            import MinkowskiEngine as ME  # type: ignore
            from models import create_model  # type: ignore
        except Exception as exc:  # pragma: no cover - env dependent
            raise RuntimeError(
                "Failed to import TransLoc3D dependencies. "
                "Please install baseline requirements (including torch + MinkowskiEngine)."
            ) from exc

        return torch, F, ME, create_model

    def extract(self, request: ExtractionRequest) -> ExtractionResult:
        repo_root = Path(request.repo_root)
        if not repo_root.exists():
            raise FileNotFoundError(f"TransLoc3D repo_root not found: {repo_root}")

        ckpt_path = Path(request.ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        torch, F, ME, create_model = self._import_repo_modules(repo_root)

        config_path = Path(request.config) if request.config else self._default_config_path(repo_root)
        cfg_dict = _load_py_config_dict(config_path)

        if request.model_config:
            model_cfg_dict = _load_py_config_dict(Path(request.model_config))
            if "model_cfg" in model_cfg_dict:
                cfg_dict["model_cfg"] = model_cfg_dict["model_cfg"]
            else:
                cfg_dict["model_cfg"] = model_cfg_dict

        if "model_cfg" not in cfg_dict:
            raise KeyError(
                f"TransLoc3D config {config_path} does not contain `model_cfg`."
            )

        model_type = str(cfg_dict.get("model_type", "TransLoc3D"))
        model_cfg = _to_dotdict(cfg_dict["model_cfg"])

        if request.device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = request.device

        model = create_model(model_type, model_cfg)
        state = torch.load(str(ckpt_path), map_location=device)
        if isinstance(state, dict):
            if "model_state_dict" in state:
                state = state["model_state_dict"]
            elif "state_dict" in state:
                state = state["state_dict"]

        if not isinstance(state, dict):
            raise RuntimeError("Unsupported checkpoint format for TransLoc3D")

        state = _strip_prefix_if_present(state, "module.")
        model.load_state_dict(state, strict=False)
        model.to(device)
        model.eval()

        normalize_embeddings = bool(cfg_dict.get("eval_cfg", {}).get("normalize_embeddings", False))
        quantization_size = float(
            request.quantization_size
            if request.quantization_size is not None
            else getattr(model_cfg, "quantization_size", 0.01)
        )

        manifest = load_manifest(request.manifest_path)
        ids = [sample.id for sample in manifest]
        if not manifest:
            return ExtractionResult(descriptors=np.zeros((0, 0), dtype=np.float32), ids=ids)

        batch_size = max(1, int(request.batch_size))
        num_points = int(request.num_points)
        amp_enabled = bool(request.fp16 and device.startswith("cuda"))

        desc_batches: list[np.ndarray] = []

        with torch.no_grad():
            for start in range(0, len(manifest), batch_size):
                batch_items = manifest[start : start + batch_size]
                raw_tensors = []
                coords_list = []
                feats_list = []

                for sample in batch_items:
                    xyz = self._load_points(sample.path, num_points)
                    xyz_t = torch.tensor(xyz, dtype=torch.float32)
                    raw_tensors.append(xyz_t)
                    coords = ME.utils.sparse_quantize(
                        coordinates=xyz_t,
                        quantization_size=quantization_size,
                    )
                    coords_list.append(coords)
                    feats_list.append(torch.ones((coords.shape[0], 1), dtype=torch.float32))

                batched_coords = ME.utils.batched_coordinates(coords_list)
                batched_feats = torch.cat(feats_list, dim=0)
                raw_batch = torch.stack(raw_tensors, dim=0)

                sparse = ME.SparseTensor(batched_feats.to(device), coords=batched_coords)
                raw_batch = raw_batch.to(device)

                if amp_enabled:
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        emb = model((sparse, raw_batch))
                else:
                    emb = model((sparse, raw_batch))

                if normalize_embeddings:
                    emb = F.normalize(emb, p=2, dim=1)

                desc_batches.append(emb.detach().cpu().numpy().astype(np.float32))

        descriptors = np.concatenate(desc_batches, axis=0).astype(np.float32, copy=False)
        if descriptors.shape[0] != len(ids):
            raise RuntimeError(
                f"Descriptor count mismatch: got {descriptors.shape[0]}, expected {len(ids)}"
            )

        return ExtractionResult(descriptors=descriptors, ids=ids)


def transloc3d_todo() -> list[str]:
    return [
        "If extraction fails, verify baseline dependencies and CUDA/MinkowskiEngine install.",
        "Check config path and checkpoint compatibility (model_state_dict/state_dict keys).",
        "Confirm point-cloud binary format (float64 xyz or float32 xyz/xyzi).",
        "If needed, pass --config and --model_config for custom TransLoc3D variants.",
    ]
