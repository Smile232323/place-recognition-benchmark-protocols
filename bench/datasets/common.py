from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal

import numpy as np

from ..types import Sample


PoseFormat = Literal["auto", "csv", "txt", "npy"]


@dataclass
class PoseParseConfig:
    """Configurable pose parsing rules for csv/txt/npy formats."""

    pose_format: PoseFormat = "auto"

    csv_timestamp_col: str = "timestamp"
    csv_x_col: str = "x"
    csv_y_col: str = "y"
    csv_z_col: str = "z"

    txt_delimiter: str | None = None
    txt_timestamp_index: int | None = 0
    txt_x_index: int = 1
    txt_y_index: int = 2
    txt_z_index: int = 3

    npy_timestamp_index: int | None = 0
    npy_x_index: int = 1
    npy_y_index: int = 2
    npy_z_index: int = 3


@dataclass
class PoseTable:
    ids: list[str]
    timestamps: list[float]
    pos: np.ndarray


def _safe_float(text: str) -> float | None:
    try:
        return float(text)
    except (ValueError, TypeError):
        return None


def _split_text_line(raw: str, delimiter: str | None) -> list[str]:
    if delimiter is None:
        return [v for v in raw.replace(",", " ").split() if v]
    return [v.strip() for v in raw.split(delimiter) if v.strip()]


def _select_index(values: list[float], index: int | None, default: float) -> float:
    if index is None:
        return float(default)
    if index < 0 or index >= len(values):
        raise IndexError(f"Index {index} out of range for values length={len(values)}")
    return float(values[index])


def parse_pose_csv(path: str | Path, cfg: PoseParseConfig | None = None) -> PoseTable:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pose file not found: {p}")

    config = cfg or PoseParseConfig()
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Pose file is empty: {p}")

    header = [v.strip() for v in lines[0].split(",")]
    data_lines = lines[1:]
    if not data_lines:
        raise ValueError(f"Pose csv has no data rows: {p}")

    col_to_idx = {name: idx for idx, name in enumerate(header)}
    required = [config.csv_x_col, config.csv_y_col, config.csv_z_col]
    for name in required:
        if name not in col_to_idx:
            raise KeyError(
                f"Missing column '{name}' in pose csv: {p}. Available columns: {header}"
            )

    has_timestamp = config.csv_timestamp_col in col_to_idx

    ids: list[str] = []
    timestamps: list[float] = []
    positions: list[list[float]] = []

    for row_index, raw in enumerate(data_lines):
        parts = [v.strip() for v in raw.split(",")]
        if len(parts) < len(header):
            parts += [""] * (len(header) - len(parts))

        def _get_col(col: str) -> float:
            idx = col_to_idx[col]
            value = _safe_float(parts[idx])
            if value is None:
                raise ValueError(f"Invalid float in {p} row={row_index + 2}, col='{col}': {parts[idx]!r}")
            return float(value)

        x = _get_col(config.csv_x_col)
        y = _get_col(config.csv_y_col)
        z = _get_col(config.csv_z_col)

        if has_timestamp:
            ts_raw = parts[col_to_idx[config.csv_timestamp_col]]
            ts = _safe_float(ts_raw)
            if ts is None:
                raise ValueError(
                    f"Invalid timestamp in {p} row={row_index + 2}, "
                    f"col='{config.csv_timestamp_col}': {ts_raw!r}"
                )
            timestamp = float(ts)
        else:
            timestamp = float(row_index)

        ids.append(f"{p.stem}:{len(ids):08d}")
        timestamps.append(timestamp)
        positions.append([x, y, z])

    return PoseTable(ids=ids, timestamps=timestamps, pos=np.asarray(positions, dtype=np.float64))


def parse_pose_txt_or_csv(path: str | Path) -> PoseTable:
    """Backward-compatible helper for generic txt/csv parsing with default config."""
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return parse_pose_csv(p, cfg=PoseParseConfig(pose_format="csv"))
    return parse_pose_txt(p, cfg=PoseParseConfig(pose_format="txt"))


def parse_pose_txt(path: str | Path, cfg: PoseParseConfig | None = None) -> PoseTable:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pose file not found: {p}")

    config = cfg or PoseParseConfig()
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"Pose file is empty: {p}")

    ids: list[str] = []
    timestamps: list[float] = []
    positions: list[list[float]] = []

    for row_index, raw in enumerate(lines):
        parts = _split_text_line(raw, config.txt_delimiter)
        nums = [_safe_float(v) for v in parts]

        if row_index == 0 and any(v is None for v in nums):
            continue
        if any(v is None for v in nums):
            continue

        values = [float(v) for v in nums if v is not None]
        try:
            timestamp = _select_index(values, config.txt_timestamp_index, default=row_index)
            x = _select_index(values, config.txt_x_index, default=0.0)
            y = _select_index(values, config.txt_y_index, default=0.0)
            z = _select_index(values, config.txt_z_index, default=0.0)
        except IndexError as exc:
            raise ValueError(
                f"Invalid txt pose indices for {p} at row={row_index + 1}. "
                f"values={values}, requested [ts={config.txt_timestamp_index}, "
                f"x={config.txt_x_index}, y={config.txt_y_index}, z={config.txt_z_index}]"
            ) from exc

        ids.append(f"{p.stem}:{len(ids):08d}")
        timestamps.append(float(timestamp))
        positions.append([float(x), float(y), float(z)])

    if not positions:
        raise ValueError(
            f"Could not parse any poses from {p}. Expected rows with at least xyz values."
        )

    return PoseTable(ids=ids, timestamps=timestamps, pos=np.asarray(positions, dtype=np.float64))


def parse_pose_npy(path: str | Path, cfg: PoseParseConfig | None = None) -> PoseTable:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Pose file not found: {p}")

    config = cfg or PoseParseConfig()
    data = np.load(p)
    if data.ndim != 2:
        raise ValueError(f"Pose npy must be [N,C], got shape={data.shape} from {p}")

    def _check_col(col: int | None, name: str) -> None:
        if col is None:
            return
        if col < 0 or col >= data.shape[1]:
            raise ValueError(f"npy {name} index={col} out of range for shape={data.shape}")

    _check_col(config.npy_timestamp_index, "timestamp")
    _check_col(config.npy_x_index, "x")
    _check_col(config.npy_y_index, "y")
    _check_col(config.npy_z_index, "z")

    ts: list[float] = []
    pos: list[list[float]] = []
    for i in range(data.shape[0]):
        row = data[i]
        timestamp = float(row[config.npy_timestamp_index]) if config.npy_timestamp_index is not None else float(i)
        x = float(row[config.npy_x_index])
        y = float(row[config.npy_y_index])
        z = float(row[config.npy_z_index])
        ts.append(timestamp)
        pos.append([x, y, z])

    ids = [f"{p.stem}:{i:08d}" for i in range(data.shape[0])]
    return PoseTable(ids=ids, timestamps=ts, pos=np.asarray(pos, dtype=np.float64))


def parse_pose_file(path: str | Path, cfg: PoseParseConfig | None = None) -> PoseTable:
    p = Path(path)
    config = cfg or PoseParseConfig()

    if config.pose_format == "csv":
        return parse_pose_csv(p, cfg=config)
    if config.pose_format == "txt":
        return parse_pose_txt(p, cfg=config)
    if config.pose_format == "npy":
        return parse_pose_npy(p, cfg=config)

    suffix = p.suffix.lower()
    if suffix == ".npy":
        return parse_pose_npy(p, cfg=config)
    if suffix == ".csv":
        return parse_pose_csv(p, cfg=config)
    if suffix == ".txt":
        return parse_pose_txt(p, cfg=config)
    raise ValueError(
        f"Unsupported pose file format: {p}. Supported: .csv, .txt, .npy"
    )


def find_scan_files(scan_root: str | Path, extensions: Iterable[str]) -> list[Path]:
    root = Path(scan_root)
    if not root.exists():
        raise FileNotFoundError(f"Scan root not found: {root}")
    files: list[Path] = []
    ext_set = {e.lower() for e in extensions}
    for ext in ext_set:
        files.extend(sorted(root.rglob(f"*{ext}")))
    if not files:
        raise FileNotFoundError(
            f"No scan files found in {root} with extensions {sorted(ext_set)}"
        )
    return sorted(files)


def build_samples_from_pose_and_scans(
    pose_table: PoseTable,
    scan_files: list[Path],
    stride: int,
    id_prefix: str,
) -> list[Sample]:
    if stride <= 0:
        raise ValueError("stride must be positive")

    n = min(len(scan_files), len(pose_table.pos))
    if n == 0:
        return []

    samples: list[Sample] = []
    for i in range(0, n, stride):
        sample_id = f"{id_prefix}:{i:08d}"
        samples.append(
            Sample(
                id=sample_id,
                path=str(scan_files[i]),
                pos=[float(v) for v in pose_table.pos[i].tolist()],
                timestamp=float(pose_table.timestamps[i]),
            )
        )
    return samples
