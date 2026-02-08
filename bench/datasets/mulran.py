from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from ..io import save_json
from ..types import Sample
from .common import PoseParseConfig, PoseTable, parse_pose_file


@dataclass
class MulRanConfig:
    """MulRan adapter configuration.

    Pose file format is inferred from extension in `pose_file_relpath`:
    - `.csv` / `.txt` / `.npy`
    """

    data_root: str
    sequences: list[str]
    pose_file_relpath: str = "poses.csv"
    scan_relpath: str = "Ouster"
    scan_extensions: tuple[str, ...] = (".bin", ".pcd", ".ply")
    db_stride: int = 10
    q_stride: int = 10
    split_seed: int = 42
    pose_parse: PoseParseConfig = field(default_factory=PoseParseConfig)


class MulRanAdapter:
    """MulRan adapter that emits unified manifests.

    Output schema per item:
    - id
    - path
    - pos (x, y, z)
    - timestamp
    """

    def __init__(self, cfg: MulRanConfig):
        self.cfg = cfg

    def _resolve_sequence_paths(self, sequence: str) -> tuple[Path, Path]:
        seq_path = Path(sequence)
        if not seq_path.is_absolute():
            seq_root = Path(self.cfg.data_root) / sequence
        else:
            seq_root = seq_path

        pose_path = seq_root / self.cfg.pose_file_relpath
        scan_root = seq_root / self.cfg.scan_relpath

        if not seq_root.exists():
            raise FileNotFoundError(
                f"MulRan sequence directory not found: {seq_root}. "
                "Please verify --data_root and --sequences."
            )
        if not pose_path.exists():
            raise FileNotFoundError(
                f"MulRan pose file not found: {pose_path}. "
                "Use --pose_file_relpath/--pose_path_template to point to gt pose file. "
                "Supported pose formats by extension: csv/txt/npy."
            )
        if not scan_root.exists():
            raise FileNotFoundError(
                f"MulRan scan directory not found: {scan_root}. "
                "Use --scan_relpath to point to LiDAR scan directory."
            )

        return pose_path, scan_root

    def _build_samples_from_pose(
        self,
        pose_table: PoseTable,
        scan_root: Path,
        stride: int,
        id_prefix: str,
    ) -> list[Sample]:
        if stride <= 0:
            raise ValueError("stride must be positive")
        if not self.cfg.scan_extensions:
            raise ValueError("scan_extensions cannot be empty")
        ext = self.cfg.scan_extensions[0]

        out: list[Sample] = []
        for index in range(0, len(pose_table.timestamps), stride):
            timestamp = float(pose_table.timestamps[index])
            timestamp_key = str(int(timestamp))
            out.append(
                Sample(
                    id=f"{id_prefix}:{index:08d}",
                    path=str(scan_root / f"{timestamp_key}{ext}"),
                    pos=[float(v) for v in pose_table.pos[index].tolist()],
                    timestamp=timestamp,
                )
            )
        return out

    def prepare(self) -> tuple[list[Sample], list[Sample]]:
        db_samples: list[Sample] = []
        q_samples: list[Sample] = []

        for sequence in self.cfg.sequences:
            pose_path, scan_root = self._resolve_sequence_paths(sequence)
            pose_table = parse_pose_file(pose_path, cfg=self.cfg.pose_parse)

            db_samples.extend(
                self._build_samples_from_pose(
                    pose_table=pose_table,
                    scan_root=scan_root,
                    stride=self.cfg.db_stride,
                    id_prefix=f"mulran:{Path(sequence).name}:db",
                )
            )
            q_samples.extend(
                self._build_samples_from_pose(
                    pose_table=pose_table,
                    scan_root=scan_root,
                    stride=self.cfg.q_stride,
                    id_prefix=f"mulran:{Path(sequence).name}:q",
                )
            )

        return db_samples, q_samples

    def write_manifests(self, out_db: str, out_q: str) -> tuple[str, str]:
        db_samples, q_samples = self.prepare()
        save_json(out_db, [sample.to_dict() for sample in db_samples])
        save_json(out_q, [sample.to_dict() for sample in q_samples])
        return out_db, out_q
