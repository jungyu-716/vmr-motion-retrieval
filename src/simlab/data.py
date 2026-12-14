"""HumanML3D 로드, ID 정렬, representation cache 직렬화."""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch

from .contracts import ReprStore


@dataclass(frozen=True)
class HumanML3DData:
    root: Path

    @property
    def joints_dir(self) -> Path:
        return self.root / "new_joints"

    @property
    def features_dir(self) -> Path:
        return self.root / "new_joint_vecs"

    def load_joints(self, motion_id: str) -> np.ndarray:
        return np.asarray(np.load(self.joints_dir / f"{motion_id}.npy"), dtype=np.float32)

    def load_features(self, motion_id: str) -> np.ndarray:
        return np.asarray(np.load(self.features_dir / f"{motion_id}.npy"), dtype=np.float32)

    def load_split(self, name: str = "all") -> List[str]:
        split_path = self.root / f"{name}.txt"
        with split_path.open("r", encoding="utf-8") as handle:
            return [line.strip() for line in handle if line.strip()]

    def load_statistics(self) -> Tuple[np.ndarray, np.ndarray]:
        return (
            np.asarray(np.load(self.root / "Mean.npy"), dtype=np.float32),
            np.asarray(np.load(self.root / "Std.npy"), dtype=np.float32),
        )


def load_legacy_database(path: Path) -> Tuple[List[str], np.ndarray]:
    with path.open("rb") as handle:
        data = pickle.load(handle)
    ids = [str(value) for value in data["ids"]]
    vectors = np.stack([np.asarray(value, dtype=np.float32) for value in data["vectors"]])
    return ids, vectors


def load_reference_database(path: Path) -> Tuple[List[str], np.ndarray, Dict]:
    data = torch.load(path, map_location="cpu", weights_only=False)
    vectors = data["vectors"]
    if hasattr(vectors, "detach"):
        vectors = vectors.detach().cpu().numpy()
    return [str(value) for value in data["ids"]], np.asarray(vectors, dtype=np.float32), data.get("meta", {})


def align_databases(
    legacy_path: Path,
    reference_path: Path,
    requested_ids: Iterable[str] | None = None,
) -> Tuple[List[str], np.ndarray, np.ndarray, Dict]:
    legacy_ids, legacy_vectors = load_legacy_database(legacy_path)
    reference_ids, reference_vectors, meta = load_reference_database(reference_path)
    legacy_index = {motion_id: index for index, motion_id in enumerate(legacy_ids)}
    reference_index = {motion_id: index for index, motion_id in enumerate(reference_ids)}
    source_ids = reference_ids if requested_ids is None else list(requested_ids)
    ids = [
        motion_id
        for motion_id in source_ids
        if motion_id in legacy_index and motion_id in reference_index
    ]
    if not ids:
        raise ValueError("Legacy and reference databases have no requested common IDs.")
    legacy = np.stack([legacy_vectors[legacy_index[motion_id]] for motion_id in ids])
    reference = np.stack([reference_vectors[reference_index[motion_id]] for motion_id in ids])
    return ids, legacy.astype(np.float32), reference.astype(np.float32), meta


def save_repr_store(store: ReprStore, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "ids": store.ids,
            "fixed": store.fixed,
            "ragged": store.ragged,
            "meta": store.meta,
        },
        path,
    )


def load_repr_store(path: Path) -> ReprStore:
    data = torch.load(path, map_location="cpu", weights_only=False)
    fixed = {}
    for key, value in data["fixed"].items():
        if hasattr(value, "detach"):
            value = value.detach().cpu().numpy()
        fixed[key] = np.asarray(value)
    ragged = {}
    for key, values in data.get("ragged", {}).items():
        ragged[key] = [
            value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
            for value in values
        ]
    return ReprStore(
        ids=[str(value) for value in data["ids"]],
        fixed=fixed,
        ragged=ragged,
        meta=data.get("meta", {}),
    )
