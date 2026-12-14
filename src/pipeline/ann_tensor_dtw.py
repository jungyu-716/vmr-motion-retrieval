"""Frozen raw-joint ANN -> Tensor-DTW retrieval used by the final VMR model.

This module is inference-only.  It intentionally exposes one fixed method:
six uniform raw-joint tokens retrieve 100 candidates from a deterministic
spherical IVF-Flat index; 64-frame position+velocity sequences are then
reranked by cosine-cost Tensor-DTW with a 0.15 Sakoe-Chiba band.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.simlab.canonical import canonicalize_joints, resample_sequence


MODEL_ID = "VMR-U6-ANN100-Raw64-TensorDTW"


def _row_unit(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-12)


def _frame_tokens(canonical_joints: np.ndarray) -> np.ndarray:
    """Return six (66-D) pose tokens at the time fractions in Eqs. (7)-(10)."""
    joint_positions = np.asarray(canonical_joints, dtype=np.float32)
    time_fractions = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    frame_indices = np.rint(time_fractions * (len(joint_positions) - 1)).astype(np.int64)
    pelvis_relative = joint_positions - joint_positions[:, :1]
    body_scale = float(np.median(np.linalg.norm(pelvis_relative[:, 1:], axis=-1)))
    if not np.isfinite(body_scale) or body_scale <= 1e-8:
        raise ValueError("degenerate body scale")
    return _row_unit((pelvis_relative[frame_indices] / body_scale).reshape(6, 66))


def _sequence(canonical_joints: np.ndarray) -> np.ndarray:
    """Build the frozen (64, 132) position and frame-difference descriptor."""
    joint_positions = np.asarray(canonical_joints, dtype=np.float32)
    pelvis_relative = joint_positions - joint_positions[:, :1]
    body_scale = float(np.median(np.linalg.norm(pelvis_relative[:, 1:], axis=-1)))
    if not np.isfinite(body_scale) or body_scale <= 1e-8:
        raise ValueError("degenerate body scale")
    scaled_positions = pelvis_relative / body_scale
    # The cached gallery takes differences before interpolation and normalizes
    # both blocks together. Eqs. (11)-(15) specify a different order.
    frame_differences = np.gradient(scaled_positions, axis=0).astype(np.float32)
    descriptor = np.concatenate(
        [scaled_positions.reshape(len(scaled_positions), -1),
         frame_differences.reshape(len(frame_differences), -1)],
        axis=1,
    )
    normalized_frames = _row_unit(descriptor)
    resampled_frames = resample_sequence(normalized_frames, 64)
    return _row_unit(resampled_frames)


def _pose_compatibility(query_tokens: np.ndarray, gallery_tokens: np.ndarray) -> np.ndarray:
    """Eq. (18): for each gallery motion, average the best match to each query pose."""
    motion_count, poses_per_motion, feature_count = gallery_tokens.shape
    flat_gallery_tokens = gallery_tokens.reshape(-1, feature_count)
    token_similarities = (query_tokens @ flat_gallery_tokens.T).reshape(
        len(query_tokens), motion_count, poses_per_motion,
    )
    # (query frame, gallery motion, gallery frame)
    return token_similarities.max(axis=2).mean(axis=0)


def _tensor_dtw(query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    """Eqs. (22)-(27): minimize total cosine cost before path-length normalization."""
    if query.shape != (64, 132) or candidates.ndim != 3 or candidates.shape[1:] != (64, 132):
        raise ValueError("expected query (64,132) and candidates (B,64,132)")
    query = torch.nn.functional.normalize(query.float(), dim=1)
    candidates = torch.nn.functional.normalize(candidates.float(), dim=2)
    local_costs = 1.0 - torch.einsum("id,bjd->bij", query, candidates)  # (B, query time, gallery time)
    batch, length = candidates.shape[:2]
    width = max(1, int(np.ceil(length * 0.15)))
    previous = torch.full((batch, length + 1), torch.inf, device=query.device)
    previous_length = torch.zeros((batch, length + 1), dtype=torch.int32, device=query.device)
    previous[:, 0] = 0.0
    for i in range(1, length + 1):
        current = torch.full_like(previous, torch.inf)
        current_length = torch.zeros_like(previous_length)
        for j in range(max(1, i - width), min(length, i + width) + 1):
            choices = torch.stack([previous[:, j], current[:, j - 1], previous[:, j - 1]], dim=1)
            best_previous_cost, best_previous_step = torch.min(choices, dim=1)
            length_choices = torch.stack(
                [previous_length[:, j], current_length[:, j - 1], previous_length[:, j - 1]],
                dim=1,
            )
            current[:, j] = local_costs[:, i - 1, j - 1] + best_previous_cost
            current_length[:, j] = torch.gather(length_choices, 1, best_previous_step[:, None])[:, 0] + 1
        previous, previous_length = current, current_length
    return previous[:, -1] / previous_length[:, -1].clamp_min(1)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class FinalSearchResult:
    motion_id: str
    rank: int
    dtw_distance: float


class FinalANNDTWIndex:
    """Loaded frozen gallery and deterministic inference implementation."""

    def __init__(
        self,
        *,
        ids: list[str],
        tokens: np.ndarray,
        centroids: np.ndarray,
        members: list[np.ndarray],
        sequences: np.ndarray,
        device: torch.device,
    ) -> None:
        self.ids = ids
        self.tokens = np.asarray(tokens, dtype=np.float32)
        self.centroids = np.asarray(centroids, dtype=np.float32)
        self.members = members
        self.sequences = sequences
        self.device = device
        if self.tokens.shape != (len(ids), 6, 66):
            raise ValueError(f"invalid gallery token shape: {self.tokens.shape}")
        if self.centroids.shape != (64, 66) or len(self.members) != 64:
            raise ValueError("invalid frozen IVF structure")
        if self.sequences.shape != (len(ids), 64, 132):
            raise ValueError(f"invalid gallery sequence shape: {self.sequences.shape}")

    @classmethod
    def load(
        cls,
        *,
        index_path: str | Path,
        sequences_path: str | Path,
        gallery_manifest_path: str | Path,
        device: str | torch.device = "auto",
        expected_hashes: dict[str, str] | None = None,
    ) -> "FinalANNDTWIndex":
        paths = {
            "ann_index": Path(index_path),
            "gallery_sequences": Path(sequences_path),
            "gallery_manifest": Path(gallery_manifest_path),
        }
        for path in paths.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        if expected_hashes:
            for name, path in paths.items():
                if _sha256(path) != expected_hashes[name]:
                    raise RuntimeError(f"frozen artifact hash mismatch: {name}")
        manifest = json.loads(paths["gallery_manifest"].read_text(encoding="utf-8"))
        ids = [str(value) for value in manifest["ids"]]
        with np.load(paths["ann_index"], allow_pickle=False) as archive:
            tokens = np.asarray(archive["tokens"], dtype=np.float32)
            centroids = np.asarray(archive["centroids"], dtype=np.float32)
            assignments = np.asarray(archive["assignments"], dtype=np.int64)
            member_indices = np.asarray(archive["member_indices"], dtype=np.int64)
        if assignments.shape != member_indices.shape:
            raise ValueError("invalid IVF member arrays")
        members = [member_indices[assignments == i] for i in range(64)]
        sequences = np.load(paths["gallery_sequences"], mmap_mode="r", allow_pickle=False)
        target = torch.device("cuda" if str(device) == "auto" and torch.cuda.is_available() else ("cpu" if str(device) == "auto" else device))
        return cls(ids=ids, tokens=tokens, centroids=centroids, members=members, sequences=sequences, device=target)

    @classmethod
    def from_release(cls, release_manifest_path: str | Path, *, device: str | torch.device = "auto") -> "FinalANNDTWIndex":
        release_path = Path(release_manifest_path).resolve()
        release = json.loads(release_path.read_text(encoding="utf-8"))
        if release.get("model_id") != MODEL_ID or release.get("decision") != "selected_and_frozen":
            raise RuntimeError("not a selected final-model release manifest")
        root = release_path.parents[2]
        assets: dict[str, Any] = release["deployment"]["assets"]
        return cls.load(
            index_path=root / assets["ann_index"]["path"],
            sequences_path=root / assets["gallery_sequences"]["path"],
            gallery_manifest_path=root / assets["gallery_manifest"]["path"],
            device=device,
            expected_hashes={name: value["sha256"] for name, value in assets.items()},
        )

    def _token_hits(self, query_tokens: np.ndarray) -> tuple[np.ndarray, float]:
        flat_gallery = self.tokens.reshape(-1, 66)
        hit_rows: list[np.ndarray] = []
        recalls: list[float] = []
        for token in _row_unit(query_tokens):
            centroid_order = np.argsort(-(self.centroids @ token), kind="stable")[:16]
            pool = np.unique(np.concatenate([self.members[index] for index in centroid_order]))
            similarities = flat_gallery[pool] @ token
            count = min(512, len(pool))
            local = np.argpartition(-similarities, count - 1)[:count]
            local = local[np.argsort(-similarities[local], kind="stable")]
            hits = pool[local]
            hit_rows.append(hits)
            exact = np.argsort(-(flat_gallery @ token), kind="stable")[:20]
            recalls.append(len(set(exact.tolist()) & set(hits.tolist())) / 20.0)
        return np.unique(np.concatenate(hit_rows)), float(np.mean(recalls))

    def search(self, joints: np.ndarray, *, top_k: int = 10) -> tuple[list[FinalSearchResult], dict[str, Any]]:
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be in [1,100]")
        canonical = canonicalize_joints(joints)
        query_tokens = _frame_tokens(canonical)
        query_sequence = _sequence(canonical)
        token_hits, token_recall = self._token_hits(query_tokens)
        # Each consecutive group of six flattened token rows belongs to one motion.
        motion_pool = np.unique(token_hits // 6)
        coarse_scores = _pose_compatibility(query_tokens, self.tokens)
        # The frozen release supplements an undersized pool using all motion scores.
        fallback = len(motion_pool) < 100
        pool_before_fallback = len(motion_pool)
        if fallback:
            supplement = np.flatnonzero(~np.isin(np.arange(len(self.ids)), motion_pool))
            supplement = supplement[np.argsort(-coarse_scores[supplement], kind="stable")]
            motion_pool = np.concatenate([motion_pool, supplement[: 100 - len(motion_pool)]])
        candidates = motion_pool[np.argsort(-coarse_scores[motion_pool], kind="stable")][:100]
        distances = _tensor_dtw(
            torch.as_tensor(query_sequence, dtype=torch.float32, device=self.device),
            torch.as_tensor(np.array(self.sequences[candidates]), dtype=torch.float32, device=self.device),
        ).detach().cpu().numpy()
        if not np.isfinite(distances).all():
            raise RuntimeError("non-finite DTW distance")
        order = np.argsort(distances, kind="stable")[:top_k]
        results = [
            FinalSearchResult(
                motion_id=self.ids[int(candidates[position])],
                rank=rank,
                dtw_distance=float(distances[position]),
            )
            for rank, position in enumerate(order, start=1)
        ]
        return results, {
            "model_id": MODEL_ID,
            "gallery_count": len(self.ids),
            "candidate_count": len(candidates),
            "ann_pool_size_before_fallback": int(pool_before_fallback),
            "fallback_used": bool(fallback),
            "ann_token_recall_at_20_audit": token_recall,
            "score_semantics": "lower cosine-cost Tensor-DTW distance is better; distances are not calibrated probabilities",
        }

