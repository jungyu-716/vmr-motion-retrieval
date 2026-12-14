"""Body-motion adapter for the independently validated Salient Temporal Cell."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np

from src.simlab.canonical import canonicalize_joints, validate_joints

from .late_interaction import (
    LateInteractionResult,
    MultiVectorItem,
    PositionAwareSymmetricMaxSim,
)


@dataclass(frozen=True)
class SalientCellConfig:
    salient_count: int = 6
    mean_scale: float = 0.25
    delta_scale: float = 0.5
    position_prior: float = 0.5
    max_frames: int = 300

    def __post_init__(self) -> None:
        if self.salient_count < 2:
            raise ValueError("salient_count must be at least two")
        if self.mean_scale < 0.0 or self.delta_scale < 0.0:
            raise ValueError("cell context scales must be non-negative")
        if self.position_prior < 0.0 or self.max_frames < self.salient_count:
            raise ValueError("invalid position prior or max_frames")


def _pairwise_segment_errors(points: np.ndarray) -> np.ndarray:
    curve = np.asarray(points, dtype=np.float64)
    frames = len(curve)
    errors = np.zeros((frames, frames), dtype=np.float64)
    for start in range(frames - 2):
        tail = curve[start + 1 :] - curve[start]
        size = len(tail)
        squared = np.einsum("md,md->m", tail, tail)
        gram = tail @ tail.T
        with np.errstate(divide="ignore", invalid="ignore"):
            alpha = np.where(squared[None, :] > 1e-24, gram / squared[None, :], 0.0)
        alpha = np.clip(alpha, 0.0, 1.0)
        distance_squared = squared[:, None] - 2.0 * alpha * gram + alpha**2 * squared[None, :]
        np.maximum(distance_squared, 0.0, out=distance_squared)
        offsets = np.arange(1, size + 1, dtype=np.float64)
        interior = offsets[:, None] < offsets[None, :]
        errors[start, start + 1 :] = np.where(interior, np.sqrt(distance_squared), 0.0).max(axis=0)
    return errors


def _bottleneck_keyframes(errors: np.ndarray, count: int) -> np.ndarray:
    frames = len(errors)
    cost = np.full((frames, count + 1), np.inf, dtype=np.float64)
    back = np.full((frames, count + 1), -1, dtype=np.int64)
    cost[1:, 2] = errors[0, 1:]
    back[1:, 2] = 0
    frame_indices = np.arange(frames)
    for used in range(3, count + 1):
        candidate = np.maximum(cost[:, used - 1, None], errors)
        valid_previous = frame_indices[:, None] >= used - 2
        before_end = frame_indices[:, None] < frame_indices[None, :]
        candidate = np.where(valid_previous & before_end, candidate, np.inf)
        best = np.argmin(candidate, axis=0)
        values = candidate[best, frame_indices]
        valid_end = frame_indices >= used - 1
        cost[valid_end, used] = values[valid_end]
        back[valid_end, used] = best[valid_end]
    path = [frames - 1]
    node = frames - 1
    for used in range(count, 2, -1):
        node = int(back[node, used])
        if node < 0:
            raise RuntimeError("bottleneck keyframe DP produced no predecessor")
        path.append(node)
    path.append(0)
    selected = np.asarray(sorted(set(path)), dtype=np.int64)
    if len(selected) != count:
        raise RuntimeError("bottleneck keyframe DP produced the wrong count")
    return selected


def _removal_gain_weights(errors: np.ndarray, indices: np.ndarray) -> np.ndarray:
    gains = np.zeros(len(indices), dtype=np.float64)
    for position in range(1, len(indices) - 1):
        left, middle, right = indices[position - 1 : position + 2]
        gains[position] = max(
            0.0,
            errors[left, right] - max(errors[left, middle], errors[middle, right]),
        )
    interior_max = gains[1:-1].max() if len(indices) > 2 else 1.0
    gains[0] = interior_max
    gains[-1] = interior_max
    if gains.sum() <= 0.0:
        return np.full(len(indices), 1.0 / len(indices), dtype=np.float32)
    return ((gains + 1e-12) / (gains.sum() + len(gains) * 1e-12)).astype(np.float32)


def _row_unit(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-12)


class SalientCellMotionAdapter:
    """Convert a `(T,22,3)` body sequence into six validated 198-D tokens.

    Selection and token construction are motion-specific. The downstream
    ``PositionAwareSymmetricMaxSim`` matcher only sees ``MultiVectorItem`` and
    can therefore be reused with text passages or other tokenized modalities.
    """

    name = "salient_temporal_cell"

    def __init__(self, config: SalientCellConfig | None = None) -> None:
        self.config = config or SalientCellConfig()
        self.params = asdict(self.config)

    def __call__(self, item_id: str, joints: np.ndarray) -> MultiVectorItem:
        motion = canonicalize_joints(validate_joints(joints))
        if len(motion) > self.config.max_frames:
            mapping = np.unique(
                np.linspace(0, len(motion) - 1, self.config.max_frames).round().astype(np.int64)
            )
            reduced = motion[mapping]
        else:
            mapping = np.arange(len(motion), dtype=np.int64)
            reduced = motion
        if len(reduced) < self.config.salient_count:
            raise ValueError(
                f"need at least {self.config.salient_count} frames; got {len(reduced)}"
            )
        points = reduced.reshape(len(reduced), -1).astype(np.float64)
        errors = _pairwise_segment_errors(points)
        local_indices = _bottleneck_keyframes(errors, self.config.salient_count)
        frame_indices = mapping[local_indices]
        weights = _removal_gain_weights(errors, local_indices)

        midpoints = 0.5 * (frame_indices[:-1].astype(np.float64) + frame_indices[1:].astype(np.float64))
        starts = np.concatenate(([0], np.floor(midpoints).astype(np.int64) + 1))
        ends = np.concatenate((np.floor(midpoints).astype(np.int64), [len(motion) - 1]))
        landmarks = motion[frame_indices].reshape(len(frame_indices), -1)
        means, deltas, ranges = [], [], []
        for start, end in zip(starts, ends):
            cell = motion[int(start) : int(end) + 1]
            means.append(cell.mean(axis=0).reshape(-1))
            deltas.append((cell[-1] - cell[0]).reshape(-1))
            ranges.append([int(start), int(end)])
        vectors = np.concatenate(
            [
                _row_unit(landmarks),
                self.config.mean_scale * _row_unit(np.stack(means)),
                self.config.delta_scale * _row_unit(np.stack(deltas)),
            ],
            axis=1,
        ).astype(np.float32)
        positions = frame_indices.astype(np.float32) / max(1.0, float(len(motion) - 1))
        return MultiVectorItem(
            item_id=item_id,
            vectors=vectors,
            weights=weights,
            positions=positions,
            metadata={
                "adapter": self.name,
                "params": self.params,
                "body_joints": 22,
                "hands_used": False,
                "salient_frame_indices": frame_indices.tolist(),
                "cell_ranges": ranges,
                "selector": "perpendicular-frame-max/bottleneck-path-max",
            },
        )


class SalientCellBlock:
    """Bound adapter+matcher interface that prevents configuration drift.

    Use this facade for ordinary motion retrieval. The lower-level adapter and
    matcher stay public only for modality adapters and controlled ablations.
    """

    name = "salient_temporal_cell_block"

    def __init__(self, config: SalientCellConfig | None = None) -> None:
        self.config = config or SalientCellConfig()
        self.adapter = SalientCellMotionAdapter(self.config)
        self.matcher = PositionAwareSymmetricMaxSim(
            position_prior=self.config.position_prior
        )

    def encode(self, item_id: str, joints: np.ndarray) -> MultiVectorItem:
        return self.adapter(item_id, joints)

    def score_batch(
        self,
        queries: Iterable[tuple[str, np.ndarray]],
        candidates: Iterable[tuple[str, np.ndarray]],
        *,
        device: str = "cpu",
        evidence_top_k: int = 0,
    ) -> LateInteractionResult:
        query_items = [self.encode(item_id, joints) for item_id, joints in queries]
        candidate_items = [self.encode(item_id, joints) for item_id, joints in candidates]
        return self.matcher.score_batch(
            query_items,
            candidate_items,
            device=device,
            evidence_top_k=evidence_top_k,
        )
