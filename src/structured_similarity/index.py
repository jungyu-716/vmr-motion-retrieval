"""Serializable fixed-token index for production Salient Cell queries."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from .late_interaction import MultiVectorItem, PositionAwareSymmetricMaxSim
from .salient_cell import SalientCellConfig


@dataclass(frozen=True)
class SalientCellIndex:
    ids: list[str]
    vectors: np.ndarray
    weights: np.ndarray
    positions: np.ndarray
    config: SalientCellConfig

    def __post_init__(self) -> None:
        vectors = np.asarray(self.vectors, dtype=np.float32)
        weights = np.asarray(self.weights, dtype=np.float32)
        positions = np.asarray(self.positions, dtype=np.float32)
        count, tokens = len(self.ids), self.config.salient_count
        if vectors.shape != (count, tokens, 198):
            raise ValueError(f"vectors must have shape ({count},{tokens},198); got {vectors.shape}")
        if weights.shape != (count, tokens) or positions.shape != (count, tokens):
            raise ValueError("index weights/positions do not match IDs and salient_count")
        if len(set(self.ids)) != count:
            raise ValueError("index IDs must be unique")
        if not all(np.isfinite(value).all() for value in (vectors, weights, positions)):
            raise ValueError("index contains NaN or Inf")
        if np.any(weights < 0.0) or np.any(weights.sum(axis=1) <= 0.0):
            raise ValueError("index weights must be non-negative with positive row mass")
        if not np.allclose(weights.sum(axis=1), 1.0, atol=1e-5):
            raise ValueError("index weight rows must sum to one")
        if np.any(positions < 0.0) or np.any(positions > 1.0):
            raise ValueError("index positions must lie in [0,1]")
        if np.any(np.diff(positions, axis=1) < 0.0):
            raise ValueError("index positions must be non-decreasing")
        object.__setattr__(self, "vectors", vectors)
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "positions", positions)

    def items(self) -> list[MultiVectorItem]:
        return [
            MultiVectorItem(
                item_id=item_id,
                vectors=self.vectors[index],
                weights=self.weights[index],
                positions=self.positions[index],
                metadata={"source": "salient_cell_index", "config": asdict(self.config)},
            )
            for index, item_id in enumerate(self.ids)
        ]

    @torch.no_grad()
    def search(
        self,
        query: MultiVectorItem,
        *,
        top_k: int = 10,
        device: str = "cpu",
    ) -> list[tuple[str, float]]:
        if query.vectors.shape[1] != 198:
            raise ValueError("Salient Cell query token dimension must be 198")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        matcher = PositionAwareSymmetricMaxSim(position_prior=self.config.position_prior)
        target = torch.device(device)
        query_vectors = torch.as_tensor(query.vectors[None], dtype=torch.float32, device=target)
        query_weights = torch.as_tensor(query.weights[None], dtype=torch.float32, device=target)
        query_positions = torch.as_tensor(query.positions[None], dtype=torch.float32, device=target)
        query_mask = torch.ones(query_weights.shape, dtype=torch.bool, device=target)
        parts: list[np.ndarray] = []
        for begin in range(0, len(self.ids), matcher.gallery_chunk):
            end = min(begin + matcher.gallery_chunk, len(self.ids))
            candidate_vectors = torch.as_tensor(
                self.vectors[begin:end], dtype=torch.float32, device=target
            )
            candidate_weights = torch.as_tensor(
                self.weights[begin:end], dtype=torch.float32, device=target
            )
            candidate_positions = torch.as_tensor(
                self.positions[begin:end], dtype=torch.float32, device=target
            )
            candidate_mask = torch.ones(
                candidate_weights.shape,
                dtype=torch.bool,
                device=target,
            )
            interaction = matcher._interaction(
                query_vectors,
                candidate_vectors,
                query_positions,
                candidate_positions,
                query_mask,
                candidate_mask,
                matcher.position_prior,
            )
            part = matcher._aggregate(
                interaction,
                query_weights,
                candidate_weights,
            )[0]
            parts.append(part.cpu().numpy().astype(np.float32))
        scores = np.concatenate(parts)
        count = min(top_k, len(scores))
        order = np.argsort(-scores, kind="stable")[:count]
        return [(self.ids[int(index)], float(scores[int(index)])) for index in order]

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            target,
            ids=np.asarray(self.ids),
            vectors=self.vectors,
            weights=self.weights,
            positions=self.positions,
            config_json=np.asarray(json.dumps(asdict(self.config), sort_keys=True)),
        )

    @classmethod
    def load(cls, path: str | Path) -> "SalientCellIndex":
        with np.load(Path(path), allow_pickle=False) as archive:
            config = SalientCellConfig(**json.loads(str(archive["config_json"])))
            return cls(
                ids=[str(value) for value in archive["ids"].tolist()],
                vectors=np.asarray(archive["vectors"], dtype=np.float32),
                weights=np.asarray(archive["weights"], dtype=np.float32),
                positions=np.asarray(archive["positions"], dtype=np.float32),
                config=config,
            )
