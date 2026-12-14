"""Domain-independent multi-vector similarity used by the Salient Cell block."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as functional


NEG_LARGE = -1.0e9


@dataclass(frozen=True)
class MultiVectorItem:
    """One item before final scalar aggregation.

    An upstream adapter may produce these vectors from motion cells, text
    passages, image regions, or any ordered set of same-dimensional tokens.
    """

    item_id: str
    vectors: np.ndarray
    weights: np.ndarray | None = None
    positions: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        vectors = np.asarray(self.vectors, dtype=np.float32)
        if vectors.ndim != 2 or len(vectors) < 1 or not np.isfinite(vectors).all():
            raise ValueError(f"vectors must be finite (M,D) with M >= 1; got {vectors.shape}")
        count = len(vectors)
        if self.weights is None:
            weights = np.full(count, 1.0 / count, dtype=np.float32)
        else:
            weights = np.asarray(self.weights, dtype=np.float32).reshape(-1)
            if weights.shape != (count,) or not np.isfinite(weights).all() or np.any(weights < 0):
                raise ValueError(f"weights must be finite non-negative shape ({count},)")
            if float(weights.sum()) <= 0.0:
                raise ValueError("weights must contain positive mass")
            weights = weights / weights.sum()
        if self.positions is None:
            positions = np.linspace(0.0, 1.0, count, dtype=np.float32)
        else:
            positions = np.asarray(self.positions, dtype=np.float32).reshape(-1)
            if positions.shape != (count,) or not np.isfinite(positions).all():
                raise ValueError(f"positions must be finite shape ({count},)")
            if np.any(positions < 0.0) or np.any(positions > 1.0):
                raise ValueError("positions must lie in the normalized interval [0,1]")
            if np.any(np.diff(positions) < 0.0):
                raise ValueError("positions must be non-decreasing")
        object.__setattr__(self, "vectors", vectors)
        object.__setattr__(self, "weights", weights.astype(np.float32))
        object.__setattr__(self, "positions", positions.astype(np.float32))


@dataclass(frozen=True)
class LateInteractionEvidence:
    query_id: str
    candidate_id: str
    interaction: np.ndarray
    query_to_candidate_argmax: np.ndarray
    candidate_to_query_argmax: np.ndarray
    score: float


@dataclass(frozen=True)
class LateInteractionResult:
    scores: np.ndarray
    query_ids: list[str]
    candidate_ids: list[str]
    evidence: dict[tuple[int, int], LateInteractionEvidence] = field(default_factory=dict)


def _pack(items: list[MultiVectorItem], device: torch.device) -> tuple[torch.Tensor, ...]:
    if not items:
        raise ValueError("at least one item is required")
    dimensions = {item.vectors.shape[1] for item in items}
    if len(dimensions) != 1:
        raise ValueError(f"all items must share one vector dimension; got {sorted(dimensions)}")
    rows, tokens, dimension = len(items), max(len(item.vectors) for item in items), items[0].vectors.shape[1]
    vectors = torch.zeros((rows, tokens, dimension), dtype=torch.float32, device=device)
    weights = torch.zeros((rows, tokens), dtype=torch.float32, device=device)
    positions = torch.zeros((rows, tokens), dtype=torch.float32, device=device)
    mask = torch.zeros((rows, tokens), dtype=torch.bool, device=device)
    for row, item in enumerate(items):
        length = len(item.vectors)
        vectors[row, :length] = torch.as_tensor(item.vectors, device=device)
        weights[row, :length] = torch.as_tensor(item.weights, device=device)
        positions[row, :length] = torch.as_tensor(item.positions, device=device)
        mask[row, :length] = True
    return vectors, weights, positions, mask


class PositionAwareSymmetricMaxSim:
    """Cosine token interaction followed by symmetric weighted MaxSim.

    The returned scalar is only the ranking interface. ``explain`` retains the
    full Mq x Md interaction matrix and both directional correspondences.
    """

    name = "position_aware_symmetric_maxsim"

    def __init__(self, *, position_prior: float = 0.5, gallery_chunk: int = 2048) -> None:
        if position_prior < 0.0:
            raise ValueError("position_prior must be non-negative")
        if gallery_chunk < 1:
            raise ValueError("gallery_chunk must be positive")
        self.position_prior = float(position_prior)
        self.gallery_chunk = int(gallery_chunk)

    @staticmethod
    def _interaction(
        query_vectors: torch.Tensor,
        candidate_vectors: torch.Tensor,
        query_positions: torch.Tensor,
        candidate_positions: torch.Tensor,
        query_mask: torch.Tensor,
        candidate_mask: torch.Tensor,
        position_prior: float,
    ) -> torch.Tensor:
        query = functional.normalize(query_vectors, dim=-1)
        candidate = functional.normalize(candidate_vectors, dim=-1)
        scores = torch.einsum("bqd,nkd->bnqk", query, candidate)
        if position_prior:
            delta = query_positions[:, None, :, None] - candidate_positions[None, :, None, :]
            scores = scores - position_prior * delta.pow(2)
        valid = query_mask[:, None, :, None] & candidate_mask[None, :, None, :]
        return torch.where(valid, scores, torch.full_like(scores, NEG_LARGE))

    @staticmethod
    def _aggregate(scores: torch.Tensor, query_weights: torch.Tensor, candidate_weights: torch.Tensor) -> torch.Tensor:
        forward = (scores.max(dim=-1).values * query_weights[:, None, :]).sum(dim=-1)
        backward = (scores.max(dim=-2).values * candidate_weights[None, :, :]).sum(dim=-1)
        return 0.5 * (forward + backward)

    @torch.no_grad()
    def score_batch(
        self,
        queries: Iterable[MultiVectorItem],
        candidates: Iterable[MultiVectorItem],
        *,
        device: str | torch.device = "cpu",
        evidence_top_k: int = 0,
    ) -> LateInteractionResult:
        query_items, candidate_items = list(queries), list(candidates)
        if evidence_top_k < 0:
            raise ValueError("evidence_top_k must be non-negative")
        query_dimensions = {item.vectors.shape[1] for item in query_items}
        candidate_dimensions = {item.vectors.shape[1] for item in candidate_items}
        if query_dimensions != candidate_dimensions:
            raise ValueError(
                "query and candidate items must use the same vector dimension; "
                f"got query={sorted(query_dimensions)}, candidate={sorted(candidate_dimensions)}"
            )
        target = torch.device(device)
        query_vectors, query_weights, query_positions, query_mask = _pack(query_items, target)
        candidate_vectors, candidate_weights, candidate_positions, candidate_mask = _pack(candidate_items, target)
        parts = []
        for begin in range(0, len(candidate_items), self.gallery_chunk):
            end = min(begin + self.gallery_chunk, len(candidate_items))
            interaction = self._interaction(
                query_vectors,
                candidate_vectors[begin:end],
                query_positions,
                candidate_positions[begin:end],
                query_mask,
                candidate_mask[begin:end],
                self.position_prior,
            )
            parts.append(self._aggregate(interaction, query_weights, candidate_weights[begin:end]))
        scores = torch.cat(parts, dim=1).cpu().numpy().astype(np.float32)
        retained: dict[tuple[int, int], LateInteractionEvidence] = {}
        if evidence_top_k:
            count = min(evidence_top_k, len(candidate_items))
            for query_index in range(len(query_items)):
                for candidate_index in np.argsort(-scores[query_index], kind="stable")[:count]:
                    retained[(query_index, int(candidate_index))] = self.explain(
                        query_items[query_index], candidate_items[int(candidate_index)], device=target
                    )
        return LateInteractionResult(
            scores=scores,
            query_ids=[item.item_id for item in query_items],
            candidate_ids=[item.item_id for item in candidate_items],
            evidence=retained,
        )

    @torch.no_grad()
    def explain(
        self,
        query: MultiVectorItem,
        candidate: MultiVectorItem,
        *,
        device: str | torch.device = "cpu",
    ) -> LateInteractionEvidence:
        target = torch.device(device)
        qv, qw, qp, qm = _pack([query], target)
        cv, cw, cp, cm = _pack([candidate], target)
        interaction = self._interaction(qv, cv, qp, cp, qm, cm, self.position_prior)
        score = self._aggregate(interaction, qw, cw)[0, 0]
        matrix = interaction[0, 0].cpu().numpy().astype(np.float32)
        return LateInteractionEvidence(
            query_id=query.item_id,
            candidate_id=candidate.item_id,
            interaction=matrix,
            query_to_candidate_argmax=matrix.argmax(axis=-1),
            candidate_to_query_argmax=matrix.argmax(axis=-2),
            score=float(score),
        )
