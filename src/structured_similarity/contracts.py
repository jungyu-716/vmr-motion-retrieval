"""Contracts for a model-agnostic structured similarity block."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Tuple

import numpy as np


UnitKernel = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class StructuredItem:
    """One retrieval item represented as salient units and pairwise relations.

    ``units`` may be poses, token embeddings, passages, or other modality-specific
    descriptors. ``relations[i, j]`` describes the directed relation from unit i
    to unit j. The similarity block does not select or encode the units.
    """

    item_id: str
    units: np.ndarray
    weights: np.ndarray
    positions: np.ndarray
    relations: np.ndarray
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        units = np.asarray(self.units, dtype=np.float32)
        weights = np.asarray(self.weights, dtype=np.float32)
        positions = np.asarray(self.positions, dtype=np.float32)
        relations = np.asarray(self.relations, dtype=np.float32)

        if units.ndim != 2 or len(units) == 0:
            raise ValueError(f"units must have shape (K,D) with K > 0; got {units.shape}")
        k = len(units)
        if weights.shape != (k,):
            raise ValueError(f"weights must have shape ({k},); got {weights.shape}")
        if positions.ndim != 2 or positions.shape[0] != k:
            raise ValueError(f"positions must have shape ({k},P); got {positions.shape}")
        if relations.ndim != 3 or relations.shape[:2] != (k, k):
            raise ValueError(
                f"relations must have shape ({k},{k},R); got {relations.shape}"
            )
        if not all(np.isfinite(value).all() for value in (units, weights, positions, relations)):
            raise ValueError("structured item contains NaN or Inf")
        if np.any(weights < 0.0) or float(weights.sum()) <= 0.0:
            raise ValueError("weights must be non-negative and contain positive mass")

        object.__setattr__(self, "units", units)
        object.__setattr__(self, "weights", weights / weights.sum())
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "relations", relations)


@dataclass(frozen=True)
class MatchEvidence:
    """High-dimensional evidence retained for one query-candidate pair."""

    query_id: str
    candidate_id: str
    alignment: np.ndarray
    local_similarity: np.ndarray
    relation_support: np.ndarray
    unit_contributions: np.ndarray
    local_score: float
    relation_score: float
    final_score: float


@dataclass(frozen=True)
class ScoreResult:
    """Scalar retrieval scores plus optional evidence for selected pairs only."""

    scores: np.ndarray
    query_ids: List[str]
    candidate_ids: List[str]
    evidence: Dict[Tuple[int, int], MatchEvidence] = field(default_factory=dict)

