"""Isolated retrieval-key coverage and bottleneck-DTW experiment.

The code is action agnostic.  Captions, query names and class labels are never
inputs.  It reuses the frozen Salient/Uniform key locations from the preceding
experiment and separates boundary-key policy, candidate aggregation and final
matcher aggregation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.event_retrieval.ivf_reference import IVFConfig, SphericalIVFFlat, row_unit


SELECTORS = (
    "uniform4_interior",
    "salient4_interior",
    "salient6_boundary",
    "adaptive_boundary",
)
AGGREGATORS = ("mean", "coverage")
MATCHERS = ("mean_dtw", "bottleneck_dtw")


def retrieval_indices(cache: dict[str, np.ndarray], selector: str) -> np.ndarray:
    """Derive compact retrieval keys from a frozen selection cache.

    End points are necessary boundary constraints for curve reconstruction, but
    are not automatically action-salient.  The two ``*_interior`` controls drop
    exactly those mandatory endpoints.  Both then contain four keys, so their
    comparison changes placement rather than count.
    """
    source = {
        "uniform4_interior": "uniform6",
        "salient4_interior": "salient6",
        "salient6_boundary": "salient6",
        "adaptive_boundary": "salient_adaptive",
    }.get(selector)
    if source is None:
        raise ValueError(selector)
    base = np.asarray(cache[source], dtype=np.int64)
    if base.ndim != 2:
        raise ValueError("Index cache must be two dimensional")
    rows = []
    for row in base:
        valid = row[row >= 0]
        if selector.endswith("interior"):
            if len(valid) < 3:
                raise ValueError("Boundary removal would leave no key")
            valid = valid[1:-1]
        rows.append(valid)
    width = max(map(len, rows))
    result = np.full((len(rows), width), -1, dtype=np.int64)
    for i, row in enumerate(rows):
        result[i, :len(row)] = row
    return result


def gather_keys(sequences: np.ndarray, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(sequences, dtype=np.float32)
    ix = np.asarray(indices, dtype=np.int64)
    if values.ndim != 3 or ix.ndim != 2 or len(values) != len(ix):
        raise ValueError("Expected aligned (B,T,D) sequences and (B,K) indices")
    mask = ix >= 0
    if np.any(mask.sum(1) < 1) or np.any(ix[mask] >= values.shape[1]):
        raise ValueError("Invalid selected index")
    for row, valid in zip(ix, mask):
        if np.any(np.diff(row[valid]) <= 0):
            raise ValueError("Selected indices must be strictly increasing")
    keys = values[np.arange(len(values))[:, None], ix.clip(0)].copy()
    keys[~mask] = 0
    return keys, mask


def coverage_scores(
    query_keys: np.ndarray,
    gallery_keys: np.ndarray,
    gallery_mask: np.ndarray,
    aggregation: str,
) -> tuple[np.ndarray, np.ndarray]:
    """One-way query-key coverage over raw 22-joint pose tokens.

    ``mean`` exactly matches the preceding coarse definition. ``coverage`` is
    directed Hausdorff similarity: the least-covered query key controls the
    motion score.  This removes the mean-dilution failure without a learned or
    action-specific threshold.
    """
    if aggregation not in AGGREGATORS:
        raise ValueError(aggregation)
    q = row_unit(np.asarray(query_keys, dtype=np.float32)[..., :66])
    g = row_unit(np.asarray(gallery_keys, dtype=np.float32)[..., :66])
    mask = np.asarray(gallery_mask, dtype=bool)
    if q.ndim != 2 or g.ndim != 3 or mask.shape != g.shape[:2] or q.shape[1] != g.shape[2]:
        raise ValueError("Invalid key arrays")
    similarity = np.einsum("qd,nkd->qnk", q, g)
    similarity = np.where(mask[None], similarity, -np.inf)
    per_query_key = similarity.max(axis=2)
    score = per_query_key.mean(axis=0) if aggregation == "mean" else per_query_key.min(axis=0)
    return score.astype(np.float32), per_query_key.astype(np.float32)


@dataclass
class CandidateResult:
    candidates: np.ndarray
    dense_scores: np.ndarray
    per_query_key: np.ndarray
    exact_top100_overlap: float
    ann_pool_size: int
    fallback: bool


class CoverageANN:
    """Shared IVF token pool with independently controlled motion aggregation."""

    def __init__(self, keys: np.ndarray, mask: np.ndarray, device: str = "cuda") -> None:
        self.keys = np.asarray(keys, dtype=np.float32)
        self.mask = np.asarray(mask, dtype=bool)
        tokens = row_unit(self.keys[..., :66])
        self.owner = np.broadcast_to(np.arange(len(keys))[:, None], self.mask.shape)[self.mask]
        self.index = SphericalIVFFlat(IVFConfig()).fit(tokens[self.mask], device=torch.device(device))

    def candidates(self, query_keys: np.ndarray, aggregation: str, count: int = 100) -> CandidateResult:
        q = np.asarray(query_keys, dtype=np.float32)
        hits, _ = self.index.search(row_unit(q[..., :66]))
        pool = np.unique(self.owner[hits])
        scores, per_key = coverage_scores(q, self.keys, self.mask, aggregation)
        exact = np.argsort(-scores, kind="stable")[:count]
        fallback = len(pool) < count
        if fallback:
            pool = np.union1d(pool, exact)
        selected = pool[np.argsort(-scores[pool], kind="stable")[:count]]
        overlap = len(set(selected.tolist()) & set(exact.tolist())) / count
        return CandidateResult(selected, scores, per_key, float(overlap), int(len(pool)), bool(fallback))


def bottleneck_key_dtw(
    query_keys: torch.Tensor,
    gallery_keys: torch.Tensor,
    gallery_mask: torch.Tensor,
    band: float = .15,
) -> torch.Tensor:
    """Minimum-bottleneck monotone path over selected keys only.

    Recurrence: D[i,j] = max(local[i,j], min(predecessors)).  It asks whether
    every query retrieval key can be covered along one ordered path; unlike a
    sum/mean path, one missing action-defining key cannot be diluted by many
    generic keys.
    """
    q, g, mask = query_keys, gallery_keys, gallery_mask
    if q.ndim != 2 or g.ndim != 3 or q.shape[1] != g.shape[2] or mask.shape != g.shape[:2]:
        raise ValueError("Expected query(Kq,D), gallery(B,Kmax,D), mask(B,Kmax)")
    if not 0 < band <= 1 or not torch.isfinite(q).all() or not torch.isfinite(g[mask]).all():
        raise ValueError("Invalid values/band")
    lengths = mask.sum(1).long()
    if len(q) == 0 or torch.any(lengths < 1):
        raise ValueError("Empty key sequence")
    prefix = torch.arange(g.shape[1], device=g.device)[None] < lengths[:, None]
    if not torch.equal(mask, prefix):
        raise ValueError("Keys must use compact prefix padding")
    q = torch.nn.functional.normalize(q.float(), dim=-1)
    g = torch.nn.functional.normalize(torch.where(mask[..., None], g, 0).float(), dim=-1)
    local = (1 - torch.einsum("id,bjd->bij", q, g)).clamp(0, 2)
    batch, tq, tg = local.shape
    width = torch.maximum(
        torch.ceil(torch.maximum(lengths, torch.full_like(lengths, tq)) * band).long(),
        (lengths - tq).abs(),
    ).clamp_min(1)
    previous = torch.full((batch, tg + 1), torch.inf, device=q.device)
    previous[:, 0] = 0
    for i in range(1, tq + 1):
        current = torch.full_like(previous, torch.inf)
        for j in range(1, tg + 1):
            predecessor = torch.minimum(torch.minimum(previous[:, j], current[:, j - 1]), previous[:, j - 1])
            valid = (j <= lengths) & (abs(i - j) <= width)
            current[:, j] = torch.where(valid, torch.maximum(local[:, i - 1, j - 1], predecessor), torch.inf)
        previous = current
    result = previous.gather(1, lengths[:, None])[:, 0]
    if not torch.isfinite(result).all():
        raise RuntimeError("Unreachable/nonfinite DTW path")
    return result


def bottleneck_key_dtw_numpy(query: np.ndarray, candidate: np.ndarray, band: float = .15) -> float:
    q, g = row_unit(query), row_unit(candidate)
    width = max(1, int(np.ceil(max(len(q), len(g)) * band)), abs(len(q) - len(g)))
    local = np.clip(1 - q @ g.T, 0, 2)
    previous = np.full(len(g) + 1, np.inf)
    previous[0] = 0
    for i in range(1, len(q) + 1):
        current = np.full(len(g) + 1, np.inf)
        for j in range(1, len(g) + 1):
            if abs(i - j) <= width:
                current[j] = max(local[i - 1, j - 1], min(previous[j], current[j - 1], previous[j - 1]))
        previous = current
    if not np.isfinite(previous[-1]):
        raise RuntimeError("Unreachable DTW path")
    return float(previous[-1])
