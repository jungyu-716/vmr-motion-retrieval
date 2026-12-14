"""Core retrieval stages for the isolated keyframe -> ANN -> DTW experiment.

The module deliberately has no dependency on the production retrieval entry
point.  It implements a deterministic spherical IVF-Flat index and one DTW
recurrence in both NumPy (reference) and Torch (batched execution) form.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


def row_unit(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-12)


def raw_joint_frame_tokens(canonical_joints: np.ndarray, positions: np.ndarray) -> np.ndarray:
    """Return scale-normalized, pelvis-relative raw-joint keyframe tokens."""

    motion = np.asarray(canonical_joints, dtype=np.float32)
    if motion.ndim != 3 or motion.shape[1:] != (22, 3):
        raise ValueError(f"expected (T,22,3), received {motion.shape}")
    normalized_positions = np.asarray(positions, dtype=np.float32)
    if normalized_positions.ndim != 1 or not np.isfinite(normalized_positions).all():
        raise ValueError("positions must be a finite vector")
    indices = np.rint(normalized_positions * max(0, len(motion) - 1)).astype(np.int64)
    indices = np.clip(indices, 0, len(motion) - 1)
    relative = motion - motion[:, :1]
    scale = float(np.median(np.linalg.norm(relative[:, 1:], axis=-1)))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("degenerate body scale")
    return row_unit((relative[indices] / scale).reshape(len(indices), -1))


def raw_joint_sequence(canonical_joints: np.ndarray) -> np.ndarray:
    """Frame sequence used by the raw joint Tensor-DTW control.

    Position and first-order velocity remain separate channels before the final
    row normalization.  This is a deterministic raw-joint-derived descriptor;
    it is not a learned representation.
    """

    motion = np.asarray(canonical_joints, dtype=np.float32)
    relative = motion - motion[:, :1]
    scale = float(np.median(np.linalg.norm(relative[:, 1:], axis=-1)))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("degenerate body scale")
    relative = relative / scale
    velocity = np.gradient(relative, axis=0).astype(np.float32)
    descriptor = np.concatenate(
        [relative.reshape(len(relative), -1), velocity.reshape(len(velocity), -1)],
        axis=1,
    )
    return row_unit(descriptor)


@dataclass(frozen=True)
class IVFConfig:
    clusters: int = 64
    probes: int = 16
    iterations: int = 15
    token_hits: int = 512
    seed: int = 20260901

    def __post_init__(self) -> None:
        if min(self.clusters, self.probes, self.iterations, self.token_hits) < 1:
            raise ValueError("all IVF values must be positive")
        if self.probes > self.clusters:
            raise ValueError("probes cannot exceed clusters")


class SphericalIVFFlat:
    """Small deterministic IVF-Flat index for cosine nearest-neighbour search."""

    def __init__(self, config: IVFConfig) -> None:
        self.config = config
        self.vectors: np.ndarray | None = None
        self.centroids: np.ndarray | None = None
        self.members: list[np.ndarray] | None = None

    def fit(self, vectors: np.ndarray, *, device: torch.device) -> "SphericalIVFFlat":
        values = row_unit(vectors)
        if values.ndim != 2 or len(values) < self.config.clusters:
            raise ValueError("IVF training requires at least one vector per cluster")
        x = torch.as_tensor(values, dtype=torch.float32, device=device)
        generator = torch.Generator(device=device)
        generator.manual_seed(self.config.seed)
        first = int(torch.randint(len(x), (1,), generator=generator, device=device).item())
        selected = [first]
        nearest = 1.0 - x @ x[first]
        for _ in range(1, self.config.clusters):
            next_index = int(torch.argmax(nearest).item())
            selected.append(next_index)
            nearest = torch.minimum(nearest, 1.0 - x @ x[next_index])
        centroids = x[selected].clone()
        assignments = torch.zeros(len(x), dtype=torch.long, device=device)
        for _ in range(self.config.iterations):
            pieces = []
            for start in range(0, len(x), 4096):
                pieces.append(torch.argmax(x[start : start + 4096] @ centroids.T, dim=1))
            assignments = torch.cat(pieces)
            sums = torch.zeros_like(centroids)
            counts = torch.zeros(self.config.clusters, dtype=torch.float32, device=device)
            sums.index_add_(0, assignments, x)
            counts.index_add_(0, assignments, torch.ones(len(x), device=device))
            nonempty = counts > 0
            centroids[nonempty] = sums[nonempty] / counts[nonempty, None]
            centroids = torch.nn.functional.normalize(centroids, dim=1)
        assignment_np = assignments.cpu().numpy()
        self.vectors = values
        self.centroids = centroids.cpu().numpy().astype(np.float32)
        self.members = [np.flatnonzero(assignment_np == index) for index in range(self.config.clusters)]
        if sum(len(item) for item in self.members) != len(values):
            raise RuntimeError("IVF assignment lost vectors")
        return self

    def search(self, queries: np.ndarray, hits: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        if self.vectors is None or self.centroids is None or self.members is None:
            raise RuntimeError("fit must be called before search")
        q = row_unit(queries)
        requested = int(hits or self.config.token_hits)
        all_indices, all_scores = [], []
        for token in q:
            centroid_order = np.argsort(-(self.centroids @ token))[: self.config.probes]
            pool = np.unique(np.concatenate([self.members[index] for index in centroid_order]))
            similarities = self.vectors[pool] @ token
            count = min(requested, len(pool))
            local = np.argpartition(-similarities, count - 1)[:count]
            local = local[np.argsort(-similarities[local], kind="stable")]
            all_indices.append(pool[local])
            all_scores.append(similarities[local])
        width = min(len(item) for item in all_indices)
        return (
            np.stack([item[:width] for item in all_indices]).astype(np.int64),
            np.stack([item[:width] for item in all_scores]).astype(np.float32),
        )


def exact_motion_scores(query_tokens: np.ndarray, gallery_tokens: np.ndarray) -> np.ndarray:
    """One-way mean-MaxSim used only as the coarse raw-joint candidate score."""

    query = row_unit(query_tokens)
    gallery = row_unit(gallery_tokens)
    pairwise = query @ gallery.reshape(-1, gallery.shape[-1]).T
    pairwise = pairwise.reshape(len(query), len(gallery), gallery.shape[1])
    return pairwise.max(axis=2).mean(axis=0).astype(np.float32)


def ann_motion_candidates(
    query_tokens: np.ndarray,
    gallery_tokens: np.ndarray,
    index: SphericalIVFFlat,
    *,
    count: int,
    excluded: np.ndarray | None = None,
    token_recall_k: int = 20,
) -> dict[str, np.ndarray | float | int | bool]:
    """Generate motion candidates from IVF token hits, then score that pool exactly."""

    token_indices, _ = index.search(query_tokens)
    pool = np.unique(token_indices // gallery_tokens.shape[1])
    dense_scores = exact_motion_scores(query_tokens, gallery_tokens)
    allowed = np.ones(len(gallery_tokens), dtype=bool)
    if excluded is not None:
        allowed[np.asarray(excluded, dtype=np.int64)] = False
    pool = pool[allowed[pool]]
    ann_pool_size_before_fallback = len(pool)
    fallback = False
    if len(pool) < count:
        fallback = True
        supplement = np.flatnonzero(allowed & ~np.isin(np.arange(len(allowed)), pool))
        supplement = supplement[np.argsort(-dense_scores[supplement], kind="stable")]
        pool = np.concatenate([pool, supplement[: count - len(pool)]])
    order = pool[np.argsort(-dense_scores[pool], kind="stable")]
    candidates = order[:count]
    exact_order = np.flatnonzero(allowed)
    exact_order = exact_order[np.argsort(-dense_scores[exact_order], kind="stable")]
    exact_top = exact_order[:count]

    flat_gallery = row_unit(gallery_tokens.reshape(-1, gallery_tokens.shape[-1]))
    recalls = []
    for q_index, token in enumerate(row_unit(query_tokens)):
        exact_token = np.argsort(-(flat_gallery @ token), kind="stable")[:token_recall_k]
        recalls.append(len(set(exact_token.tolist()) & set(token_indices[q_index].tolist())) / token_recall_k)
    return {
        "candidates": candidates.astype(np.int64),
        "dense_scores": dense_scores,
        "exact_top_overlap": float(len(set(candidates.tolist()) & set(exact_top.tolist())) / count),
        "token_recall": float(np.mean(recalls)),
        "fallback_used": fallback,
        "ann_pool_size_before_fallback": int(ann_pool_size_before_fallback),
        "pool_size": int(len(pool)),
    }


def _band_width(length: int, fraction: float) -> int:
    if fraction <= 0.0 or fraction > 1.0:
        raise ValueError("band fraction must be in (0,1]")
    return max(1, int(np.ceil(length * fraction)))


def dtw_distance_numpy(query: np.ndarray, candidate: np.ndarray, *, band: float) -> float:
    """Reference cosine-cost DTW; the chosen accumulated path is length-normalized."""

    q = row_unit(query)
    c = row_unit(candidate)
    width = max(_band_width(max(len(q), len(c)), band), abs(len(q) - len(c)))
    costs = 1.0 - q @ c.T
    previous = np.full(len(c) + 1, np.inf, dtype=np.float64)
    previous_length = np.zeros(len(c) + 1, dtype=np.int64)
    previous[0] = 0.0
    for i in range(1, len(q) + 1):
        current = np.full(len(c) + 1, np.inf, dtype=np.float64)
        current_length = np.zeros(len(c) + 1, dtype=np.int64)
        for j in range(max(1, i - width), min(len(c), i + width) + 1):
            predecessors = np.asarray([previous[j], current[j - 1], previous[j - 1]])
            choice = int(np.argmin(predecessors))
            lengths = (previous_length[j], current_length[j - 1], previous_length[j - 1])
            current[j] = float(costs[i - 1, j - 1]) + float(predecessors[choice])
            current_length[j] = int(lengths[choice]) + 1
        previous, previous_length = current, current_length
    return float(previous[-1] / max(1, int(previous_length[-1])))


def tensor_dtw_distance(
    query: torch.Tensor,
    candidates: torch.Tensor,
    *,
    band: float,
) -> torch.Tensor:
    """Batched Torch form of :func:`dtw_distance_numpy` for equal-length tensors."""

    if query.ndim != 2 or candidates.ndim != 3 or candidates.shape[1] != query.shape[0]:
        raise ValueError("expected query (L,D) and candidates (B,L,D)")
    if query.shape[1] != candidates.shape[2]:
        raise ValueError("query and candidate feature dimensions differ")
    q = torch.nn.functional.normalize(query.float(), dim=1)
    c = torch.nn.functional.normalize(candidates.float(), dim=2)
    costs = 1.0 - torch.einsum("id,bjd->bij", q, c)
    batch, length = candidates.shape[:2]
    width = _band_width(length, band)
    previous = torch.full((batch, length + 1), torch.inf, device=query.device)
    previous_length = torch.zeros((batch, length + 1), dtype=torch.int32, device=query.device)
    previous[:, 0] = 0.0
    for i in range(1, length + 1):
        current = torch.full_like(previous, torch.inf)
        current_length = torch.zeros_like(previous_length)
        for j in range(max(1, i - width), min(length, i + width) + 1):
            choices = torch.stack([previous[:, j], current[:, j - 1], previous[:, j - 1]], dim=1)
            values, indices = torch.min(choices, dim=1)
            length_choices = torch.stack(
                [previous_length[:, j], current_length[:, j - 1], previous_length[:, j - 1]],
                dim=1,
            )
            current[:, j] = costs[:, i - 1, j - 1] + values
            current_length[:, j] = torch.gather(length_choices, 1, indices[:, None])[:, 0] + 1
        previous, previous_length = current, current_length
    return previous[:, -1] / previous_length[:, -1].clamp_min(1)


def cascade_rank_scores(
    coarse_scores: np.ndarray,
    candidates: np.ndarray,
    distances: np.ndarray,
) -> np.ndarray:
    """Put every reranked candidate above the untouched coarse tail."""

    coarse = np.asarray(coarse_scores, dtype=np.float64)
    candidate_indices = np.asarray(candidates, dtype=np.int64)
    distance_values = np.asarray(distances, dtype=np.float64)
    if len(candidate_indices) != len(distance_values):
        raise ValueError("candidate and distance counts differ")
    coarse_order = np.argsort(-coarse, kind="stable")
    scores = np.empty(len(coarse), dtype=np.float64)
    scores[coarse_order] = np.linspace(1.0, 0.0, len(coarse), endpoint=False)
    reranked = candidate_indices[np.argsort(distance_values, kind="stable")]
    scores[reranked] = 2.0 + np.linspace(1.0, 0.0, len(reranked), endpoint=False)
    return scores.astype(np.float32)
