"""동일한 TMR latent에 적용하는 training-free 유사도 함수들."""

from __future__ import annotations

import itertools
from typing import Any, Dict, List, Protocol

import numpy as np
import torch
import torch.nn.functional as F

from .contracts import Repr, ReprStore


class Similarity(Protocol):
    name: str
    requires: frozenset[str]
    params: Dict[str, Any]

    def prepare(self, store: ReprStore, device: torch.device) -> None: ...

    def score_batch(
        self,
        queries: np.ndarray,
        query_indices: np.ndarray,
    ) -> torch.Tensor: ...

    def score_reprs(
        self, queries: List[Repr], db: ReprStore, chunk: int = 4096
    ) -> torch.Tensor: ...


class _LatentSimilarity:
    requires = frozenset({"z"})
    key = "z"
    params: Dict[str, Any] = {}

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.db = torch.empty(0)

    def prepare(self, store: ReprStore, device: torch.device) -> None:
        self.device = device
        vectors = torch.as_tensor(store.fixed[self.key], dtype=torch.float32, device=device)
        self.db = F.normalize(vectors, dim=1)

    def _queries(self, queries: np.ndarray) -> torch.Tensor:
        tensor = torch.as_tensor(queries, dtype=torch.float32, device=self.device)
        return F.normalize(tensor, dim=1)

    def score_reprs(
        self, queries: List[Repr], db: ReprStore, chunk: int = 4096
    ) -> torch.Tensor:
        vectors = np.stack([np.asarray(query[self.key], dtype=np.float32) for query in queries])
        return self.score_batch(vectors, np.full(len(queries), -1, dtype=np.int64))


class CosineSimilarity(_LatentSimilarity):
    """VMR-2 baseline: L2-normalized latent dot product."""

    name = "cosine"

    def score_batch(self, queries: np.ndarray, query_indices: np.ndarray) -> torch.Tensor:
        return self._queries(queries) @ self.db.T


class LegacyCosineSimilarity(CosineSimilarity):
    """폐기 전 legacy representation의 cosine 재현용 대조군."""

    name = "S0"
    key = "z_s0"
    requires = frozenset({"z_s0"})
    params = {"representation": "legacy_z"}


class ReferenceCosineSimilarity(CosineSimilarity):
    """저자 HumanML3D feature 기반 canonical baseline."""

    name = "S0p"
    key = "z"
    params = {"representation": "reference_z"}


class FrameMeanCosineSimilarity(CosineSimilarity):
    """TMR encoder를 통과하지 않은 frame-mean 263-D cosine."""

    name = "S1"
    key = "feat263_mean"
    requires = frozenset({"feat263_mean"})
    params = {"normalized_features": True}


class RawFrameMeanCosineSimilarity(CosineSimilarity):
    name = "S1raw"
    key = "feat263_mean_raw"
    requires = frozenset({"feat263_mean_raw"})
    params = {"normalized_features": False}


class EuclideanSimilarity(_LatentSimilarity):
    """단위벡터의 음의 제곱 유클리드 거리; cosine과 순위가 같아야 한다."""

    name = "euclidean_unit"

    def score_batch(self, queries: np.ndarray, query_indices: np.ndarray) -> torch.Tensor:
        cosine = self._queries(queries) @ self.db.T
        return 2.0 * cosine - 2.0


class CenteredCosineSimilarity(_LatentSimilarity):
    """Gallery 전역 평균을 제거한 뒤 계산하는 cosine."""

    name = "centered_cosine"
    params = {"center": "gallery_mean"}

    def __init__(self) -> None:
        super().__init__()
        self.mean = torch.empty(0)

    def prepare(self, store: ReprStore, device: torch.device) -> None:
        self.device = device
        raw = torch.as_tensor(store.fixed["z"], dtype=torch.float32, device=device)
        self.mean = raw.mean(dim=0, keepdim=True)
        self.db = F.normalize(raw - self.mean, dim=1)

    def score_batch(self, queries: np.ndarray, query_indices: np.ndarray) -> torch.Tensor:
        query = torch.as_tensor(queries, dtype=torch.float32, device=self.device)
        query = F.normalize(query - self.mean, dim=1)
        return query @ self.db.T


class SampledCSLSSimilarity(_LatentSimilarity):
    """Sampled reference bank로 계산한 CSLS hubness 보정.

    정확한 full CSLS는 N^2 이웃 계산이 필요하다. 이 구현은 seed로 고정한 reference
    subset을 사용하며, sample size와 k를 결과 메타데이터에 기록한다.
    """

    name = "sampled_csls"

    def __init__(self, k: int = 10, sample_size: int = 4096, seed: int = 42) -> None:
        super().__init__()
        self.k = k
        self.sample_size = sample_size
        self.seed = seed
        self.reference_indices = np.empty(0, dtype=np.int64)
        self.reference = torch.empty(0)
        self.db_density = torch.empty(0)
        self._reference_position: Dict[int, int] = {}
        self.params = {"k": k, "sample_size": sample_size, "seed": seed}

    @torch.no_grad()
    def prepare(self, store: ReprStore, device: torch.device) -> None:
        super().prepare(store, device)
        if self.k <= 0:
            raise ValueError("CSLS k must be positive.")
        sample_size = min(self.sample_size, len(store))
        if sample_size <= self.k:
            raise ValueError("CSLS reference sample must be larger than k.")
        rng = np.random.RandomState(self.seed)
        self.reference_indices = np.sort(
            rng.choice(len(store), size=sample_size, replace=False)
        )
        self.reference = self.db[
            torch.as_tensor(self.reference_indices, dtype=torch.long, device=device)
        ]
        self._reference_position = {
            int(index): position
            for position, index in enumerate(self.reference_indices.tolist())
        }

        density_parts = []
        chunk_size = 1024
        for start in range(0, len(store), chunk_size):
            end = min(start + chunk_size, len(store))
            scores = self.db[start:end] @ self.reference.T
            for local_row, global_index in enumerate(range(start, end)):
                position = self._reference_position.get(global_index)
                if position is not None:
                    scores[local_row, position] = float("-inf")
            density_parts.append(torch.topk(scores, self.k, dim=1).values.mean(dim=1))
        self.db_density = torch.cat(density_parts, dim=0)

    @torch.no_grad()
    def score_batch(self, queries: np.ndarray, query_indices: np.ndarray) -> torch.Tensor:
        query = self._queries(queries)
        cosine = query @ self.db.T
        reference_scores = query @ self.reference.T
        for row, global_index in enumerate(query_indices.tolist()):
            position = self._reference_position.get(int(global_index))
            if position is not None:
                reference_scores[row, position] = float("-inf")
        query_density = torch.topk(reference_scores, self.k, dim=1).values.mean(dim=1)
        return 2.0 * cosine - query_density[:, None] - self.db_density[None, :]


class JointTrajectorySimilarity:
    """관절별 cosine distance를 mean/max/softmax로 집계하는 S3."""

    name = "S3"
    requires = frozenset({"joints_vec"})

    def __init__(self, aggregation: str = "mean", tau: float = 0.1) -> None:
        if aggregation not in {"mean", "max", "softmax"}:
            raise ValueError("S3 aggregation must be mean, max, or softmax")
        self.aggregation = aggregation
        self.tau = tau
        self.params = {"aggregation": aggregation, "tau": tau}
        self.device = torch.device("cpu")
        self.db = torch.empty(0)

    def prepare(self, store: ReprStore, device: torch.device) -> None:
        self.device = device
        vectors = torch.as_tensor(
            store.fixed["joints_vec"], dtype=torch.float32, device=device
        )
        self.db = F.normalize(vectors, dim=-1)

    def _aggregate(self, distance: torch.Tensor) -> torch.Tensor:
        if self.aggregation == "mean":
            return -distance.mean(dim=-1)
        if self.aggregation == "max":
            return -distance.max(dim=-1).values
        weights = torch.softmax(distance / self.tau, dim=-1)
        return -(weights * distance).sum(dim=-1)

    @torch.no_grad()
    def score_reprs(
        self, queries: List[Repr], db: ReprStore, chunk: int = 4096
    ) -> torch.Tensor:
        query = torch.as_tensor(
            np.stack([value["joints_vec"] for value in queries]),
            dtype=torch.float32,
            device=self.device,
        )
        query = F.normalize(query, dim=-1)
        parts = []
        for start in range(0, len(db), chunk):
            candidate = self.db[start : start + chunk]
            cosine = torch.einsum("qjd,njd->qnj", query, candidate)
            parts.append(self._aggregate(1.0 - cosine))
        return torch.cat(parts, dim=1)


class KeyframeSimilarity:
    """관절축 MPJPE를 유지하는 S4 keyframe set/sequence similarity."""

    name = "S4"
    requires = frozenset({"keyframes"})

    def __init__(self, distance: str = "chamfer", max_full_pairs: int = 2_000_000) -> None:
        if distance not in {"chamfer", "hungarian", "dtw"}:
            raise ValueError("S4 distance must be chamfer, hungarian, or dtw")
        self.distance = distance
        self.max_full_pairs = max_full_pairs
        self.params = {"distance": distance, "max_full_pairs": max_full_pairs}
        self.device = torch.device("cpu")
        self.db = torch.empty(0)

    def prepare(self, store: ReprStore, device: torch.device) -> None:
        self.device = device
        self.db = torch.as_tensor(
            store.fixed["keyframes"], dtype=torch.float32, device=device
        )

    @staticmethod
    def _pose_cost(query: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        delta = query[:, None, :, None, :, :] - candidate[None, :, None, :, :, :]
        return torch.linalg.vector_norm(delta, dim=-1).mean(dim=-1)

    def _chamfer(self, cost: torch.Tensor) -> torch.Tensor:
        return 0.5 * (cost.min(dim=3).values.mean(dim=2) + cost.min(dim=2).values.mean(dim=2))

    def _dtw(self, cost: torch.Tensor) -> torch.Tensor:
        qn, bn, kq, kd = cost.shape
        dp = torch.full_like(cost, float("inf"))
        path_length = torch.zeros_like(cost)
        dp[:, :, 0, 0] = cost[:, :, 0, 0]
        path_length[:, :, 0, 0] = 1.0
        for i in range(kq):
            for j in range(kd):
                if i == 0 and j == 0:
                    continue
                previous = []
                previous_length = []
                if i > 0:
                    previous.append(dp[:, :, i - 1, j])
                    previous_length.append(path_length[:, :, i - 1, j])
                if j > 0:
                    previous.append(dp[:, :, i, j - 1])
                    previous_length.append(path_length[:, :, i, j - 1])
                if i > 0 and j > 0:
                    previous.append(dp[:, :, i - 1, j - 1])
                    previous_length.append(path_length[:, :, i - 1, j - 1])
                stacked = torch.stack(previous)
                best_value, best_index = stacked.min(dim=0)
                lengths = torch.stack(previous_length)
                best_length = torch.gather(lengths, 0, best_index.unsqueeze(0)).squeeze(0)
                dp[:, :, i, j] = cost[:, :, i, j] + best_value
                path_length[:, :, i, j] = best_length + 1.0
        return dp[:, :, -1, -1] / path_length[:, :, -1, -1].clamp_min(1.0)

    def _hungarian(self, cost: torch.Tensor) -> torch.Tensor:
        k = cost.shape[-1]
        if cost.shape[-2] != k or k > 7:
            raise ValueError("Hungarian exhaustive search requires equal K <= 7")
        row = torch.arange(k, device=cost.device)
        best = torch.full(cost.shape[:2], float("inf"), device=cost.device)
        for permutation in itertools.permutations(range(k)):
            column = torch.as_tensor(permutation, device=cost.device)
            assignment = cost[:, :, row, column].mean(dim=-1)
            best = torch.minimum(best, assignment)
        return best

    @torch.no_grad()
    def score_reprs(
        self, queries: List[Repr], db: ReprStore, chunk: int = 512
    ) -> torch.Tensor:
        if self.distance in {"hungarian", "dtw"} and len(queries) * len(db) > self.max_full_pairs:
            raise RuntimeError(
                f"S4-{self.distance} full evaluation exceeds {self.max_full_pairs:,} pairs; "
                "use fewer queries or rerank candidates"
            )
        query = torch.as_tensor(
            np.stack([value["keyframes"] for value in queries]),
            dtype=torch.float32,
            device=self.device,
        )
        parts = []
        for start in range(0, len(db), chunk):
            cost = self._pose_cost(query, self.db[start : start + chunk])
            if self.distance == "chamfer":
                distance = self._chamfer(cost)
            elif self.distance == "hungarian":
                distance = self._hungarian(cost)
            else:
                distance = self._dtw(cost)
            parts.append(-distance)
        return torch.cat(parts, dim=1)


class FeatureDTWReranker:
    """S0p Top-N 후보에만 적용하는 normalized 263-D sequence DTW."""

    name = "S2"
    requires = frozenset()

    def __init__(self, top_n: int = 1000, band_ratio: float | None = None) -> None:
        self.top_n = top_n
        self.band_ratio = band_ratio
        self.params = {"top_n": top_n, "band_ratio": band_ratio, "rerank_only": True}

    def prepare(self, store: ReprStore, device: torch.device) -> None:
        if "feat263" not in store.ragged and "features_dir" not in store.meta:
            raise KeyError("S2 requires ragged feat263 or store.meta['features_dir']")

    def _db_feature(self, db: ReprStore, index: int) -> np.ndarray:
        if "feat263" in db.ragged:
            return db.ragged["feat263"][index]
        feature = np.load(f"{db.meta['features_dir']}/{db.ids[index]}.npy")
        mean = np.asarray(db.meta["mean"], dtype=np.float32)
        std = np.asarray(db.meta["std"], dtype=np.float32)
        return ((feature - mean) / (std + 1e-8)).astype(np.float32)

    def _dtw_distance(self, left: np.ndarray, right: np.ndarray) -> float:
        left = np.asarray(left, dtype=np.float32)
        right = np.asarray(right, dtype=np.float32)
        n, m = len(left), len(right)
        band = max(n, m) if self.band_ratio is None else max(abs(n - m), int(max(n, m) * self.band_ratio))
        previous = np.full(m + 1, np.inf, dtype=np.float64)
        previous[0] = 0.0
        for i in range(1, n + 1):
            current = np.full(m + 1, np.inf, dtype=np.float64)
            start, end = max(1, i - band), min(m, i + band)
            distances = np.linalg.norm(right[start - 1 : end] - left[i - 1], axis=1)
            for offset, j in enumerate(range(start, end + 1)):
                current[j] = distances[offset] + min(current[j - 1], previous[j], previous[j - 1])
            previous = current
        return float(previous[m] / max(1, n + m - 1))

    def rerank(
        self,
        queries: List[Repr],
        db: ReprStore,
        candidate_indices: np.ndarray,
    ) -> np.ndarray:
        scores = np.full(candidate_indices.shape, -np.inf, dtype=np.float32)
        for query_index, query in enumerate(queries):
            for column, db_index in enumerate(candidate_indices[query_index]):
                scores[query_index, column] = -self._dtw_distance(
                    query["feat263"], self._db_feature(db, int(db_index))
                )
        return scores


class FusionSimilarity:
    """쿼리별 score z-normalization 후 S0p와 구조 score를 결합하는 S6."""

    name = "S6"

    def __init__(self, secondary: Similarity, alpha: float = 0.5) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("fusion alpha must be in [0,1]")
        self.primary = ReferenceCosineSimilarity()
        self.secondary = secondary
        self.alpha = alpha
        self.requires = self.primary.requires.union(secondary.requires)
        self.params = {"alpha": alpha, "secondary": secondary.name}

    def prepare(self, store: ReprStore, device: torch.device) -> None:
        self.primary.prepare(store, device)
        self.secondary.prepare(store, device)

    @staticmethod
    def _zscore(scores: torch.Tensor) -> torch.Tensor:
        return (scores - scores.mean(dim=1, keepdim=True)) / (scores.std(dim=1, keepdim=True) + 1e-8)

    def score_reprs(self, queries: List[Repr], db: ReprStore, chunk: int = 4096) -> torch.Tensor:
        primary = self.primary.score_reprs(queries, db, chunk)
        secondary = self.secondary.score_reprs(queries, db, chunk)
        return self.alpha * self._zscore(primary) + (1.0 - self.alpha) * self._zscore(secondary)


def build_similarity(
    name: str,
    *,
    csls_k: int = 10,
    csls_sample_size: int = 4096,
    seed: int = 42,
    aggregation: str = "mean",
    tau: float = 0.1,
    keyframe_distance: str = "chamfer",
    alpha: float = 0.5,
    secondary: str = "S3-mean",
    dtw_top_n: int = 1000,
    dtw_band_ratio: float | None = None,
) -> Similarity:
    registry = {
        "cosine": CosineSimilarity,
        "euclidean_unit": EuclideanSimilarity,
        "centered_cosine": CenteredCosineSimilarity,
        "S0": LegacyCosineSimilarity,
        "S0p": ReferenceCosineSimilarity,
        "S1": FrameMeanCosineSimilarity,
        "S1-norm": FrameMeanCosineSimilarity,
        "S1-raw": RawFrameMeanCosineSimilarity,
    }
    if name == "sampled_csls":
        return SampledCSLSSimilarity(
            k=csls_k,
            sample_size=csls_sample_size,
            seed=seed,
        )
    if name.startswith("S3"):
        chosen = name.split("-", 1)[1] if "-" in name else aggregation
        method = JointTrajectorySimilarity(aggregation=chosen, tau=tau)
        method.name = f"S3-{chosen}"
        return method
    if name.startswith("S4"):
        suffix = name.split("-", 1)[1].lower() if "-" in name else keyframe_distance
        aliases = {"ch": "chamfer", "h": "hungarian", "dtw": "dtw"}
        chosen = aliases.get(suffix, suffix)
        method = KeyframeSimilarity(distance=chosen)
        method.name = f"S4-{suffix}"
        return method
    if name == "S2":
        return FeatureDTWReranker(top_n=dtw_top_n, band_ratio=dtw_band_ratio)
    if name == "S6":
        secondary_method = build_similarity(
            secondary,
            aggregation=aggregation,
            tau=tau,
            keyframe_distance=keyframe_distance,
        )
        if isinstance(secondary_method, FeatureDTWReranker):
            raise ValueError("S2 rerank scores cannot be used as full-DB S6 secondary")
        method = FusionSimilarity(secondary_method, alpha=alpha)
        method.name = f"S6-{secondary_method.name}"
        return method
    if name not in registry:
        raise ValueError(
            f"Unknown similarity '{name}'. Available: {sorted(registry)} + "
            "sampled_csls/S2/S3-*/S4-*/S6"
        )
    return registry[name]()
