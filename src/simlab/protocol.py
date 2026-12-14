"""Mirror-pair probe 생성과 고정 표현 기반 유사도 평가."""

from __future__ import annotations

import time
from typing import Callable, Dict, Iterable, List

import numpy as np
import torch

from .contracts import Probe, Repr, ReprStore
from .metrics import hubness_summary, paired_comparison, summarize_ranks
from .similarity import Similarity


def build_mirror_probes(
    store: ReprStore,
    max_queries: int | None = None,
    seed: int = 42,
    bidirectional: bool = False,
) -> List[Probe]:
    """원본 X를 query, MX를 positive로 하는 deterministic probe를 만든다."""
    pairs = []
    for motion_id in store.ids:
        if motion_id.startswith("M"):
            continue
        mirror_id = f"M{motion_id}"
        if mirror_id in store:
            pairs.append((motion_id, mirror_id))

    if max_queries is not None and max_queries > 0 and len(pairs) > max_queries:
        rng = np.random.RandomState(seed)
        selected = np.sort(rng.choice(len(pairs), size=max_queries, replace=False))
        pairs = [pairs[index] for index in selected]

    probes: List[Probe] = []
    for original_id, mirror_id in pairs:
        original = store.index_of(original_id)
        mirror = store.index_of(mirror_id)
        probes.append(
            Probe(
                qid=original_id,
                query_index=original,
                positives={mirror},
                exclude={original},
                group="mirror",
            )
        )
        if bidirectional:
            probes.append(
                Probe(
                    qid=mirror_id,
                    query_index=mirror,
                    positives={original},
                    exclude={mirror},
                    group="mirror_reverse",
                )
            )
    if not probes:
        raise ValueError("No original/mirror pairs were found in the representation store.")
    return probes


def build_perturb_probes(
    store: ReprStore,
    motion_ids: List[str],
    transforms: List[str],
    repr_builder: Callable[[str, str], Repr],
) -> List[Probe]:
    """외부에서 생성한 변형 query representation과 원본/미러 positive를 묶는다."""
    from .perturb import group_of

    probes = []
    for motion_id in motion_ids:
        if motion_id not in store or motion_id.startswith("M"):
            continue
        positives = {store.index_of(motion_id)}
        mirror_id = f"M{motion_id}"
        if mirror_id in store:
            positives.add(store.index_of(mirror_id))
        for transform in transforms:
            probes.append(
                Probe(
                    qid=f"{motion_id}:{transform}",
                    query_index=-1,
                    repr=repr_builder(motion_id, transform),
                    positives=positives,
                    exclude=set(),
                    group=group_of(transform),
                    transform=transform,
                )
            )
    if not probes:
        raise ValueError("No perturb probes were generated.")
    return probes


@torch.no_grad()
def evaluate_similarity(
    similarity: Similarity,
    store: ReprStore,
    probes: List[Probe],
    device: torch.device,
    batch_size: int = 256,
    score_chunk: int = 4096,
    k_values: Iterable[int] = (1, 5, 10),
) -> Dict:
    missing = {key for key in similarity.requires if not store.has(key)}
    if missing:
        raise KeyError(f"{similarity.name} requires missing representations: {sorted(missing)}")

    prepare_start = time.perf_counter()
    similarity.prepare(store, device)
    prepare_seconds = time.perf_counter() - prepare_start

    ranks = np.empty(len(probes), dtype=np.int64)
    top10_parts = []
    score_start = time.perf_counter()
    for start in range(0, len(probes), batch_size):
        batch = probes[start : start + batch_size]
        queries = [
            probe.repr if probe.repr is not None else store.repr_at(probe.query_index)
            for probe in batch
        ]
        scores = similarity.score_reprs(queries, store, chunk=score_chunk)

        for row, probe in enumerate(batch):
            for excluded in probe.exclude:
                scores[row, excluded] = float("-inf")
            positive_indices = torch.as_tensor(
                sorted(probe.positives), dtype=torch.long, device=device
            )
            positive_score = scores[row, positive_indices].max()
            ranks[start + row] = int((scores[row] > positive_score).sum().item()) + 1

        top10_parts.append(torch.topk(scores, min(10, len(store)), dim=1).indices.cpu().numpy())

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    score_seconds = time.perf_counter() - score_start
    top10 = np.concatenate(top10_parts, axis=0)

    return {
        "name": similarity.name,
        "metrics": summarize_ranks(ranks, k_values),
        "hubness": hubness_summary(top10, len(store)),
        "timing_seconds": {
            "prepare": prepare_seconds,
            "score_and_rank": score_seconds,
            "total": prepare_seconds + score_seconds,
        },
        "ranks": ranks.tolist(),
        "probe_ids": [probe.qid for probe in probes],
        "groups": [probe.group for probe in probes],
        "transforms": [probe.transform for probe in probes],
    }


@torch.no_grad()
def evaluate_dtw_reranker(
    reranker,
    store: ReprStore,
    probes: List[Probe],
    device: torch.device,
    batch_size: int = 16,
    k_values: Iterable[int] = (1, 5, 10),
) -> Dict:
    """S0p Top-N 후보 안에서만 S2를 평가하고 candidate recall ceiling을 기록한다."""
    missing = {key for key in reranker.requires if not store.has(key)}
    if missing:
        raise KeyError(f"S2 requires missing representations: {sorted(missing)}")
    from .similarity import ReferenceCosineSimilarity

    baseline = ReferenceCosineSimilarity()
    baseline.prepare(store, device)
    reranker.prepare(store, device)
    ranks = np.full(len(probes), len(store) + 1, dtype=np.int64)
    candidate_hits = 0
    start_time = time.perf_counter()
    for start in range(0, len(probes), batch_size):
        batch = probes[start : start + batch_size]
        queries = [probe.repr if probe.repr is not None else store.repr_at(probe.query_index) for probe in batch]
        baseline_scores = baseline.score_reprs(queries, store)
        for row, probe in enumerate(batch):
            for excluded in probe.exclude:
                baseline_scores[row, excluded] = float("-inf")
        candidate_indices = torch.topk(
            baseline_scores, min(reranker.top_n, len(store)), dim=1
        ).indices.cpu().numpy()
        rerank_scores = reranker.rerank(queries, store, candidate_indices)
        order = np.argsort(-rerank_scores, axis=1)
        for row, probe in enumerate(batch):
            candidates = candidate_indices[row]
            positive_columns = [
                column for column, db_index in enumerate(candidates) if int(db_index) in probe.positives
            ]
            if positive_columns:
                candidate_hits += 1
                ordered_columns = order[row].tolist()
                ranks[start + row] = min(ordered_columns.index(column) + 1 for column in positive_columns)
    elapsed = time.perf_counter() - start_time
    return {
        "name": reranker.name,
        "metrics": summarize_ranks(ranks, k_values),
        "candidate_recall": candidate_hits / len(probes),
        "candidate_top_n": reranker.top_n,
        "recall_ceiling_note": "R@K is bounded by S0p candidate recall at Top-N",
        "timing_seconds": {"total": elapsed},
        "ranks": ranks.tolist(),
        "probe_ids": [probe.qid for probe in probes],
        "groups": [probe.group for probe in probes],
        "transforms": [probe.transform for probe in probes],
    }


def summarize_groups(result: Dict, k_values: Iterable[int] = (1, 5, 10)) -> Dict:
    ranks = np.asarray(result["ranks"], dtype=np.int64)
    groups = np.asarray(result["groups"])
    transforms = np.asarray(result["transforms"])
    return {
        "by_group": {
            group: summarize_ranks(ranks[groups == group], k_values)
            for group in sorted(set(groups.tolist()))
        },
        "by_transform": {
            transform: summarize_ranks(ranks[transforms == transform], k_values)
            for transform in sorted(set(transforms.tolist()))
        },
    }


def compare_methods(method_results: Dict[str, Dict], baseline: str, seed: int) -> Dict:
    if baseline not in method_results:
        raise KeyError(f"Baseline '{baseline}' is missing.")
    baseline_ranks = np.asarray(method_results[baseline]["ranks"], dtype=np.int64)
    comparisons = {}
    for name, result in method_results.items():
        if name == baseline:
            continue
        comparisons[name] = paired_comparison(
            baseline_ranks,
            np.asarray(result["ranks"], dtype=np.int64),
            seed=seed,
        )
    return comparisons
