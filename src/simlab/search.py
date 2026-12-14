"""실험 similarity를 단일 실제 query 검색에 적용하는 어댑터."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch

from .contracts import ReprStore
from .similarity import build_similarity


@torch.no_grad()
def search_query(
    store: ReprStore,
    query: np.ndarray,
    method_name: str,
    top_k: int,
    device: torch.device,
    *,
    csls_k: int = 10,
    csls_sample_size: int = 4096,
    seed: int = 42,
    normalize_cosine_score: bool = True,
) -> List[Tuple[str, float]]:
    """고정 gallery에 선택한 similarity를 적용해 Top-K를 반환한다."""
    method = build_similarity(
        method_name,
        csls_k=csls_k,
        csls_sample_size=csls_sample_size,
        seed=seed,
    )
    method.prepare(store, device)
    scores = method.score_batch(
        np.asarray(query, dtype=np.float32).reshape(1, -1),
        np.asarray([-1], dtype=np.int64),
    )[0]
    values, indices = torch.topk(scores, min(top_k, len(store)))
    values_np = values.detach().cpu().numpy()
    indices_np = indices.detach().cpu().numpy()

    if method_name == "cosine" and normalize_cosine_score:
        values_np = (values_np + 1.0) / 2.0

    return [
        (store.ids[int(index)], float(score))
        for index, score in zip(indices_np, values_np)
    ]
