"""검색 순위 지표와 baseline 대비 paired 통계."""

from __future__ import annotations

from typing import Dict, Iterable

import numpy as np
from scipy.stats import wilcoxon


def summarize_ranks(ranks: np.ndarray, k_values: Iterable[int] = (1, 5, 10)) -> Dict:
    ranks = np.asarray(ranks, dtype=np.int64)
    if ranks.ndim != 1 or ranks.size == 0:
        raise ValueError("A non-empty 1D rank array is required.")
    reciprocal = 1.0 / ranks.astype(np.float64)
    result = {
        "num_queries": int(ranks.size),
        "MRR": float(reciprocal.mean()),
        "MedR": float(np.median(ranks)),
        "MeanR": float(ranks.mean()),
    }
    for k in k_values:
        result[f"R@{k}"] = float(np.mean(ranks <= k))
    return result


def paired_comparison(
    baseline_ranks: np.ndarray,
    candidate_ranks: np.ndarray,
    seed: int = 42,
    bootstrap_samples: int = 2000,
) -> Dict:
    baseline = np.asarray(baseline_ranks, dtype=np.int64)
    candidate = np.asarray(candidate_ranks, dtype=np.int64)
    if baseline.shape != candidate.shape or baseline.ndim != 1:
        raise ValueError("Paired rank arrays must have the same 1D shape.")

    delta = 1.0 / candidate.astype(np.float64) - 1.0 / baseline.astype(np.float64)
    rng = np.random.RandomState(seed)
    bootstrap = np.empty(bootstrap_samples, dtype=np.float64)
    for index in range(bootstrap_samples):
        sampled = rng.randint(0, delta.size, size=delta.size)
        bootstrap[index] = delta[sampled].mean()

    nonzero = delta[delta != 0]
    if nonzero.size:
        statistic, p_value = wilcoxon(nonzero, alternative="two-sided")
        statistic = float(statistic)
        p_value = float(p_value)
    else:
        statistic, p_value = 0.0, 1.0

    return {
        "delta_MRR": float(delta.mean()),
        "delta_MRR_bootstrap_95ci": [
            float(np.percentile(bootstrap, 2.5)),
            float(np.percentile(bootstrap, 97.5)),
        ],
        "wins": int(np.sum(candidate < baseline)),
        "ties": int(np.sum(candidate == baseline)),
        "losses": int(np.sum(candidate > baseline)),
        "same_rank_fraction": float(np.mean(candidate == baseline)),
        "wilcoxon_statistic": statistic,
        "wilcoxon_p_two_sided": p_value,
        "exploratory_test": True,
    }


def hubness_summary(top_k_indices: np.ndarray, gallery_size: int) -> Dict:
    occurrences = np.bincount(top_k_indices.reshape(-1), minlength=gallery_size).astype(np.float64)
    mean = occurrences.mean()
    std = occurrences.std()
    skew = float(np.mean(((occurrences - mean) / (std + 1e-12)) ** 3))
    return {
        "top10_occurrence_skew": skew,
        "top10_occurrence_max": int(occurrences.max()),
        "top10_zero_fraction": float(np.mean(occurrences == 0)),
    }
