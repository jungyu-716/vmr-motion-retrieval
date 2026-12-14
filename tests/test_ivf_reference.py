from __future__ import annotations

import numpy as np
import torch

from src.event_retrieval.ivf_reference import (
    IVFConfig,
    SphericalIVFFlat,
    ann_motion_candidates,
    cascade_rank_scores,
    dtw_distance_numpy,
    tensor_dtw_distance,
)
from src.structured_similarity.selectors import (
    brute_force_keyframes,
    select_salient_keyframes,
    selection_cost,
    segment_error_table,
)


def test_salient_selector_matches_bruteforce_bottleneck() -> None:
    rng = np.random.default_rng(7)
    samples = rng.normal(size=(8, 6)).astype(np.float32)
    selected = select_salient_keyframes(samples, 4)
    oracle, oracle_cost = brute_force_keyframes(samples, 4)
    errors = segment_error_table(samples)
    assert np.isclose(selection_cost(errors, selected), oracle_cost)
    assert selected[0] == oracle[0] == 0
    assert selected[-1] == oracle[-1] == len(samples) - 1


def test_tensor_dtw_matches_reference_and_identity_is_zero() -> None:
    rng = np.random.default_rng(11)
    query = rng.normal(size=(12, 9)).astype(np.float32)
    candidates = np.stack([query, rng.normal(size=(12, 9)).astype(np.float32)])
    expected = np.asarray([dtw_distance_numpy(query, value, band=0.25) for value in candidates])
    actual = tensor_dtw_distance(
        torch.from_numpy(query), torch.from_numpy(candidates), band=0.25
    ).numpy()
    assert expected[0] < 1e-6
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_order_change_is_detected() -> None:
    sequence = np.eye(10, dtype=np.float32)
    identity = dtw_distance_numpy(sequence, sequence, band=0.2)
    reversed_score = dtw_distance_numpy(sequence, sequence[::-1].copy(), band=0.2)
    assert identity < 1e-7
    assert reversed_score > identity + 0.5


def test_ivf_is_deterministic_and_self_candidate_is_retained() -> None:
    rng = np.random.default_rng(13)
    gallery = rng.normal(size=(40, 4, 12)).astype(np.float32)
    config = IVFConfig(clusters=8, probes=4, iterations=5, token_hits=24, seed=99)
    one = SphericalIVFFlat(config).fit(gallery.reshape(-1, 12), device=torch.device("cpu"))
    two = SphericalIVFFlat(config).fit(gallery.reshape(-1, 12), device=torch.device("cpu"))
    np.testing.assert_allclose(one.centroids, two.centroids)
    result = ann_motion_candidates(gallery[7], gallery, one, count=10)
    assert 7 in result["candidates"]
    assert result["token_recall"] >= 0.8


def test_cascade_places_reranked_candidates_first() -> None:
    scores = cascade_rank_scores(
        np.asarray([0.9, 0.8, 0.7, 0.6]),
        np.asarray([2, 3]),
        np.asarray([0.4, 0.1]),
    )
    assert list(np.argsort(-scores)) == [3, 2, 0, 1]

