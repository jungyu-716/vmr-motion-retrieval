from __future__ import annotations

import numpy as np
import torch

from src.event_retrieval.ivf_reference import (
    dtw_distance_numpy,
    raw_joint_frame_tokens,
    raw_joint_sequence,
    row_unit,
)
from src.pipeline.ann_tensor_dtw import _frame_tokens, _pose_compatibility, _sequence, _tensor_dtw
from src.simlab.canonical import canonicalize_joints, resample_sequence
from tools.demo_u6 import temporal_example


def _motion(seed: int, length: int = 31) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(22, 3)).astype(np.float32)
    base[1, 0] -= 1.0
    base[2, 0] += 1.0
    base[16, 0] -= 1.0
    base[17, 0] += 1.0
    return base[None] + np.cumsum(rng.normal(scale=0.02, size=(length, 22, 3)), axis=0).astype(np.float32)


def test_final_representation_matches_frozen_experiment() -> None:
    canonical = canonicalize_joints(_motion(3))
    expected_tokens = raw_joint_frame_tokens(canonical, np.linspace(0, 1, 6, dtype=np.float32))
    expected_sequence = row_unit(resample_sequence(raw_joint_sequence(canonical), 64))
    np.testing.assert_allclose(_frame_tokens(canonical), expected_tokens, atol=1e-7, rtol=1e-7)
    np.testing.assert_allclose(_sequence(canonical), expected_sequence, atol=1e-7, rtol=1e-7)


def test_final_tensor_dtw_matches_frozen_reference() -> None:
    one = canonicalize_joints(_motion(5))
    two = canonicalize_joints(_motion(7))
    query = _sequence(one)
    candidates = np.stack([query, _sequence(two)])
    actual = _tensor_dtw(torch.from_numpy(query), torch.from_numpy(candidates)).numpy()
    expected = np.asarray([dtw_distance_numpy(query, candidate, band=0.15) for candidate in candidates])
    np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-6)
    assert actual[0] < 1e-6


def test_temporal_demo_disambiguates_reversed_pose_order() -> None:
    motion_ids, gallery, query = temporal_example()
    assert motion_ids[:2] == ["arm_lift", "arm_lower"]
    canonical_query = canonicalize_joints(query)
    canonical_pair = [canonicalize_joints(joints) for joints in gallery[:2]]
    coarse_scores = _pose_compatibility(
        _frame_tokens(canonical_query), np.stack([_frame_tokens(joints) for joints in canonical_pair]),
    )
    np.testing.assert_allclose(coarse_scores[0], coarse_scores[1], atol=1e-7, rtol=0)
    distances = _tensor_dtw(
        torch.from_numpy(_sequence(canonical_query)),
        torch.from_numpy(np.stack([_sequence(joints) for joints in canonical_pair])),
    )
    assert distances[0] < distances[1]

