"""Tests for the active body-only VMR pipeline."""

from pathlib import Path

import numpy as np
import pytest

from src.modules.motion_encoder import MotionEncoder
from src.modules.pose_estimator import PoseEstimator
from src.pipeline.humanml3d_adapter import (
    extract_tmr_features,
    nearest_resample,
    validate_body_joints,
)
from src.pipeline.retrieval import MotionDatabase


ROOT = Path(__file__).resolve().parents[1]


def test_nearest_resample_contract():
    joints = np.zeros((60, 22, 3), dtype=np.float32)
    joints[:, :, 0] = np.arange(60)[:, None]
    result = nearest_resample(joints, original_fps=30, target_fps=20)
    assert result.shape == (40, 22, 3)
    assert np.all(np.isin(result[:, 0, 0], joints[:, 0, 0]))


def test_axis_angle_cannot_enter_joint_pipeline():
    with pytest.raises(ValueError, match="Cartesian joints"):
        validate_body_joints(np.zeros((60, 24, 3), dtype=np.float32))


def test_mock_encoder_shape_and_determinism():
    encoder = MotionEncoder(mock=True, latent_dim=256)
    features = np.random.RandomState(0).randn(50, 263).astype(np.float32)
    first = encoder.encode(features)
    second = encoder.encode(features)
    assert first.shape == (256,)
    np.testing.assert_array_equal(first, second)


def test_pose_estimator_output_is_not_mislabeled_as_joints():
    result = PoseEstimator(mock=True).estimate("dummy.mp4")
    assert result["smpl_params"].shape[1:] == (24, 3)
    assert "joints" not in result


def test_retrieval_self_identity():
    db = MotionDatabase()
    vectors = np.random.RandomState(1).randn(10, 256).astype(np.float32)
    for index, vector in enumerate(vectors):
        db.add(f"motion_{index:03d}", vector)
    result = db.search(vectors[3], top_k=1, normalize_score=False)
    assert result[0][0] == "motion_003"
    assert abs(result[0][1] - 1.0) < 1e-5


def test_reference_processor_end_to_end_with_mock_encoder():
    sample = ROOT / "assets/gallery/joints/000000.npy"
    if not sample.exists():
        pytest.skip("HumanML3D sample not available")
    features, canonical = extract_tmr_features(np.load(sample), original_fps=20)
    latent = MotionEncoder(mock=True, latent_dim=256).encode(features)
    assert features.shape[1] == 263
    assert canonical.shape[1:] == (22, 3)
    assert latent.shape == (256,)
