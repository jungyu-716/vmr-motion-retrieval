from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.humanml3d_adapter import (  # noqa: E402
    extract_tmr_features,
    nearest_resample,
    validate_body_joints,
)


class HumanML3DAdapterTest(unittest.TestCase):
    def test_axis_angle_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Cartesian joints"):
            validate_body_joints(np.zeros((30, 24, 3), dtype=np.float32))

    def test_nearest_resample_uses_source_frames(self):
        joints = np.zeros((6, 22, 3), dtype=np.float32)
        joints[:, :, 0] = np.arange(6)[:, None]
        result = nearest_resample(joints, original_fps=30, target_fps=20)
        np.testing.assert_array_equal(result[:, 0, 0], np.array([0, 2, 3, 4]))

    def test_reference_processor_returns_normalized_263d(self):
        sample = ROOT / "assets/gallery/joints/000000.npy"
        if not sample.exists():
            self.skipTest(f"HumanML3D sample is unavailable: {sample}")
        joints = np.load(sample)
        features, canonical = extract_tmr_features(joints, original_fps=20)
        self.assertEqual(features.ndim, 2)
        self.assertEqual(features.shape[1], 263)
        self.assertEqual(canonical.shape[1:], (22, 3))
        self.assertTrue(np.isfinite(features).all())


if __name__ == "__main__":
    unittest.main()
