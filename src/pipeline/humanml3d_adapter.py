"""Canonical HumanML3D preprocessing used by the VMR retrieval path.

The project contains a verified extraction of HumanML3D's ``process_file``
implementation under ``references/HumanML3D``.  This module gives production
scripts one narrow interface to that code and prevents SMPL axis-angle values
from being mistaken for Cartesian joint coordinates.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
REFERENCE_DIR = ROOT / "references" / "HumanML3D"


def validate_body_joints(joints: np.ndarray) -> np.ndarray:
    """Check shape and values for (time, HumanML3D joint, XYZ) coordinates."""
    array = np.asarray(joints)
    if array.ndim != 3 or array.shape[1:] != (22, 3):
        raise ValueError(
            "HumanML3D preprocessing requires Cartesian joints with shape "
            f"(T, 22, 3); received {array.shape}. SMPL axis-angle pose "
            "parameters must be converted with tools/smpl_fk.py first."
        )
    if array.shape[0] < 2:
        raise ValueError("At least two motion frames are required.")
    if not np.isfinite(array).all():
        raise ValueError("Joint sequence contains NaN or Inf values.")
    return array.astype(np.float32, copy=False)


def nearest_resample(
    joints: np.ndarray,
    original_fps: float,
    target_fps: float = 20.0,
) -> np.ndarray:
    """Change the frame rate using source-frame lookup, without interpolating poses."""
    joints = validate_body_joints(joints)
    if original_fps <= 0 or target_fps <= 0:
        raise ValueError("FPS values must be positive.")
    if np.isclose(original_fps, target_fps):
        return joints.copy()

    output_frames = max(2, int(round(joints.shape[0] * target_fps / original_fps)))
    source_indices = np.rint(
        np.arange(output_frames, dtype=np.float64) * original_fps / target_fps
    ).astype(np.int64)
    source_indices = np.clip(source_indices, 0, joints.shape[0] - 1)
    return joints[source_indices].copy()


def _load_reference_processor():
    if not REFERENCE_DIR.is_dir():
        raise FileNotFoundError(
            f"HumanML3D reference processor is missing: {REFERENCE_DIR}"
        )
    reference_path = str(REFERENCE_DIR)
    if reference_path not in sys.path:
        sys.path.insert(0, reference_path)
    import motion_processor  # type: ignore

    return motion_processor


def extract_tmr_features(
    joints: np.ndarray,
    original_fps: float,
    target_fps: float = 20.0,
    feet_threshold: float = 0.002,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (T-1, 263) features and (T, 22, 3) canonical Cartesian joints.

    T is measured after nearest-neighbour resampling (20 fps by default). The HumanML3D
    skeleton/canonicalization and 263-D construction, then official Mean/Std
    normalization.  The returned joints are suitable for visualization.
    """
    resampled = nearest_resample(joints, original_fps, target_fps)
    processor = _load_reference_processor()
    features, canonical_joints, _, _ = processor.process_file_normalized(
        resampled, feet_threshold
    )

    features = np.asarray(features, dtype=np.float32)
    canonical_joints = np.asarray(canonical_joints, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 263:
        raise RuntimeError(
            f"HumanML3D processor returned invalid feature shape {features.shape}."
        )
    if not np.isfinite(features).all():
        raise RuntimeError("HumanML3D features contain NaN or Inf values.")
    return features, canonical_joints
