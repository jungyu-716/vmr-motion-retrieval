"""HumanML3D/TMR 및 구조 표현 생성."""

from __future__ import annotations

from typing import Any

import numpy as np

from src.pipeline.humanml3d_adapter import extract_tmr_features

from .canonical import canonicalize_joints, joint_trajectory_vectors
from .contracts import Repr
from .keyframes import build_keyframes


def normalize_author_features(
    features: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2 or features.shape[1] != 263:
        raise ValueError(f"features must be (T,263); received {features.shape}")
    return ((features - mean) / (std + 1e-8)).astype(np.float32)


def frame_mean_feature(features: np.ndarray) -> np.ndarray:
    vector = np.asarray(features, dtype=np.float32).mean(axis=0)
    norm = float(np.linalg.norm(vector))
    return (vector / (norm + 1e-8)).astype(np.float32)


def build_query_repr(
    joints: np.ndarray,
    *,
    fps: float = 20.0,
    encoder: Any | None = None,
    trajectory_length: int = 32,
    trajectory_channels: str = "pos+vel",
    keyframe_k: int | None = None,
    keyframe_canonicalize_before: bool = False,
) -> Repr:
    features, canonical = extract_tmr_features(joints, original_fps=fps)
    result: Repr = {
        "joints": canonical.astype(np.float32),
        "feat263": features.astype(np.float32),
        "feat263_mean": frame_mean_feature(features),
        "joints_vec": joint_trajectory_vectors(
            joints,
            length=trajectory_length,
            channels=trajectory_channels,
            canonicalize=True,
        ),
    }
    if encoder is not None:
        result["z"] = np.asarray(encoder.encode(features), dtype=np.float32)
    if keyframe_k is not None:
        result["keyframes"] = build_keyframes(
            joints,
            k=keyframe_k,
            canonicalize_before_selection=keyframe_canonicalize_before,
            canonicalize_after_selection=not keyframe_canonicalize_before,
        )
    return result
