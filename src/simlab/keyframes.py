"""Salient-pose keyframe representation."""

from __future__ import annotations

import numpy as np

from src.pipeline.salient_poses import select_salient_poses

from .canonical import canonicalize_joints, validate_joints


def build_keyframes(
    joints: np.ndarray,
    *,
    k: int = 5,
    canonicalize_before_selection: bool = False,
    canonicalize_after_selection: bool = True,
) -> np.ndarray:
    motion = validate_joints(joints)
    selection_motion = canonicalize_joints(motion) if canonicalize_before_selection else motion
    if len(selection_motion) < max(k, 4 * k):
        raise ValueError(f"keyframe extraction requires T >= 4K; got T={len(motion)}, K={k}")
    indices = select_salient_poses(selection_motion, k, use_dp=True)
    keyframes = selection_motion[indices]
    if canonicalize_after_selection and not canonicalize_before_selection:
        keyframes = canonicalize_joints(keyframes)
    return keyframes.astype(np.float32)
