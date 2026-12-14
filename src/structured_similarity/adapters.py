"""Adapters that construct the common structured-item contract."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np

from .contracts import StructuredItem
from .selectors import select_salient_keyframes


_FACE_JOINTS = (2, 1, 17, 16)


def _validate_body_joints(joints: np.ndarray) -> np.ndarray:
    values = np.asarray(joints, dtype=np.float32)
    if values.ndim != 3 or values.shape[1:] != (22, 3):
        raise ValueError(f"joints must have shape (T,22,3); got {values.shape}")
    if len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("joints must contain at least two finite frames")
    return values


def _canonicalize_body_joints(joints: np.ndarray) -> np.ndarray:
    """Body-only floor, first-pelvis, and first-facing normalization."""

    output = _validate_body_joints(joints).copy()
    output[..., 1] -= float(output[..., 1].min())
    output[..., 0] -= float(output[0, 0, 0])
    output[..., 2] -= float(output[0, 0, 2])
    right_hip, left_hip, right_shoulder, left_shoulder = _FACE_JOINTS
    across = (
        output[0, right_hip] - output[0, left_hip]
        + output[0, right_shoulder] - output[0, left_shoulder]
    )
    across[1] = 0.0
    norm = float(np.linalg.norm(across))
    if norm < 1e-8:
        raise ValueError("cannot infer facing direction from a degenerate first frame")
    across /= norm
    forward = np.cross(np.asarray([0.0, 1.0, 0.0], dtype=np.float32), across)
    forward /= np.linalg.norm(forward) + 1e-8
    yaw = float(np.arctan2(forward[0], forward[2]))
    cosine, sine = np.cos(-yaw), np.sin(-yaw)
    rotation = np.asarray(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float32,
    )
    return (output @ rotation.T).astype(np.float32)


def _uniform_weights(count: int) -> np.ndarray:
    return np.full(count, 1.0 / count, dtype=np.float32)


def sequence_item(
    item_id: str,
    units: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    positions: np.ndarray | None = None,
    metadata: Dict[str, Any] | None = None,
) -> StructuredItem:
    """Create a modality-neutral ordered item from pre-encoded salient units.

    Unit selection and cross-modal encoding are intentionally outside this block.
    Relation channels are signed relative position and normalized unit distance.
    """

    values = np.asarray(units, dtype=np.float32)
    if values.ndim != 2 or len(values) < 2:
        raise ValueError("units must have shape (K,D) with K >= 2")
    count = len(values)
    if positions is None:
        position_values = np.linspace(0.0, 1.0, count, dtype=np.float32)[:, None]
    else:
        position_values = np.asarray(positions, dtype=np.float32)
        if position_values.ndim == 1:
            position_values = position_values[:, None]
    unit_scale = float(np.median(np.linalg.norm(values[:, None] - values[None, :], axis=-1)))
    unit_scale = max(unit_scale, 1e-6)
    signed_position = position_values[None, :, 0] - position_values[:, None, 0]
    unit_distance = np.linalg.norm(values[:, None] - values[None, :], axis=-1) / unit_scale
    relations = np.stack([signed_position, unit_distance], axis=-1)
    return StructuredItem(
        item_id=item_id,
        units=values,
        weights=_uniform_weights(count) if weights is None else weights,
        positions=position_values,
        relations=relations,
        metadata={} if metadata is None else dict(metadata),
    )


def motion_item(
    item_id: str,
    joints: np.ndarray,
    *,
    keyframe_count: int = 5,
    time_scale: float = 1.0,
    canonicalize: bool = True,
) -> StructuredItem:
    """Construct a body-only structured item using salient keyframe boundaries.

    This is an isolated research adapter. It does not modify the VMR pipeline or
    the existing ``src.simlab`` S4 representation.
    """

    motion = _validate_body_joints(joints)
    if canonicalize:
        motion = _canonicalize_body_joints(motion)
    indices = select_salient_keyframes(motion, keyframe_count, time_scale=time_scale)
    keyframes = motion[indices]
    count = len(indices)
    positions = (indices / max(len(motion) - 1, 1)).astype(np.float32)[:, None]

    pose_scale = float(np.median(np.linalg.norm(keyframes[:, 1:] - keyframes[:, :1], axis=-1)))
    pose_scale = max(pose_scale, 1e-6)
    units = (keyframes / pose_scale).reshape(count, -1).astype(np.float32)
    relations = np.zeros((count, count, 4), dtype=np.float32)
    for left in range(count):
        for right in range(count):
            start, end = sorted((int(indices[left]), int(indices[right])))
            signed_time = float(indices[right] - indices[left]) / max(len(motion) - 1, 1)
            endpoint = float(np.sqrt(np.mean((motion[end] - motion[start]) ** 2)) / pose_scale)
            if end == start:
                path_length = 0.0
                residual = 0.0
            else:
                steps = np.sqrt(np.mean(np.diff(motion[start : end + 1], axis=0) ** 2, axis=(1, 2)))
                path_length = float(steps.sum() / pose_scale)
                alpha = np.linspace(0.0, 1.0, end - start + 1, dtype=np.float32)[:, None, None]
                interpolation = (1.0 - alpha) * motion[start] + alpha * motion[end]
                residual = float(
                    np.sqrt(np.mean((motion[start : end + 1] - interpolation) ** 2)) / pose_scale
                )
            relations[left, right] = (signed_time, endpoint, path_length, residual)

    return StructuredItem(
        item_id=item_id,
        units=units,
        weights=_uniform_weights(count),
        positions=positions,
        relations=relations,
        metadata={
            "modality": "motion",
            "keyframe_indices": indices.tolist(),
            "selector": "perpendicular_inf_dp",
            "time_scale": time_scale,
            "canonicalized": canonicalize,
            "body_joints": 22,
        },
    )
