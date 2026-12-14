"""관절 좌표 canonicalization과 고정 길이 궤적 표현."""

from __future__ import annotations

import numpy as np


FACE_JOINTS = (2, 1, 17, 16)  # right hip, left hip, right shoulder, left shoulder


def validate_joints(joints: np.ndarray) -> np.ndarray:
    array = np.asarray(joints, dtype=np.float32)
    if array.ndim != 3 or array.shape[1:] != (22, 3):
        raise ValueError(f"joints must have shape (T,22,3); received {array.shape}")
    if array.shape[0] < 2 or not np.isfinite(array).all():
        raise ValueError("joints must contain at least two finite frames")
    return array


def canonicalize_joints(
    joints: np.ndarray,
    *,
    floor_align: bool = True,
    pelvis_center: bool = True,
    facing_align: bool = True,
) -> np.ndarray:
    """Y-up 관절 배열에서 바닥, 첫 pelvis XZ, 첫 자세 +Z 방향을 정렬한다.

    첫 프레임의 좌우 hip/shoulder 축으로 yaw를 추정한다. 프레임별
    pelvis 상대 좌표는 U6가 정렬 이후에 계산한다.
    """
    output = validate_joints(joints).copy()
    if floor_align:
        output[..., 1] -= float(output[..., 1].min())
    if pelvis_center:
        output[..., 0] -= float(output[0, 0, 0])
        output[..., 2] -= float(output[0, 0, 2])
    if facing_align:
        right_hip, left_hip, right_shoulder, left_shoulder = FACE_JOINTS
        across = (
            output[0, right_hip] - output[0, left_hip]
            + output[0, right_shoulder] - output[0, left_shoulder]
        )
        across[1] = 0.0
        norm = float(np.linalg.norm(across))
        if norm < 1e-8:
            raise ValueError("Cannot infer facing direction from a degenerate first frame")
        across /= norm
        forward = np.cross(np.array([0.0, 1.0, 0.0], dtype=np.float32), across)
        forward /= np.linalg.norm(forward) + 1e-8
        yaw = float(np.arctan2(forward[0], forward[2]))
        cosine, sine = np.cos(-yaw), np.sin(-yaw)
        rotation = np.array(
            [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
            dtype=np.float32,
        )
        output = output @ rotation.T
    return output.astype(np.float32)


def resample_sequence(sequence: np.ndarray, length: int) -> np.ndarray:
    """시간축을 고정 길이로 선형 보간한다."""
    array = np.asarray(sequence, dtype=np.float32)
    if array.ndim < 1 or array.shape[0] < 2 or length < 2:
        raise ValueError("sequence length and target length must be at least two")
    if array.shape[0] == length:
        return array.copy()
    old_time = np.linspace(0.0, 1.0, array.shape[0], dtype=np.float64)
    new_time = np.linspace(0.0, 1.0, length, dtype=np.float64)
    flat = array.reshape(array.shape[0], -1)
    result = np.empty((length, flat.shape[1]), dtype=np.float32)
    for column in range(flat.shape[1]):
        result[:, column] = np.interp(new_time, old_time, flat[:, column])
    return result.reshape((length,) + array.shape[1:])


def joint_trajectory_vectors(
    joints: np.ndarray,
    *,
    length: int = 32,
    channels: str = "pos+vel",
    canonicalize: bool = True,
) -> np.ndarray:
    """pelvis를 제외한 21개 관절을 관절별 L2-normalized 벡터로 만든다."""
    motion = canonicalize_joints(joints) if canonicalize else validate_joints(joints)
    positions = resample_sequence(motion, length)[:, 1:, :]  # (L,21,3)
    position_vectors = positions.transpose(1, 0, 2).reshape(21, length * 3)
    if channels == "pos":
        vectors = position_vectors
    elif channels == "pos+vel":
        velocity = np.gradient(motion, axis=0)
        velocity = resample_sequence(velocity, length)[:, 1:, :]
        velocity_vectors = velocity.transpose(1, 0, 2).reshape(21, length * 3)
        vectors = np.concatenate([position_vectors, velocity_vectors], axis=1)
    else:
        raise ValueError("channels must be 'pos' or 'pos+vel'")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return (vectors / (norms + 1e-8)).astype(np.float32)
