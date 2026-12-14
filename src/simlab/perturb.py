"""결정론적 motion perturbation registry."""

from __future__ import annotations

import hashlib
from typing import Callable, Dict

import numpy as np

from .canonical import resample_sequence, validate_joints


TRANSFORM_GROUPS = {
    "rot_y_90": "sanity",
    "trans_xz": "sanity",
    "time_scale_0.9": "preserving",
    "time_scale_1.0": "preserving",
    "time_scale_1.1": "preserving",
    "noise_2cm": "preserving",
    "crop_5pct": "preserving",
    "warp_10pct": "preserving",
    "reverse": "altering",
    "shuffle": "altering",
    "crop_50pct": "altering",
}


def stable_seed(qid: str, transform: str) -> int:
    digest = hashlib.sha256(f"{qid}::{transform}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _rotate_y(joints: np.ndarray, degrees: float) -> np.ndarray:
    radians = np.deg2rad(degrees)
    cosine, sine = np.cos(radians), np.sin(radians)
    rotation = np.array(
        [[cosine, 0.0, sine], [0.0, 1.0, 0.0], [-sine, 0.0, cosine]],
        dtype=np.float32,
    )
    return joints @ rotation.T


def _time_scale(joints: np.ndarray, scale: float) -> np.ndarray:
    return resample_sequence(joints, max(2, int(round(len(joints) * scale))))


def _crop_ends(joints: np.ndarray, fraction_each: float) -> np.ndarray:
    count = int(round(len(joints) * fraction_each))
    if len(joints) - 2 * count < 2:
        raise ValueError("crop would leave fewer than two frames")
    return joints[count : len(joints) - count].copy()


def _warp(joints: np.ndarray, rng: np.random.RandomState, magnitude: float = 0.1) -> np.ndarray:
    length = len(joints)
    increments = rng.uniform(1.0 - magnitude, 1.0 + magnitude, size=length - 1)
    warped_time = np.concatenate([[0.0], np.cumsum(increments)])
    warped_time /= warped_time[-1]
    target_time = np.linspace(0.0, 1.0, length)
    flat = joints.reshape(length, -1)
    output = np.empty_like(flat)
    for column in range(flat.shape[1]):
        output[:, column] = np.interp(target_time, warped_time, flat[:, column])
    return output.reshape(joints.shape)


def apply_transform(joints: np.ndarray, transform: str, qid: str) -> np.ndarray:
    motion = validate_joints(joints)
    rng = np.random.RandomState(stable_seed(qid, transform))
    if transform == "rot_y_90":
        output = _rotate_y(motion, 90.0)
    elif transform == "trans_xz":
        output = motion + np.array([1.0, 0.0, 1.0], dtype=np.float32)
    elif transform == "time_scale_0.9":
        output = _time_scale(motion, 0.9)
    elif transform == "time_scale_1.0":
        output = motion.copy()
    elif transform == "time_scale_1.1":
        output = _time_scale(motion, 1.1)
    elif transform == "noise_2cm":
        output = motion + rng.normal(0.0, 0.02, size=motion.shape).astype(np.float32)
    elif transform == "crop_5pct":
        output = _crop_ends(motion, 0.05)
    elif transform == "warp_10pct":
        output = _warp(motion, rng, 0.1)
    elif transform == "reverse":
        output = motion[::-1].copy()
    elif transform == "shuffle":
        output = motion[rng.permutation(len(motion))].copy()
    elif transform == "crop_50pct":
        output = motion[: max(2, len(motion) // 2)].copy()
    else:
        raise KeyError(f"Unknown transform: {transform}")
    return validate_joints(output)


def group_of(transform: str) -> str:
    return TRANSFORM_GROUPS[transform]
