"""Salient-pose selection objectives kept separate from retrieval similarity."""

from __future__ import annotations

import itertools
from typing import Iterable

import numpy as np


def _as_curve(samples: np.ndarray, time_scale: float) -> np.ndarray:
    values = np.asarray(samples, dtype=np.float64)
    if values.ndim < 2 or len(values) < 2:
        raise ValueError("samples must have shape (T,...) with T >= 2")
    if not np.isfinite(values).all() or time_scale <= 0.0:
        raise ValueError("samples must be finite and time_scale must be positive")
    time = np.arange(len(values), dtype=np.float64)[:, None] * time_scale
    return np.concatenate([time, values.reshape(len(values), -1)], axis=1)


def segment_error_table(samples: np.ndarray, *, time_scale: float = 1.0) -> np.ndarray:
    """Maximum perpendicular error for every piecewise-linear curve segment.

    This implements the objective stated in Roberts et al.: frames are points in
    a time-plus-pose space, approximation is a line through endpoint frames, and
    frame errors are aggregated with the infinity norm.
    """

    curve = _as_curve(samples, time_scale)
    frames = len(curve)
    errors = np.zeros((frames, frames), dtype=np.float64)
    for start in range(frames):
        for end in range(start + 2, frames):
            direction = curve[end] - curve[start]
            denominator = float(direction @ direction)
            interior = curve[start + 1 : end] - curve[start]
            alpha = (interior @ direction) / max(denominator, 1e-12)
            projection = curve[start] + alpha[:, None] * direction
            distance = np.linalg.norm(curve[start + 1 : end] - projection, axis=1)
            errors[start, end] = float(distance.max(initial=0.0))
    return errors


def selection_cost(errors: np.ndarray, indices: Iterable[int]) -> float:
    """Bottleneck reconstruction error of an endpoint-inclusive path."""

    selected = list(indices)
    return float(max((errors[left, right] for left, right in zip(selected, selected[1:])), default=0.0))


def select_salient_keyframes(
    samples: np.ndarray,
    count: int,
    *,
    time_scale: float = 1.0,
) -> np.ndarray:
    """Select keyframes that minimize the worst segment reconstruction error.

    ``segment_error_table`` already uses an infinity-norm frame aggregate.  The
    dynamic program therefore uses the matching bottleneck (``max``) path
    objective.  Adding segment maxima would optimize a different objective and
    can change the selected poses as sequence length changes.
    """

    frames = len(samples)
    if count < 2 or count > frames:
        raise ValueError(f"count must be in [2,{frames}]; got {count}")
    if count == frames:
        return np.arange(frames, dtype=np.int64)

    errors = segment_error_table(samples, time_scale=time_scale)
    costs = np.full((count + 1, frames), np.inf, dtype=np.float64)
    back = np.full((count + 1, frames), -1, dtype=np.int64)
    costs[1, 0] = 0.0

    for used in range(2, count + 1):
        for end in range(used - 1, frames):
            previous = np.arange(used - 2, end, dtype=np.int64)
            candidate_costs = np.maximum(costs[used - 1, previous], errors[previous, end])
            best_offset = int(np.argmin(candidate_costs))
            costs[used, end] = float(candidate_costs[best_offset])
            back[used, end] = int(previous[best_offset])

    selected = [frames - 1]
    end = frames - 1
    for used in range(count, 1, -1):
        end = int(back[used, end])
        if end < 0:
            raise RuntimeError("keyframe dynamic program produced no valid predecessor")
        selected.append(end)
    selected.reverse()
    return np.asarray(selected, dtype=np.int64)


def brute_force_keyframes(
    samples: np.ndarray,
    count: int,
    *,
    time_scale: float = 1.0,
) -> tuple[np.ndarray, float]:
    """Small-sequence oracle used only to validate the dynamic program."""

    frames = len(samples)
    if count < 2 or count > frames:
        raise ValueError(f"count must be in [2,{frames}]; got {count}")
    errors = segment_error_table(samples, time_scale=time_scale)
    best_indices: tuple[int, ...] | None = None
    best_cost = np.inf
    for interior in itertools.combinations(range(1, frames - 1), count - 2):
        indices = (0, *interior, frames - 1)
        cost = selection_cost(errors, indices)
        if cost < best_cost:
            best_indices, best_cost = indices, cost
    if best_indices is None:
        best_indices = tuple(range(frames))
        best_cost = 0.0
    return np.asarray(best_indices, dtype=np.int64), float(best_cost)
