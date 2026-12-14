"""Root/dynamics-preserving Salient-key reranker for isolated evaluation.

Only 22-joint motion is used.  The block keeps pose, local velocity,
acceleration, root height/vertical speed, feet height and bilateral leg speed
as separately normalized components so dynamics are not diluted by pose size.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.event_retrieval.selected_keys import bottleneck_tables, segment_errors
from src.simlab.canonical import canonicalize_joints, resample_sequence


LEG_LEFT = (1, 4, 7, 10)
LEG_RIGHT = (2, 5, 8, 11)


@dataclass(frozen=True)
class MatchConfig:
    name: str
    pose: float
    velocity_direction: float
    velocity_magnitude: float
    acceleration_direction: float
    acceleration_magnitude: float
    root_height: float
    root_vertical_velocity: float
    foot_height: float
    leg_speed: float
    phase: float
    bottleneck_weight: float


CONFIGS = (
    MatchConfig("pose_dynamic_light", .60, .10, .05, .05, .03, .05, .03, .04, .03, .02, 0.0),
    MatchConfig("pose_dynamic_balanced", .42, .14, .08, .08, .05, .07, .05, .05, .04, .02, 0.0),
    MatchConfig("event_balanced", .30, .16, .10, .10, .07, .08, .06, .06, .05, .02, 0.0),
    MatchConfig("event_root_strong", .25, .14, .08, .08, .06, .14, .10, .08, .05, .02, 0.0),
    MatchConfig("event_balanced_b25", .30, .16, .10, .10, .07, .08, .06, .06, .05, .02, .25),
    MatchConfig("event_balanced_b50", .30, .16, .10, .10, .07, .08, .06, .06, .05, .02, .50),
)


def unit(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float32)
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), 1e-8)


def _smooth(values: np.ndarray) -> np.ndarray:
    padded = np.pad(values, ((2, 2),) + ((0, 0),) * (values.ndim - 1), mode="edge")
    return sum(weight * padded[index:index + len(values)] for index, weight in enumerate((1, 2, 3, 2, 1))) / 9


def motion_components(joints: np.ndarray, length: int = 64, fps: float = 20.0) -> dict[str, np.ndarray]:
    motion = canonicalize_joints(joints)
    root = motion[:, 0]
    relative = motion - root[:, None]
    scale = float(np.median(np.linalg.norm(relative[:, 1:], axis=-1)))
    if not np.isfinite(scale) or scale <= 1e-8:
        raise ValueError("Degenerate body scale")
    relative = _smooth(relative / scale)
    velocity = np.gradient(relative, axis=0).astype(np.float32) * fps
    acceleration = np.gradient(velocity, axis=0).astype(np.float32) * fps
    root_scaled = root / scale
    root_velocity = np.gradient(root_scaled, axis=0).astype(np.float32) * fps

    pose = resample_sequence(relative, length).reshape(length, -1)
    velocity = resample_sequence(velocity, length).reshape(length, -1)
    acceleration = resample_sequence(acceleration, length).reshape(length, -1)
    root_scaled = resample_sequence(root_scaled, length)
    root_velocity = resample_sequence(root_velocity, length)
    feet = resample_sequence(motion[:, (10, 11), 1:2] / scale, length).reshape(length, 2)

    velocity_joints = velocity.reshape(length, 22, 3)
    left = np.linalg.norm(velocity_joints[:, LEG_LEFT], axis=-1).mean(1)
    right = np.linalg.norm(velocity_joints[:, LEG_RIGHT], axis=-1).mean(1)
    leg_speed = np.sort(np.stack([left, right], axis=1), axis=1)[:, ::-1]
    velocity_magnitude = np.linalg.norm(velocity, axis=1)
    acceleration_magnitude = np.linalg.norm(acceleration, axis=1)
    phase = np.linspace(0, 1, length, dtype=np.float32)

    components = {
        "pose": unit(pose),
        "velocity_direction": unit(velocity),
        "velocity_magnitude": np.tanh(velocity_magnitude / 6).astype(np.float32),
        "acceleration_direction": unit(acceleration),
        "acceleration_magnitude": np.tanh(acceleration_magnitude / 80).astype(np.float32),
        "root_height": np.clip(root_scaled[:, 1], 0, 2).astype(np.float32),
        "root_vertical_velocity": np.tanh(root_velocity[:, 1] / 3).astype(np.float32),
        "foot_height": np.clip(np.sort(feet, axis=1), 0, 1.5).astype(np.float32),
        "leg_speed": np.tanh(leg_speed / 4).astype(np.float32),
        "phase": phase,
    }
    if not all(np.isfinite(value).all() for value in components.values()):
        raise RuntimeError("Nonfinite motion component")
    return components


def selection_curve(components: dict[str, np.ndarray]) -> np.ndarray:
    speed_activity = components["velocity_magnitude"][:, None]
    acceleration_activity = components["acceleration_magnitude"][:, None]
    dynamics = np.column_stack([
        components["root_height"],
        components["root_vertical_velocity"],
        components["foot_height"],
        components["leg_speed"],
        components["velocity_magnitude"],
        components["acceleration_magnitude"],
    ])
    return np.concatenate([
        .25 * components["phase"][:, None],
        .55 * components["pose"],
        .45 * components["velocity_direction"] * speed_activity,
        .25 * components["acceleration_direction"] * acceleration_activity,
        .75 * dynamics,
    ], axis=1).astype(np.float32)


def select_adaptive(curves: np.ndarray, minimum: int = 6, maximum: int = 24,
                    residual_fraction: float = .20, device: str = "cuda") -> tuple[list[np.ndarray], dict]:
    values = np.asarray(curves, dtype=np.float32)
    if values.ndim != 3 or values.shape[1] != 64 or values.shape[2] < 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite (B,64,D) curves")
    errors = segment_errors(torch.as_tensor(values, device=device))
    costs, backs = bottleneck_tables(errors, maximum)
    terminal = costs[:, :, -1].cpu().numpy()
    back = backs.cpu().numpy()
    target = terminal[:, 2] * residual_fraction
    counts = np.full(len(values), maximum, dtype=np.int64)
    for row in range(len(values)):
        eligible = np.flatnonzero(terminal[row, minimum:maximum + 1] <= target[row] + 1e-6)
        if len(eligible):
            counts[row] = int(eligible[0] + minimum)

    paths = []
    for row, count in enumerate(counts):
        result, node = [63], 63
        for used in range(int(count), 2, -1):
            node = int(back[row, used, node])
            if node < 0:
                raise RuntimeError("Invalid Salient predecessor")
            result.append(node)
        result.append(0)
        path = np.asarray(sorted(result), dtype=np.int64)
        if len(path) != count or np.any(np.diff(path) <= 0):
            raise RuntimeError("Invalid selected-key path")
        paths.append(path)
    achieved = terminal[np.arange(len(values)), counts]
    return paths, {
        "counts": counts,
        "endpoint_error": terminal[:, 2],
        "target_error": target,
        "achieved_error": achieved,
        "target_met": achieved <= target + 1e-6,
    }


def local_cost(query: dict[str, np.ndarray], gallery: dict[str, np.ndarray],
               qi: np.ndarray, gi: np.ndarray, config: MatchConfig) -> np.ndarray:
    qpose, gpose = query["pose"][qi], gallery["pose"][gi]
    qvel, gvel = query["velocity_direction"][qi], gallery["velocity_direction"][gi]
    qacc, gacc = query["acceleration_direction"][qi], gallery["acceleration_direction"][gi]
    cost = config.pose * (1 - np.clip(qpose @ gpose.T, -1, 1))
    cost += config.velocity_direction * (1 - np.clip(qvel @ gvel.T, -1, 1))
    cost += config.acceleration_direction * (1 - np.clip(qacc @ gacc.T, -1, 1))

    def absolute(name: str, weight: float) -> None:
        nonlocal cost
        q, g = query[name][qi], gallery[name][gi]
        q = q[:, None] if q.ndim == 1 else q
        g = g[:, None] if g.ndim == 1 else g
        cost += weight * np.abs(q[:, None] - g[None]).mean(axis=2)

    absolute("velocity_magnitude", config.velocity_magnitude)
    absolute("acceleration_magnitude", config.acceleration_magnitude)
    absolute("root_height", config.root_height)
    absolute("root_vertical_velocity", config.root_vertical_velocity)
    absolute("foot_height", config.foot_height)
    absolute("leg_speed", config.leg_speed)
    absolute("phase", config.phase)
    return np.maximum(cost, 0).astype(np.float32)


def dtw_statistics(cost: np.ndarray, band: float = .30) -> tuple[float, float]:
    tq, tg = cost.shape
    width = max(1, int(np.ceil(max(tq, tg) * band)), abs(tq - tg))
    sums = np.full((tq + 1, tg + 1), np.inf, dtype=np.float64)
    lengths = np.zeros((tq + 1, tg + 1), dtype=np.int64)
    bottleneck = np.full((tq + 1, tg + 1), np.inf, dtype=np.float64)
    sums[0, 0] = 0
    bottleneck[0, 0] = 0
    for i in range(1, tq + 1):
        for j in range(1, tg + 1):
            if abs(i - j) > width:
                continue
            predecessors = ((i - 1, j), (i, j - 1), (i - 1, j - 1))
            pi, pj = min(predecessors, key=lambda item: sums[item])
            sums[i, j] = sums[pi, pj] + cost[i - 1, j - 1]
            lengths[i, j] = lengths[pi, pj] + 1
            bottleneck[i, j] = max(cost[i - 1, j - 1], min(bottleneck[item] for item in predecessors))
    if not np.isfinite(sums[-1, -1]) or lengths[-1, -1] < 1 or not np.isfinite(bottleneck[-1, -1]):
        raise RuntimeError("Unreachable key-DTW path")
    return float(sums[-1, -1] / lengths[-1, -1]), float(bottleneck[-1, -1])


def distance(query: dict[str, np.ndarray], gallery: dict[str, np.ndarray], qi: np.ndarray,
             gi: np.ndarray, config: MatchConfig) -> dict[str, float]:
    cost = local_cost(query, gallery, qi, gi, config)
    mean, bottleneck = dtw_statistics(cost)
    return {"mean": mean, "bottleneck": bottleneck,
            "combined": mean + config.bottleneck_weight * bottleneck}


__all__ = ["CONFIGS", "MatchConfig", "distance", "motion_components", "select_adaptive", "selection_curve"]
