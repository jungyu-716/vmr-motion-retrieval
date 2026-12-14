"""Isolated quality-aware retrieval controls, not a claimed new algorithm.

Representation, selector and fusion weight are explicit independent settings.
No captions, query names, positive labels or test outcomes enter these scores.
"""
from __future__ import annotations

import numpy as np

from src.event_retrieval.ivf_reference import raw_joint_sequence, row_unit
from src.simlab.canonical import canonicalize_joints, resample_sequence
from src.structured_similarity.salient_cell import _bottleneck_keyframes, _pairwise_segment_errors


def reliable_span(detected, confidence, threshold=0.3, max_gap=3, minimum=24):
    """Longest reliable 30-fps interval; fill only bounded short interior gaps."""
    mask = np.asarray(detected, dtype=bool) & (np.asarray(confidence) >= threshold)
    allowed = mask.copy()
    for group in np.split(np.flatnonzero(~mask), np.flatnonzero(np.diff(np.flatnonzero(~mask)) > 1) + 1):
        if len(group) and len(group) <= max_gap and group[0] > 0 and group[-1] < len(mask) - 1:
            allowed[group] = True
    intervals = np.split(np.flatnonzero(allowed), np.flatnonzero(np.diff(np.flatnonzero(allowed)) > 1) + 1)
    longest = max(intervals, key=len)
    if len(longest) < minimum:
        raise ValueError("ABSTAIN: insufficient reliable observed motion")
    return int(longest[0]), int(longest[-1] + 1), mask, allowed


def balanced_sequence(joints):
    """Position, smoothed direction-of-velocity, height/vertical-speed blocks.

    Fixed block weights (1,.5,.25), 20 fps, five-tap triangular smoothing.
    Velocity direction normalization can amplify noise; tested as an ablation,
    never silently assumed superior. Horizontal global trajectory stays omitted
    because all retained reconstructions use a static-camera approximation.
    """
    motion = canonicalize_joints(joints)
    relative = motion - motion[:, :1]
    scale = max(float(np.median(np.linalg.norm(relative[:, 1:], axis=-1))), 1e-8)
    relative /= scale
    flat = relative.reshape(len(motion), -1)
    padded = np.pad(flat, ((2, 2), (0, 0)), mode="edge")
    smooth = sum(w * padded[i:i + len(flat)] for i, w in enumerate([1, 2, 3, 2, 1])) / 9
    velocity = np.gradient(smooth, axis=0) * 20
    height = motion[:, 0, 1] / scale
    root = np.stack([height, np.gradient(height) * 20 / 2], axis=1)
    values = np.concatenate([row_unit(flat), 0.5 * row_unit(velocity), 0.25 * root], axis=1)
    return row_unit(resample_sequence(values, 64))


def sequence(joints, representation):
    if representation == "legacy":
        return row_unit(resample_sequence(raw_joint_sequence(canonicalize_joints(joints)), 64))
    if representation == "balanced":
        return balanced_sequence(joints)
    raise ValueError(representation)


def keyframe_positions(joints, selector):
    if selector == "uniform":
        indices = np.rint(np.linspace(0, len(joints) - 1, 6)).astype(int)
    elif selector == "salient":
        canonical = canonicalize_joints(joints)
        indices = _bottleneck_keyframes(_pairwise_segment_errors(canonical.reshape(len(joints), -1)), 6)
    else:
        raise ValueError(selector)
    return indices.astype(np.float32) / max(1, len(joints) - 1)


def cached_salient_tokens(vectors):
    """Recover pelvis-relative keyframes from cached normalized landmarks.

    A common scale on all 22 joints cancels after root subtraction and final L2
    normalization. A raw-joint parity gate must pass before using this shortcut.
    """
    positions = np.asarray(vectors, dtype=np.float32)[..., :66].reshape(-1, 6, 22, 3)
    relative = positions - positions[:, :, :1]
    return row_unit(relative.reshape(-1, 6, 66))


def candidate_union(cosine, raw_candidates, excluded=(), count=100):
    allowed = np.ones(len(cosine), dtype=bool)
    allowed[np.asarray(excluded, dtype=int)] = False
    order = np.flatnonzero(allowed)
    order = order[np.argsort(-cosine[order], kind="stable")][:count]
    raw_candidates = np.asarray(raw_candidates, dtype=int)
    return np.unique(np.concatenate([order, raw_candidates[allowed[raw_candidates]]]))


def fused_scores(cosine, candidates, distances, alpha):
    """Query-local z-score fusion; alpha=1 exactly recovers full cosine order.

    For alpha<1 all union candidates precede the cosine-ranked tail. Hence
    candidate coverage remains a separate requirement. Scores are ranking
    scores, NOT probabilities or directly comparable distances.
    """
    if not 0 <= alpha <= 1:
        raise ValueError("alpha must be between zero and one")
    cosine = np.asarray(cosine, dtype=np.float32)
    candidates = np.asarray(candidates, dtype=int)
    distances = np.asarray(distances, dtype=np.float32)
    if distances.shape != candidates.shape or not np.isfinite(distances).all():
        raise ValueError("Candidate distances must be finite and aligned")
    if alpha == 1:
        return np.asarray(cosine, dtype=np.float32).copy()
    def zscore(values):
        values = np.asarray(values, dtype=np.float64)
        return (values - values.mean()) / max(float(values.std()), 1e-8)
    fused = alpha * zscore(cosine[candidates]) + (1 - alpha) * zscore(-distances)
    full = np.empty(len(cosine), dtype=np.float32)
    tail_order = np.argsort(-cosine, kind="stable")
    full[tail_order] = np.linspace(1, 0, len(cosine), dtype=np.float32)
    ordering = candidates[np.argsort(-fused, kind="stable")]
    full[ordering] = 2 + np.linspace(1, 0.01, len(ordering), dtype=np.float32)
    return full
