"""Action-agnostic routing between local-event and distributed-motion key matchers."""
from __future__ import annotations

import numpy as np


SPAN_THRESHOLD = .25


def salient_span(indices, sequence_length=64):
    """Normalized temporal support of ordered interior Salient keys."""
    values = np.asarray(indices, dtype=np.int64)
    if values.ndim != 1 or len(values) < 2 or np.any(np.diff(values) <= 0):
        raise ValueError("At least two strictly ordered key indices required")
    if sequence_length < 2 or values[0] < 0 or values[-1] >= sequence_length:
        raise ValueError("Key index outside sequence")
    return float((values[-1] - values[0]) / (sequence_length - 1))


def route_is_local_event(indices, threshold=SPAN_THRESHOLD, sequence_length=64):
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be in (0,1)")
    return salient_span(indices, sequence_length) <= threshold


def routed_scores(distributed_scores, local_event_scores, local_event_flags):
    distributed = np.asarray(distributed_scores, dtype=np.float32)
    local = np.asarray(local_event_scores, dtype=np.float32)
    flags = np.asarray(local_event_flags, dtype=bool)
    if distributed.shape != local.shape or distributed.ndim != 2 or flags.shape != (len(distributed),):
        raise ValueError("Expected two aligned (Q,N) matrices and Q route flags")
    if not np.isfinite(distributed).all() or not np.isfinite(local).all():
        raise ValueError("Scores must be finite")
    result = distributed.copy()
    result[flags] = local[flags]
    return result
