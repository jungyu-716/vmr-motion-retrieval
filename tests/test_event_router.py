from dataclasses import dataclass

import pytest

from src.event_retrieval.router import (
    canonical_motion_id,
    grouped_margin,
    should_use_distance_gated_event_head,
    should_use_event_head,
)


@dataclass
class Result:
    motion_id: str
    dtw_distance: float


def test_canonical_motion_id_groups_mirror_aliases():
    assert canonical_motion_id("M001234") == "001234"
    assert canonical_motion_id("001234") == "001234"


def test_grouped_margin_skips_mirror_duplicate():
    rows = [Result("001", 0.1), Result("M001", 0.11), Result("002", 0.14)]
    assert grouped_margin(rows) == pytest.approx(0.04)


@pytest.mark.parametrize(
    ("branch", "margin", "expected"),
    [
        ("local4_full_coverage", 0.004, True),
        ("adaptive_root_dynamic", 0.005, True),
        ("adaptive_root_dynamic", 0.006, False),
        ("full64_legacy", 0.0, False),
    ],
)
def test_confidence_gate(branch, margin, expected):
    assert should_use_event_head(branch, margin, 0.005) is expected


def test_confidence_gate_rejects_invalid_values():
    with pytest.raises(ValueError):
        should_use_event_head("unknown", 0.1)
    with pytest.raises(ValueError):
        should_use_event_head("adaptive_root_dynamic", -0.1)


@pytest.mark.parametrize(
    ("branch", "distance", "expected"),
    [
        ("local4_full_coverage", 0.02, True),
        ("adaptive_root_dynamic", 0.019, False),
        ("adaptive_root_dynamic", 0.12, True),
        ("full64_legacy", 0.12, False),
    ],
)
def test_absolute_distance_gate(branch, distance, expected):
    assert should_use_distance_gated_event_head(branch, distance, 0.02) is expected


def test_absolute_distance_gate_accepts_float32_roundoff():
    assert should_use_distance_gated_event_head("adaptive_root_dynamic", -1e-7, 0.02) is False


def test_absolute_distance_gate_rejects_material_negative_distance():
    with pytest.raises(ValueError, match="invalid full-sequence distance"):
        should_use_distance_gated_event_head("adaptive_root_dynamic", -1e-3, 0.02)
