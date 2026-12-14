import pytest

from src.event_retrieval.routing_rules import corrected_branch


def test_corrected_routes_are_action_agnostic():
    assert corrected_branch(.20, False) == "local4_full_coverage"
    assert corrected_branch(.40, True) == "adaptive_root_dynamic"
    assert corrected_branch(.40, False) == "full64_legacy"


def test_corrected_route_boundary():
    assert corrected_branch(.25, True) == "local4_full_coverage"


@pytest.mark.parametrize("span", [-.1, 1.1])
def test_invalid_span_rejected(span):
    with pytest.raises(ValueError):
        corrected_branch(span, True)
