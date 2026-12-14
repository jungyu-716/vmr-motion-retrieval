"""Action-agnostic branch labels for the corrected similarity router."""


def corrected_branch(local_span: float, adaptive_target_met: bool, threshold: float = .25) -> str:
    if not 0 <= local_span <= 1 or not 0 < threshold < 1:
        raise ValueError("invalid route statistic")
    if local_span <= threshold:
        return "local4_full_coverage"
    if adaptive_target_met:
        return "adaptive_root_dynamic"
    return "full64_legacy"


__all__ = ["corrected_branch"]
