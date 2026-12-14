"""Standalone structured similarity research prototype."""

from .adapters import motion_item, sequence_item
from .contracts import MatchEvidence, ScoreResult, StructuredItem
from .selectors import select_salient_keyframes
from .similarity import RelationalEvidenceSimilarity, cosine_unit_kernel
from .late_interaction import (
    LateInteractionEvidence,
    LateInteractionResult,
    MultiVectorItem,
    PositionAwareSymmetricMaxSim,
)
from .salient_cell import SalientCellBlock, SalientCellConfig, SalientCellMotionAdapter
from .index import SalientCellIndex

__all__ = [
    "MatchEvidence",
    "LateInteractionEvidence",
    "LateInteractionResult",
    "MultiVectorItem",
    "PositionAwareSymmetricMaxSim",
    "RelationalEvidenceSimilarity",
    "SalientCellConfig",
    "SalientCellBlock",
    "SalientCellMotionAdapter",
    "SalientCellIndex",
    "ScoreResult",
    "StructuredItem",
    "cosine_unit_kernel",
    "motion_item",
    "select_salient_keyframes",
    "sequence_item",
]
