"""D20 inference with a full-sequence head and distance-gated event heads.

The frozen D20 release uses the absolute-distance gate at 0.02. The margin
gate is retained for compatibility. Captions and action labels are not inputs.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.event_retrieval.dynamics import (
    CONFIGS,
    distance as dynamics_distance,
    motion_components,
    select_adaptive,
    selection_curve as dynamics_selection_curve,
)
from src.event_retrieval.routing_rules import corrected_branch
from src.event_retrieval.coverage import coverage_scores
from src.event_retrieval.representations import candidate_union, sequence
from src.event_retrieval.gallery import Gallery
from src.event_retrieval.gallery import query_keys, selected_galleries
from src.event_retrieval.temporal_support import salient_span
from src.modules.motion_encoder import MotionEncoder
from src.pipeline.ann_tensor_dtw import FinalANNDTWIndex
from src.pipeline.humanml3d_adapter import extract_tmr_features


MODEL_ID = "VMR-D20-EventRouter-v2"
EVENT_CONFIG = next(config for config in CONFIGS if config.name == "event_root_strong")


def canonical_motion_id(motion_id: str) -> str:
    """Group a HumanML3D motion and its mirrored alias for confidence margins."""
    value = str(motion_id)
    return value[1:] if value.startswith("M") else value


def grouped_margin(results: list[Any]) -> float:
    """Distance gap between the best two distinct underlying motions."""
    if len(results) < 2:
        raise ValueError("at least two ranked results are required")
    first = canonical_motion_id(results[0].motion_id)
    first_distance = float(results[0].dtw_distance)
    for result in results[1:]:
        if canonical_motion_id(result.motion_id) != first:
            margin = float(result.dtw_distance) - first_distance
            if not np.isfinite(margin) or margin < -1e-8:
                raise RuntimeError("invalid full-sequence distance ordering")
            return max(0.0, margin)
    raise ValueError("results do not contain two distinct underlying motions")


def should_use_event_head(branch: str, margin: float, threshold: float = 0.005) -> bool:
    if branch not in {"local4_full_coverage", "adaptive_root_dynamic", "full64_legacy"}:
        raise ValueError(branch)
    if not np.isfinite(margin) or margin < 0 or threshold < 0:
        raise ValueError("invalid confidence margin")
    return branch != "full64_legacy" and margin <= threshold


def should_use_distance_gated_event_head(
    branch: str, top1_distance: float, threshold: float = 0.02
) -> bool:
    """Use event matching only when the retained full matcher fits poorly.

    The distance is not a probability; this is a fixed within-model diagnostic
    threshold selected on development data and must not be transferred to a
    different representation without recalibration.
    """
    if branch not in {"local4_full_coverage", "adaptive_root_dynamic", "full64_legacy"}:
        raise ValueError(branch)
    if not np.isfinite(top1_distance) or top1_distance < -1e-6 or threshold < 0:
        raise ValueError("invalid full-sequence distance")
    # Float32 cosine round-off can make a self-distance slightly negative.
    top1_distance = max(0.0, float(top1_distance))
    return branch != "full64_legacy" and top1_distance >= threshold


@dataclass(frozen=True)
class RoutedSearchResult:
    motion_id: str
    rank: int
    score: float
    score_kind: str


class CorrectedEventRouter:
    """Deployable reproduction of the corrected v18 branches plus a safe gate."""

    def __init__(
        self,
        *,
        root: str | Path,
        release_manifest: str | Path,
        device: str = "cuda",
        uncertainty_threshold: float = 0.005,
        full_distance_threshold: float | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for the corrected event router")
        self.uncertainty_threshold = float(uncertainty_threshold)
        if self.uncertainty_threshold < 0:
            raise ValueError("uncertainty threshold must be nonnegative")
        self.full_distance_threshold = (
            None if full_distance_threshold is None else float(full_distance_threshold)
        )
        if self.full_distance_threshold is not None and self.full_distance_threshold < 0:
            raise ValueError("full-distance threshold must be nonnegative")
        self.full = FinalANNDTWIndex.from_release(release_manifest, device=self.device)
        self.gallery = Gallery(self.full.ids)
        self.structured = selected_galleries(self.gallery, device=self.device)
        self.encoder = MotionEncoder(
            str(self.root / "assets/tmr/motion_encoder.pt"), device=str(self.device), mock=False
        )
        self._dynamic_cache: dict[str, dict[str, np.ndarray]] = {}

    def _route(self, joints: np.ndarray) -> tuple[dict[str, Any], dict[str, dict[str, np.ndarray]]]:
        full = sequence(joints, "legacy")
        selected, audit = query_keys(full, device=self.device)
        local_indices = np.asarray(selected["salient4_interior"]["indices"], dtype=np.int64)
        span = salient_span(local_indices)
        target_met = bool(np.asarray(audit["target_met"])[0])
        branch = corrected_branch(span, target_met)
        return {
            "branch": branch,
            "local_span": float(span),
            "adaptive_target_met": target_met,
            "selected_indices_64": selected[
                "salient4_interior" if branch == "local4_full_coverage" else "adaptive_boundary"
            ]["indices"].tolist(),
        }, selected

    def _local_results(
        self, selected: dict[str, dict[str, np.ndarray]], top_k: int
    ) -> tuple[list[RoutedSearchResult], dict[str, Any]]:
        query = selected["salient4_interior"]["keys"]
        gallery = self.structured["salient4_interior"]
        scores, per_key = coverage_scores(query, gallery["keys"], gallery["mask"], "coverage")
        order = np.argsort(-scores, kind="stable")[:top_k]
        results = [
            RoutedSearchResult(self.full.ids[int(index)], rank, float(scores[index]), "higher_is_better_coverage")
            for rank, index in enumerate(order, 1)
        ]
        return results, {
            "event_head": "full-gallery-position-coverage",
            "candidate_count": len(self.full.ids),
            "effective_key_count": int(len(query)),
            "least_covered_key_score_top1": float(per_key[:, int(order[0])].min()),
        }

    def _gallery_components(self, motion_id: str) -> dict[str, np.ndarray]:
        if motion_id not in self._dynamic_cache:
            index = self.gallery.ids.index(motion_id)
            self._dynamic_cache[motion_id] = motion_components(self.gallery.load(index))
        return self._dynamic_cache[motion_id]

    def _dynamic_results(
        self, joints: np.ndarray, selected: dict[str, dict[str, np.ndarray]], top_k: int
    ) -> tuple[list[RoutedSearchResult], dict[str, Any]]:
        features, _ = extract_tmr_features(joints, original_fps=20, target_fps=20)
        query_embedding = self.encoder.encode(features)
        query_embedding = query_embedding / max(float(np.linalg.norm(query_embedding)), 1e-12)
        cosine = self.gallery.vectors @ query_embedding
        query_selected = selected["adaptive_boundary"]
        ann = self.structured["adaptive_boundary"]["index"].candidates(query_selected["keys"], "mean")
        candidates = candidate_union(cosine, ann.candidates)

        query_component = motion_components(joints)
        motion_ids = [self.full.ids[int(index)] for index in candidates]
        components = [query_component, *[self._gallery_components(motion_id) for motion_id in motion_ids]]
        curves = np.stack([dynamics_selection_curve(component) for component in components])
        paths, audit = select_adaptive(curves, 6, 24, 0.20, str(self.device))
        distances = np.empty(len(candidates), dtype=np.float32)
        for local_index, motion_id in enumerate(motion_ids):
            result = dynamics_distance(
                query_component,
                self._dynamic_cache[motion_id],
                paths[0],
                paths[local_index + 1],
                EVENT_CONFIG,
            )
            distances[local_index] = result["combined"]
        order = np.argsort(distances, kind="stable")[:top_k]
        results = [
            RoutedSearchResult(
                motion_ids[int(position)], rank, float(distances[position]), "lower_is_better_dynamic_distance"
            )
            for rank, position in enumerate(order, 1)
        ]
        return results, {
            "event_head": EVENT_CONFIG.name,
            "candidate_count": int(len(candidates)),
            "raw_ann_pool_size": int(ann.ann_pool_size),
            "raw_ann_fallback": bool(ann.fallback),
            "effective_key_count": int(len(paths[0])),
            "selector_target_met": bool(audit["target_met"][0]),
        }

    def search(
        self, joints: np.ndarray, *, top_k: int = 10, force_corrected_branch: bool = False
    ) -> tuple[list[RoutedSearchResult], dict[str, Any]]:
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be in [1,100]")
        # Keep enough results to calculate a mirror-grouped confidence margin.
        full_results, full_diagnostics = self.full.search(joints, top_k=max(top_k, 20))
        margin = grouped_margin(full_results)
        route, selected = self._route(joints)
        top1_distance = float(full_results[0].dtw_distance)
        if self.full_distance_threshold is None:
            confidence_gate = should_use_event_head(
                route["branch"], margin, self.uncertainty_threshold
            )
            gate_kind = "mirror_grouped_margin"
        else:
            confidence_gate = should_use_distance_gated_event_head(
                route["branch"], top1_distance, self.full_distance_threshold
            )
            gate_kind = "full_top1_absolute_distance"
        use_event = force_corrected_branch or confidence_gate
        event_diagnostics: dict[str, Any] | None = None
        if use_event and route["branch"] == "local4_full_coverage":
            results, event_diagnostics = self._local_results(selected, top_k)
        elif use_event and route["branch"] == "adaptive_root_dynamic":
            results, event_diagnostics = self._dynamic_results(joints, selected, top_k)
        else:
            results = [
                RoutedSearchResult(item.motion_id, rank, float(item.dtw_distance), "lower_is_better_dtw_distance")
                for rank, item in enumerate(full_results[:top_k], 1)
            ]
        diagnostics = {
            "model_id": MODEL_ID,
            "decision_head": event_diagnostics["event_head"] if event_diagnostics else "full64_tensor_dtw",
            "event_head_used": bool(event_diagnostics),
            "forced_corrected_branch": bool(force_corrected_branch),
            "full_grouped_margin": float(margin),
            "full_top1_distance": top1_distance,
            "uncertainty_threshold": self.uncertainty_threshold,
            "full_distance_threshold": self.full_distance_threshold,
            "confidence_gate_kind": gate_kind,
            "route": route,
            "full_model": full_diagnostics,
            "full_results": [
                {
                    "motion_id": item.motion_id,
                    "rank": item.rank,
                    "dtw_distance": float(item.dtw_distance),
                }
                for item in full_results[:top_k]
            ],
            "event": event_diagnostics,
            "event_config": asdict(EVENT_CONFIG),
            "label_inputs": False,
        }
        return results, diagnostics


__all__ = [
    "CorrectedEventRouter",
    "MODEL_ID",
    "RoutedSearchResult",
    "canonical_motion_id",
    "grouped_margin",
    "should_use_event_head",
    "should_use_distance_gated_event_head",
]
