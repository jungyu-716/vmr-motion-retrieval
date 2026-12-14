"""Relation-preserving correspondence similarity for structured retrieval."""

from __future__ import annotations

from typing import Iterable, List

import numpy as np

from .contracts import MatchEvidence, ScoreResult, StructuredItem, UnitKernel


def cosine_unit_kernel(query: np.ndarray, candidate: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity for units in a shared feature space."""

    left = np.asarray(query, dtype=np.float64)
    right = np.asarray(candidate, dtype=np.float64)
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[1]:
        raise ValueError(
            "cosine unit kernel requires query/candidate matrices with the same feature dimension"
        )
    left = left / np.maximum(np.linalg.norm(left, axis=1, keepdims=True), 1e-12)
    right = right / np.maximum(np.linalg.norm(right, axis=1, keepdims=True), 1e-12)
    return (left @ right.T).astype(np.float64)


class RelationalEvidenceSimilarity:
    """Match salient units while retaining their directed relational evidence.

    The final scalar is produced only after optimizing a soft unit correspondence.
    The correspondence and its local/relational contributions remain available for
    inspection. This prototype is training-free and is not registered in VMR.
    """

    name = "relational_evidence"

    def __init__(
        self,
        *,
        unit_kernel: UnitKernel = cosine_unit_kernel,
        relation_weight: float = 0.5,
        temperature: float = 0.1,
        relation_sigma: float = 0.5,
        refinement_steps: int = 4,
        balance_steps: int = 20,
    ) -> None:
        if relation_weight < 0.0:
            raise ValueError("relation_weight must be non-negative")
        if temperature <= 0.0 or relation_sigma <= 0.0:
            raise ValueError("temperature and relation_sigma must be positive")
        if refinement_steps < 0 or balance_steps < 1:
            raise ValueError("refinement_steps must be non-negative and balance_steps positive")
        self.unit_kernel = unit_kernel
        self.relation_weight = relation_weight
        self.temperature = temperature
        self.relation_sigma = relation_sigma
        self.refinement_steps = refinement_steps
        self.balance_steps = balance_steps

    def _balanced_alignment(
        self,
        logits: np.ndarray,
        query_mass: np.ndarray,
        candidate_mass: np.ndarray,
    ) -> np.ndarray:
        shifted = logits - float(np.max(logits))
        kernel = np.exp(np.clip(shifted, -60.0, 0.0)) + 1e-12
        left = np.ones_like(query_mass, dtype=np.float64)
        right = np.ones_like(candidate_mass, dtype=np.float64)
        for _ in range(self.balance_steps):
            left = query_mass / np.maximum(kernel @ right, 1e-12)
            right = candidate_mass / np.maximum(kernel.T @ left, 1e-12)
        alignment = left[:, None] * kernel * right[None, :]
        return alignment / max(float(alignment.sum()), 1e-12)

    def _relation_support(
        self,
        query: StructuredItem,
        candidate: StructuredItem,
        alignment: np.ndarray,
    ) -> np.ndarray:
        if query.relations.shape[-1] != candidate.relations.shape[-1]:
            raise ValueError("query and candidate relation feature dimensions must match")
        support = np.empty(alignment.shape, dtype=np.float64)
        denominator = 2.0 * self.relation_sigma * self.relation_sigma
        for query_index in range(len(query.units)):
            query_relation = query.relations[query_index]  # (Kq,R)
            for candidate_index in range(len(candidate.units)):
                candidate_relation = candidate.relations[candidate_index]  # (Kd,R)
                difference = query_relation[:, None, :] - candidate_relation[None, :, :]
                compatibility = np.exp(-np.mean(difference * difference, axis=-1) / denominator)
                support[query_index, candidate_index] = float(np.sum(alignment * compatibility))
        return support

    def score_pair(
        self,
        query: StructuredItem,
        candidate: StructuredItem,
    ) -> MatchEvidence:
        local = np.asarray(self.unit_kernel(query.units, candidate.units), dtype=np.float64)
        expected = (len(query.units), len(candidate.units))
        if local.shape != expected or not np.isfinite(local).all():
            raise ValueError(f"unit kernel must return finite shape {expected}; got {local.shape}")

        logits = local / self.temperature
        alignment = self._balanced_alignment(logits, query.weights, candidate.weights)
        relation_support = self._relation_support(query, candidate, alignment)
        for _ in range(self.refinement_steps):
            relational_logit = 2.0 * relation_support - 1.0
            logits = (local + self.relation_weight * relational_logit) / self.temperature
            alignment = self._balanced_alignment(logits, query.weights, candidate.weights)
            relation_support = self._relation_support(query, candidate, alignment)

        local_score = float(np.sum(alignment * local))
        relation_score = float(np.sum(alignment * (2.0 * relation_support - 1.0)))
        final_score = local_score + self.relation_weight * relation_score
        contributions = np.sum(
            alignment * (local + self.relation_weight * (2.0 * relation_support - 1.0)),
            axis=1,
        )
        return MatchEvidence(
            query_id=query.item_id,
            candidate_id=candidate.item_id,
            alignment=alignment.astype(np.float32),
            local_similarity=local.astype(np.float32),
            relation_support=relation_support.astype(np.float32),
            unit_contributions=contributions.astype(np.float32),
            local_score=local_score,
            relation_score=relation_score,
            final_score=final_score,
        )

    def score_batch(
        self,
        queries: Iterable[StructuredItem],
        candidates: Iterable[StructuredItem],
        *,
        evidence_top_k: int = 0,
    ) -> ScoreResult:
        query_values: List[StructuredItem] = list(queries)
        candidate_values: List[StructuredItem] = list(candidates)
        if not query_values or not candidate_values:
            raise ValueError("queries and candidates must be non-empty")
        if evidence_top_k < 0:
            raise ValueError("evidence_top_k must be non-negative")

        scores = np.empty((len(query_values), len(candidate_values)), dtype=np.float32)
        pair_evidence: List[List[MatchEvidence]] = []
        for query_index, query in enumerate(query_values):
            row = []
            for candidate_index, candidate in enumerate(candidate_values):
                evidence = self.score_pair(query, candidate)
                scores[query_index, candidate_index] = evidence.final_score
                row.append(evidence)
            pair_evidence.append(row)

        retained = {}
        if evidence_top_k:
            count = min(evidence_top_k, len(candidate_values))
            for query_index in range(len(query_values)):
                top = np.argsort(-scores[query_index], kind="stable")[:count]
                for candidate_index in top.tolist():
                    retained[(query_index, candidate_index)] = pair_evidence[query_index][candidate_index]
        return ScoreResult(
            scores=scores,
            query_ids=[item.item_id for item in query_values],
            candidate_ids=[item.item_id for item in candidate_values],
            evidence=retained,
        )

