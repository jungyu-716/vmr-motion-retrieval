from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.structured_similarity import (  # noqa: E402
    MultiVectorItem,
    PositionAwareSymmetricMaxSim,
    RelationalEvidenceSimilarity,
    SalientCellBlock,
    SalientCellConfig,
    SalientCellIndex,
    SalientCellMotionAdapter,
    motion_item,
    sequence_item,
)
from src.structured_similarity.selectors import (  # noqa: E402
    brute_force_keyframes,
    segment_error_table,
    select_salient_keyframes,
    selection_cost,
)


class StructuredSimilarityTest(unittest.TestCase):
    @staticmethod
    def make_motion(frames: int = 40) -> np.ndarray:
        base = np.zeros((22, 3), dtype=np.float32)
        base[:, 1] = np.linspace(0.0, 1.5, 22)
        base[1, 0], base[2, 0] = -0.2, 0.2
        base[16, 0], base[17, 0] = -0.4, 0.4
        motion = np.repeat(base[None], frames, axis=0)
        phase = np.linspace(0.0, 2.0 * np.pi, frames)
        motion[:, 18, 0] += 0.3 * np.sin(phase)
        motion[:, 19, 0] -= 0.3 * np.sin(phase)
        return motion

    def test_selector_dp_matches_brute_force(self):
        samples = np.asarray([[0.0], [1.0], [0.2], [-1.0], [0.0], [0.5]])
        selected = select_salient_keyframes(samples, 4)
        oracle, oracle_cost = brute_force_keyframes(samples, 4)
        errors = segment_error_table(samples)
        self.assertAlmostEqual(selection_cost(errors, selected), oracle_cost, places=10)
        np.testing.assert_array_equal(selected[[0, -1]], [0, len(samples) - 1])
        self.assertEqual(len(selected), len(oracle))

    def test_selector_cost_is_bottleneck_not_additive(self):
        errors = np.zeros((5, 5), dtype=np.float64)
        errors[0, 2], errors[2, 4] = 4.0, 4.0
        errors[0, 1], errors[1, 4] = 5.0, 0.0
        self.assertEqual(selection_cost(errors, [0, 2, 4]), 4.0)
        self.assertEqual(selection_cost(errors, [0, 1, 4]), 5.0)

    def test_self_match_is_above_reversed_and_changed_sequence(self):
        units = np.eye(6, dtype=np.float32)
        query = sequence_item("query", units)
        same = sequence_item("same", units)
        reversed_item = sequence_item("reversed", units[::-1])
        changed = sequence_item("changed", np.roll(units, 2, axis=1))
        method = RelationalEvidenceSimilarity(relation_weight=0.75)
        result = method.score_batch([query], [same, reversed_item, changed], evidence_top_k=1)
        self.assertEqual(result.scores.shape, (1, 3))
        self.assertEqual(int(result.scores[0].argmax()), 0)
        self.assertGreater(float(result.scores[0, 0]), float(result.scores[0, 1]))
        self.assertIn((0, 0), result.evidence)
        self.assertEqual(result.evidence[(0, 0)].alignment.shape, (6, 6))

    def test_motion_adapter_is_body_only_and_does_not_change_pipeline(self):
        item = motion_item("motion", self.make_motion(), keyframe_count=5)
        self.assertEqual(item.units.shape, (5, 66))
        self.assertEqual(item.relations.shape, (5, 5, 4))
        self.assertEqual(item.metadata["body_joints"], 22)
        self.assertEqual(item.metadata["keyframe_indices"][0], 0)
        self.assertEqual(item.metadata["keyframe_indices"][-1], 39)

    def test_dimension_mismatch_fails_before_ranking(self):
        query = sequence_item("q", np.eye(3, dtype=np.float32))
        candidate = sequence_item("d", np.ones((3, 4), dtype=np.float32))
        with self.assertRaisesRegex(ValueError, "same feature dimension"):
            RelationalEvidenceSimilarity().score_pair(query, candidate)

    def test_salient_cell_adapter_is_body_only_and_deterministic(self):
        motion = self.make_motion(frames=48)
        adapter = SalientCellMotionAdapter()
        first = adapter("first", motion)
        second = adapter("second", motion.copy())
        self.assertEqual(first.vectors.shape, (6, 198))
        self.assertEqual(first.metadata["body_joints"], 22)
        self.assertFalse(first.metadata["hands_used"])
        np.testing.assert_allclose(first.vectors, second.vectors, atol=0.0)
        np.testing.assert_allclose(first.weights, second.weights, atol=0.0)
        np.testing.assert_allclose(first.positions, second.positions, atol=0.0)

    def test_late_interaction_one_token_equals_cosine(self):
        query_vector = np.asarray([[1.0, 2.0, -1.0]], dtype=np.float32)
        candidate_vector = np.asarray([[2.0, 1.0, 0.5]], dtype=np.float32)
        query = MultiVectorItem("q", query_vector)
        candidate = MultiVectorItem("d", candidate_vector)
        result = PositionAwareSymmetricMaxSim().score_batch([query], [candidate])
        expected = float(
            query_vector[0] @ candidate_vector[0]
            / (np.linalg.norm(query_vector[0]) * np.linalg.norm(candidate_vector[0]))
        )
        self.assertAlmostEqual(float(result.scores[0, 0]), expected, places=6)

    def test_salient_cell_self_match_and_explanation(self):
        adapter = SalientCellMotionAdapter()
        motion = self.make_motion(frames=48)
        query = adapter("q", motion)
        same = adapter("same", motion.copy())
        reversed_item = adapter("reversed", motion[::-1].copy())
        matcher = PositionAwareSymmetricMaxSim(position_prior=0.5)
        result = matcher.score_batch([query], [same, reversed_item], evidence_top_k=1)
        self.assertEqual(int(result.scores[0].argmax()), 0)
        self.assertIn((0, 0), result.evidence)
        self.assertEqual(result.evidence[(0, 0)].interaction.shape, (6, 6))

    def test_multivector_dimension_and_position_contracts_fail_early(self):
        with self.assertRaisesRegex(ValueError, "normalized interval"):
            MultiVectorItem("bad-position", np.ones((2, 3)), positions=np.asarray([0.0, 1.1]))
        query = MultiVectorItem("q", np.ones((2, 3)))
        candidate = MultiVectorItem("d", np.ones((2, 4)))
        with self.assertRaisesRegex(ValueError, "same vector dimension"):
            PositionAwareSymmetricMaxSim().score_batch([query], [candidate])

    def test_salient_cell_block_binds_position_prior(self):
        config = SalientCellConfig(position_prior=0.75)
        block = SalientCellBlock(config)
        self.assertEqual(block.adapter.config, config)
        self.assertEqual(block.matcher.position_prior, 0.75)
        motion = self.make_motion(frames=48)
        result = block.score_batch(
            [("query", motion)],
            [("same", motion.copy()), ("reverse", motion[::-1].copy())],
        )
        self.assertEqual(int(result.scores[0].argmax()), 0)

    def test_salient_cell_index_roundtrip_and_search(self):
        import tempfile

        block = SalientCellBlock()
        motion = self.make_motion(frames=48)
        items = [block.encode("same", motion), block.encode("reverse", motion[::-1].copy())]
        index = SalientCellIndex(
            ids=[item.item_id for item in items],
            vectors=np.stack([item.vectors for item in items]),
            weights=np.stack([item.weights for item in items]),
            positions=np.stack([item.positions for item in items]),
            config=block.config,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.npz"
            index.save(path)
            restored = SalientCellIndex.load(path)
            result = restored.search(block.encode("query", motion), top_k=2)
            reference = block.matcher.score_batch(
                [block.encode("query", motion)],
                items,
            ).scores[0]
        self.assertEqual(restored.ids, ["same", "reverse"])
        self.assertEqual(result[0][0], "same")
        np.testing.assert_allclose(
            [score for _, score in result],
            reference[np.argsort(-reference, kind="stable")],
            atol=1e-7,
        )

    def test_salient_cell_index_contracts_fail_before_search(self):
        config = SalientCellConfig()
        vectors = np.ones((1, 6, 198), dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "sum to one"):
            SalientCellIndex(
                ["bad-weight"],
                vectors,
                np.ones((1, 6), dtype=np.float32),
                np.linspace(0.0, 1.0, 6, dtype=np.float32)[None],
                config,
            )
        with self.assertRaisesRegex(ValueError, "non-decreasing"):
            SalientCellIndex(
                ["bad-position"],
                vectors,
                np.full((1, 6), 1.0 / 6.0, dtype=np.float32),
                np.asarray([[0.0, 0.4, 0.3, 0.6, 0.8, 1.0]], dtype=np.float32),
                config,
            )


if __name__ == "__main__":
    unittest.main()
