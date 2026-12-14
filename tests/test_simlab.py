from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.simlab.contracts import ReprStore  # noqa: E402
from src.simlab.canonical import canonicalize_joints, joint_trajectory_vectors  # noqa: E402
from src.simlab.metrics import paired_comparison  # noqa: E402
from src.simlab.perturb import apply_transform  # noqa: E402
from src.simlab.protocol import build_mirror_probes, evaluate_similarity  # noqa: E402
from src.simlab.similarity import build_similarity  # noqa: E402


def make_store() -> ReprStore:
    ids = ["000001", "M000001", "000002", "M000002", "other", "other2"]
    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.9, 0.1, 0.0],
            [0.0, 1.0, 0.0],
            [0.1, 0.9, 0.0],
            [0.0, 0.0, 1.0],
            [-1.0, 0.0, 0.0],
        ],
        dtype=np.float32,
    )
    return ReprStore(ids=ids, fixed={"z": vectors})


class SimlabTest(unittest.TestCase):
    @staticmethod
    def make_joints(frames=40):
        rng = np.random.RandomState(7)
        base = rng.randn(22, 3).astype(np.float32) * 0.1
        base[:, 1] += np.linspace(0.0, 1.5, 22)
        base[1, 0], base[2, 0] = -0.2, 0.2
        base[16, 0], base[17, 0] = -0.4, 0.4
        motion = np.repeat(base[None], frames, axis=0)
        motion[:, 0, 2] += np.linspace(0.0, 1.0, frames)
        motion[:, 18:, 0] += np.sin(np.linspace(0.0, 3.0, frames))[:, None]
        return motion.astype(np.float32)

    def test_repr_store_fixed_and_ragged_contract(self):
        store = ReprStore(
            ids=["a", "b"],
            fixed={"z": np.zeros((2, 4), dtype=np.float32)},
            ragged={"seq": [np.zeros((2, 3)), np.zeros((5, 3))]},
        )
        self.assertEqual(store.get("seq", 1).shape, (5, 3))
        self.assertIn("seq", store.repr_at(0))

    def test_canonicalization_removes_rotation_and_translation(self):
        joints = self.make_joints()
        rotated = apply_transform(joints, "rot_y_90", "x")
        translated = apply_transform(joints, "trans_xz", "x")
        reference = canonicalize_joints(joints)
        np.testing.assert_allclose(canonicalize_joints(rotated), reference, atol=1e-5)
        np.testing.assert_allclose(canonicalize_joints(translated), reference, atol=1e-5)

    def test_perturbations_are_deterministic_and_shape_safe(self):
        joints = self.make_joints()
        for transform in (
            "time_scale_0.9", "time_scale_1.0", "time_scale_1.1", "noise_2cm",
            "crop_5pct", "warp_10pct", "reverse", "shuffle", "crop_50pct",
        ):
            first = apply_transform(joints, transform, "qid")
            second = apply_transform(joints, transform, "qid")
            np.testing.assert_array_equal(first, second)
            self.assertEqual(first.shape[1:], (22, 3))
        reversed_twice = apply_transform(apply_transform(joints, "reverse", "qid"), "reverse", "qid")
        np.testing.assert_array_equal(reversed_twice, joints)

    def test_joint_trajectory_shape_and_norm(self):
        vectors = joint_trajectory_vectors(self.make_joints(), length=32, channels="pos+vel")
        self.assertEqual(vectors.shape, (21, 192))
        np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5)

    def test_mirror_probe_excludes_query(self):
        store = make_store()
        probes = build_mirror_probes(store)
        self.assertEqual(len(probes), 2)
        self.assertIn(store.index_of("000001"), probes[0].exclude)
        self.assertIn(store.index_of("M000001"), probes[0].positives)

    def test_cosine_and_unit_euclidean_have_identical_ranks(self):
        store = make_store()
        probes = build_mirror_probes(store)
        device = torch.device("cpu")
        cosine = evaluate_similarity(
            build_similarity("cosine"), store, probes, device, batch_size=2
        )
        euclidean = evaluate_similarity(
            build_similarity("euclidean_unit"), store, probes, device, batch_size=2
        )
        self.assertEqual(cosine["ranks"], euclidean["ranks"])

    def test_centered_and_sampled_csls_execute(self):
        store = make_store()
        probes = build_mirror_probes(store)
        device = torch.device("cpu")
        centered = evaluate_similarity(
            build_similarity("centered_cosine"), store, probes, device, batch_size=2
        )
        csls = evaluate_similarity(
            build_similarity("sampled_csls", csls_k=2, csls_sample_size=5),
            store,
            probes,
            device,
            batch_size=2,
        )
        self.assertEqual(centered["metrics"]["num_queries"], 2)
        self.assertEqual(csls["metrics"]["num_queries"], 2)

    def test_s1_self_similarity_is_maximal(self):
        vectors = np.eye(3, dtype=np.float32)
        store = ReprStore(ids=["a", "b", "c"], fixed={"feat263_mean": vectors})
        method = build_similarity("S1")
        method.prepare(store, torch.device("cpu"))
        scores = method.score_reprs([store.repr_at(1)], store)
        self.assertEqual(int(scores.argmax(dim=1).item()), 1)

    def test_s3_aggregation_penalizes_one_bad_joint(self):
        query = np.ones((21, 4), dtype=np.float32)
        query /= np.linalg.norm(query, axis=1, keepdims=True)
        candidate = query.copy()
        candidate[0] *= -1.0
        store = ReprStore(
            ids=["same", "one_bad"],
            fixed={"joints_vec": np.stack([query, candidate])},
        )
        mean_method = build_similarity("S3-mean")
        max_method = build_similarity("S3-max")
        for method in (mean_method, max_method):
            method.prepare(store, torch.device("cpu"))
        mean_scores = mean_method.score_reprs([{"joints_vec": query}], store)
        max_scores = max_method.score_reprs([{"joints_vec": query}], store)
        self.assertGreater(float(mean_scores[0, 0]), float(mean_scores[0, 1]))
        self.assertLess(float(max_scores[0, 1]), float(mean_scores[0, 1]))

    def test_s4_permutation_sensitivity_matches_definition(self):
        rng = np.random.RandomState(3)
        keyframes = rng.randn(3, 22, 3).astype(np.float32)
        permuted = keyframes[[2, 0, 1]]
        store = ReprStore(ids=["same", "permuted"], fixed={"keyframes": np.stack([keyframes, permuted])})
        query = [{"keyframes": keyframes}]
        chamfer = build_similarity("S4-Ch")
        hungarian = build_similarity("S4-H")
        dtw = build_similarity("S4-DTW")
        for method in (chamfer, hungarian, dtw):
            method.prepare(store, torch.device("cpu"))
        ch = chamfer.score_reprs(query, store)
        hu = hungarian.score_reprs(query, store)
        sequence = dtw.score_reprs(query, store)
        self.assertAlmostEqual(float(ch[0, 0]), 0.0, places=6)
        self.assertAlmostEqual(float(ch[0, 1]), 0.0, places=6)
        self.assertAlmostEqual(float(hu[0, 1]), 0.0, places=6)
        self.assertLess(float(sequence[0, 1]), float(sequence[0, 0]))

    def test_paired_statistics_report_direction(self):
        baseline = np.asarray([2, 2, 3, 1])
        candidate = np.asarray([1, 2, 2, 1])
        result = paired_comparison(baseline, candidate, bootstrap_samples=200)
        self.assertGreater(result["delta_MRR"], 0)
        self.assertEqual(result["wins"], 2)
        self.assertEqual(result["losses"], 0)


if __name__ == "__main__":
    unittest.main()
