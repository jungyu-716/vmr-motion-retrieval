from __future__ import annotations

import importlib.util
import json
import pickle
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.retrieval import MotionDatabase  # noqa: E402


def load_evaluation_module():
    path = ROOT / "tools" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("paired_evaluation", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class PairedEvaluationTest(unittest.TestCase):
    def test_separate_query_gallery_pairs(self):
        gallery = MotionDatabase()
        gallery.add("a", np.array([1.0, 0.0], dtype=np.float32))
        gallery.add("b", np.array([0.0, 1.0], dtype=np.float32))
        gallery.add("c", np.array([-1.0, 0.0], dtype=np.float32))

        query = MotionDatabase()
        query.add("qa", np.array([0.9, 0.1], dtype=np.float32))
        query.add("qb", np.array([0.1, 0.9], dtype=np.float32))

        module = load_evaluation_module()
        result = module.evaluate_paired_retrieval(
            query,
            gallery,
            {"qa": "a", "qb": "b"},
        )
        self.assertEqual(result["metrics"]["R@1"], 1.0)
        self.assertEqual(result["metrics"]["median_rank"], 1.0)


def test_cli_explicit_db_paths_work_without_config(tmp_path):
    gallery_path = tmp_path / "gallery.pkl"
    query_path = tmp_path / "query.pkl"
    pairs_path = tmp_path / "pairs.json"
    output_path = tmp_path / "result.json"
    gallery_path.write_bytes(pickle.dumps({"ids": ["left", "right"], "vectors": [[1, 0], [0, 1]]}))
    query_path.write_bytes(pickle.dumps({"ids": ["clip"], "vectors": [[0.9, 0.1]]}))
    pairs_path.write_text(json.dumps({"clip": "left"}), encoding="utf-8")

    subprocess.run(
        [sys.executable, str(ROOT / "tools/evaluate.py"), "--gallery_db", str(gallery_path),
         "--query_db", str(query_path), "--pairs", str(pairs_path), "--output", str(output_path)],
        cwd=tmp_path, check=True,
    )

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["protocol"] == "paired_reconstructed_query_to_original_gallery"
    assert result["metrics"]["R@1"] == 1.0


if __name__ == "__main__":
    unittest.main()
