"""Contracts introduced by the portable submission entry point."""

from pathlib import Path
import importlib.util
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SPEC = importlib.util.spec_from_file_location("submission_entry", ROOT / "run.py")
ENTRY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ENTRY)


def test_packaged_motion_loader_resamples_recorded_fps(tmp_path):
    values = np.zeros((30, 22, 3), dtype=np.float32)
    values[:, :, 0] = np.arange(30)[:, None]
    file = tmp_path / "query.npy"
    np.save(file, {"joints": values, "fps": 30.0})
    loaded, fps = ENTRY.load_motion(file)
    assert fps == 30.0
    assert loaded.shape == (20, 22, 3)
    assert np.isin(loaded[:, 0, 0], values[:, 0, 0]).all()


def test_packaged_motion_loader_rejects_axis_angle(tmp_path):
    file = tmp_path / "rotations.npy"
    np.save(file, np.zeros((30, 24, 3), dtype=np.float32))
    with pytest.raises(ValueError, match="Cartesian joints"):
        ENTRY.load_motion(file)


def test_gallery_sources_are_relative_and_local():
    import json
    manifest_path = ROOT / "assets/gallery/gallery_manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Gallery integration requires separately prepared runtime data")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for record in manifest["sources"]:
        path = Path(record["path"])
        assert not path.is_absolute()
        assert ".." not in path.parts
        assert (ROOT / path).is_file()
