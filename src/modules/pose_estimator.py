"""Load externally reconstructed SMPL output; provide deterministic test inputs."""

from pathlib import Path
from typing import Optional

import numpy as np


class PoseEstimator:
    """Compatibility loader. Direct RGB inference requires a separate GVHMR installation."""

    def __init__(self, checkpoint_path: Optional[str] = None, device: str = "cuda", mock: bool = False):
        self.device = device
        self.mock = mock
        self.checkpoint_path = checkpoint_path
        self.model = None
        if checkpoint_path is not None and not mock:
            if not Path(checkpoint_path).is_file():
                raise FileNotFoundError(checkpoint_path)
            raise NotImplementedError("Run GVHMR externally and load the exported NPY with estimate_from_npy().")

    def estimate(self, video_path: str) -> dict:
        """Return a mock SMPL sequence only when explicitly enabled."""
        if self.mock:
            return self._mock_estimate(video_path)
        raise NotImplementedError("Direct RGB inference is not bundled. Use externally reconstructed body joints.")

    def estimate_from_npy(self, npy_path: str) -> dict:
        """Read saved SMPL rotations and metadata without interpreting rotations as joints."""
        data = np.load(Path(npy_path), allow_pickle=True).item()
        required = {"smpl_params", "global_orient", "transl", "fps", "num_frames"}
        missing = required - set(data)
        if missing:
            raise KeyError(f"Missing SMPL fields: {sorted(missing)}")
        return data

    def _mock_estimate(self, video_path: str) -> dict:
        seed = sum(ord(character) for character in str(video_path)) % (2 ** 31)
        generator = np.random.RandomState(seed)
        frames, fps = 120, 30
        return {
            "smpl_params": generator.randn(frames, 24, 3).astype(np.float32) * 0.3,
            "global_orient": generator.randn(frames, 3).astype(np.float32) * 0.1,
            "transl": np.cumsum(generator.randn(frames, 3).astype(np.float32) * 0.02, axis=0),
            "fps": fps, "num_frames": frames,
        }
