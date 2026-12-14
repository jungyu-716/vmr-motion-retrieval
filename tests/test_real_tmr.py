"""실제 TMR 가중치 로드 테스트."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.modules.motion_encoder import MotionEncoder

pytestmark = pytest.mark.skipif(
    not (Path(__file__).resolve().parents[1] / "assets/tmr/motion_encoder.pt").is_file(),
    reason="Real TMR integration requires separately prepared runtime weights",
)


def test_real_tmr_loading():
    """실제 TMR 가중치가 로드되는지 확인."""
    encoder = MotionEncoder(
        checkpoint_path=str(Path(__file__).resolve().parents[1] / "assets/tmr/motion_encoder.pt"),
        device="cpu",  # CPU로 먼저 테스트
        mock=False,
    )
    assert encoder.model is not None


def test_real_tmr_encoding():
    """실제 인코딩이 작동하는지 확인."""
    encoder = MotionEncoder(
        checkpoint_path=str(Path(__file__).resolve().parents[1] / "assets/tmr/motion_encoder.pt"),
        device="cpu",
        mock=False,
    )

    # 더미 263차원 입력 (50 frames)
    features = np.random.randn(50, 263).astype(np.float32)
    latent = encoder.encode(features)


    assert latent.shape == (256,)
    assert latent.dtype == np.float32


