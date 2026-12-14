"""TMR Motion Encoder 래퍼.

TMR (Petrovich et al., ICCV 2023)의 motion encoder 브랜치만 사용.
263차원 HumanML3D 특징 → 256차원 잠재벡터로 변환.

지원 모드:
- mock: 더미 출력 (테스트용)
- real: 실제 TMR 가중치 로드 (motion_encoder.pt 필요)
"""
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    """Sinusoidal PE from TMR (Petrovich et al., ICCV 2023).
    Buffer with persistent=False — not saved in state_dict."""
    def __init__(self, d_model, dropout=0.1, max_len=5000, batch_first=False):
        super().__init__()
        self.batch_first = batch_first
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):
        if self.batch_first:
            x = x + self.pe.permute(1, 0, 2)[:, :x.shape[1], :]
        else:
            x = x + self.pe[:x.shape[0], :]
        return self.dropout(x)

class MotionEncoder:
    """TMR motion encoder의 thin wrapper."""

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        latent_dim: int = 256,
        device: str = "cuda",
        mock: bool = False,
    ):
        self.device = device
        self.latent_dim = latent_dim
        self.mock = mock

        if mock:
            print("[MotionEncoder] Mock mode")
            self.model = None
            return

        if checkpoint_path is None or not Path(checkpoint_path).exists():
            raise FileNotFoundError(
                f"TMR 가중치를 찾을 수 없습니다: {checkpoint_path}\n"
                f"가중치 경로를 확인하세요. 제출본의 기본 경로는 assets/tmr/motion_encoder.pt입니다."
            )

        self.model = self._load_tmr_encoder(checkpoint_path)
        self.model.to(device).eval()
        print(f"[MotionEncoder] TMR loaded on {device}")

    def _load_tmr_encoder(self, checkpoint_path: str) -> nn.Module:
        """TMR motion encoder 가중치 로드.

        TMR 라이브러리 없이 순수 PyTorch로 모델 구조를 재현하고
        가중치만 로드하는 방식.
        """
        # 가중치 파일 로드
        ckpt = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

        # TMR motion encoder dimensions.
        # - 입력: 263차원 HumanML3D 특징
        # - 출력: 256차원 잠재벡터
        # - 구조: Linear projection → Transformer Encoder → mu token
        model = TMRMotionEncoder(
            input_dim=263,
            latent_dim=256,
            ff_dim=1024,
            n_heads=4,
            n_layers=self._count_transformer_layers(ckpt),
        )

        # 가중치 로드
        model.load_state_dict(ckpt, strict=True)
        return model

    def _count_transformer_layers(self, ckpt: dict) -> int:
        """체크포인트에서 transformer 레이어 개수 추정."""
        layer_indices = set()
        for key in ckpt.keys():
            if 'seqTransEncoder.layers.' in key:
                idx = int(key.split('.')[2])
                layer_indices.add(idx)
        return len(layer_indices)

    @torch.no_grad()
    def encode(self, features_263d: np.ndarray) -> np.ndarray:
        """263차원 특징 시퀀스를 256차원 잠재벡터로 인코딩.

        Args:
            features_263d: shape (T, 263), HumanML3D 특징 시퀀스

        Returns:
            latent: shape (256,), 잠재벡터
        """
        if self.mock:
            seed = int(features_263d.sum() * 1000) % (2**31)
            rng = np.random.RandomState(seed)
            return rng.randn(self.latent_dim).astype(np.float32)

        x = torch.from_numpy(features_263d).float().to(self.device)
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (T, 263) → (1, T, 263)

        latent = self.model(x)  # (1, 256)
        return latent.squeeze(0).cpu().numpy()

    def encode_batch(self, features_list: list) -> np.ndarray:
        """여러 모션을 한번에 인코딩."""
        latents = [self.encode(f) for f in features_list]
        return np.stack(latents, axis=0)


class TMRMotionEncoder(nn.Module):
    """TMR motion encoder 구조 재현.

    원본 TMR 코드의 ACTORStyleEncoder를 PyTorch만으로 재구성.
    구조:
        x ∈ ℝ^(T×263)
            ↓ projection (Linear)
        x ∈ ℝ^(T×256)
            ↓ prepend tokens (mu, logvar)
        x ∈ ℝ^((T+2)×256)
            ↓ Transformer Encoder
        x ∈ ℝ^((T+2)×256)
            ↓ take first token (mu)
        latent ∈ ℝ^256
    """

    def __init__(
        self,
        input_dim: int = 263,
        latent_dim: int = 256,
        ff_dim: int = 1024,
        n_heads: int = 4,
        n_layers: int = 6,
    ):
        super().__init__()

        # 263 → 256 입력 projection
        self.projection = nn.Linear(input_dim, latent_dim)

        # 학습 가능한 special tokens (mu, logvar용)
        self.tokens = nn.Parameter(torch.randn(2, latent_dim))

        # PositionalEncoding (원본 TMR ACTORStyleEncoder는 batch_first=True이나 우리는 T,B,D 순서 사용 → batch_first=False)
        self.sequence_pos_encoding = PositionalEncoding(
            latent_dim, dropout=0.1, batch_first=False, max_len=5000
        )

        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=latent_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=0.1,
            activation='gelu',
            batch_first=False,  # TMR은 (T, B, D) 순서 사용
            norm_first=False,
        )
        self.seqTransEncoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=n_layers,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, 263) 입력 특징

        Returns:
            latent: (B, 256) 잠재벡터 (mu)
        """
        B, T, _ = x.shape

        # 1. 263 → 256 projection
        x = self.projection(x)  # (B, T, 256)

        # 2. (B, T, 256) → (T, B, 256) for transformer
        x = x.permute(1, 0, 2)

        # 3. tokens 추가: tokens[0]=mu, tokens[1]=logvar
        # tokens: (2, 256) → (2, B, 256)
        tokens = self.tokens[:, None, :].expand(-1, B, -1)
        x = torch.cat([tokens, x], dim=0)  # (T+2, B, 256)

        # PE 적용 (tokens prepend 후, transformer 전)
        x = self.sequence_pos_encoding(x)  # (T+2, B, 256)

        # 4. Transformer Encoder
        x = self.seqTransEncoder(x)  # (T+2, B, 256)

        # 5. mu 토큰만 반환 (첫 번째 토큰)
        mu = x[0]  # (B, 256)
        return mu
