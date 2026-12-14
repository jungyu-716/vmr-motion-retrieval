"""코사인 유사도 기반 검색.

VMR 논문 Sec 3.4. 256차원 잠재벡터 공간에서 코사인 유사도로 Top-K 매칭.

수식 (논문 Eq. 1):
    s_i = (z_q · z_i^db) / (||z_q|| * ||z_i^db||)

이후 [-1, 1] → [0, 1]로 정규화: (s_i + 1) / 2
"""
import pickle
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


class MotionDatabase:
    """잠재벡터 데이터베이스 + 검색 인터페이스.

    사용법:
        db = MotionDatabase()
        db.add("dance_001", latent_vector_256d)
        db.add("walk_002", latent_vector_256d)
        ...
        results = db.search(query_latent, top_k=10)
        # [(motion_id, score), ...]
    """

    def __init__(self):
        self.ids: List[str] = []
        self.vectors: List[np.ndarray] = []
        self.metadata: List[Dict] = []
        self._matrix_cache: np.ndarray = None

    def add(
        self,
        motion_id: str,
        latent: np.ndarray,
        metadata: Dict = None,
    ) -> None:
        """모션 하나를 DB에 추가.

        Args:
            motion_id: 고유 ID (파일명 등)
            latent: (256,) 잠재벡터
            metadata: 부가 정보 (원본 파일 경로, 길이 등)
        """
        assert latent.ndim == 1, f"1D 벡터 필요. 현재 shape: {latent.shape}"
        self.ids.append(motion_id)
        self.vectors.append(latent.astype(np.float32))
        self.metadata.append(metadata or {})
        self._matrix_cache = None  # 캐시 무효화

    def __len__(self) -> int:
        return len(self.ids)

    def _build_matrix(self) -> np.ndarray:
        """벡터 리스트를 (N, D) 행렬로 변환 + 정규화. 캐싱."""
        if self._matrix_cache is None:
            matrix = np.stack(self.vectors, axis=0)  # (N, 256)
            # 행 단위 L2 정규화 (코사인 유사도 = 정규화 후 dot product)
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            self._matrix_cache = matrix / (norms + 1e-8)
        return self._matrix_cache

    def search(
        self,
        query: np.ndarray,
        top_k: int = 10,
        normalize_score: bool = True,
    ) -> List[Tuple[str, float]]:
        """쿼리 벡터로 Top-K 검색.

        Args:
            query: (256,) 쿼리 잠재벡터
            top_k: 반환할 결과 개수
            normalize_score: True면 [-1, 1] → [0, 1] 정규화

        Returns:
            results: [(motion_id, score), ...] — score 내림차순
        """
        if len(self) == 0:
            return []

        # 쿼리 정규화
        q_norm = query / (np.linalg.norm(query) + 1e-8)

        # DB와 dot product (= 코사인 유사도)
        db_matrix = self._build_matrix()  # (N, 256)
        similarities = db_matrix @ q_norm  # (N,)

        # 정규화
        if normalize_score:
            similarities = (similarities + 1) / 2  # [-1, 1] → [0, 1]

        # Top-K
        k = min(top_k, len(self))
        top_indices = np.argpartition(-similarities, k - 1)[:k]
        top_indices = top_indices[np.argsort(-similarities[top_indices])]

        return [
            (self.ids[i], float(similarities[i])) for i in top_indices
        ]

    def to_dict(self) -> dict:
        """직렬화용 dict 변환 (pickle 저장 시 사용)."""
        return {
            "ids": self.ids,
            "vectors": self.vectors,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "MotionDatabase":
        """dict에서 복원."""
        db = cls()
        db.ids = list(data["ids"])
        vectors = data["vectors"]
        if hasattr(vectors, "detach"):
            vectors = vectors.detach().cpu().numpy()
        db.vectors = [np.asarray(vector, dtype=np.float32) for vector in vectors]
        db.metadata = data.get("metadata", [{}] * len(db.ids))
        return db

    @classmethod
    def load(cls, path: str | Path) -> "MotionDatabase":
        """Load either the legacy pickle DB or the canonical Torch ``.pt`` DB."""
        path = Path(path)
        if path.suffix.lower() in {".pt", ".pth"}:
            import torch

            data = torch.load(path, map_location="cpu", weights_only=False)
        else:
            with path.open("rb") as handle:
                data = pickle.load(handle)
        return cls.from_dict(data)
