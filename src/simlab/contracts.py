"""유사도 실험의 공통 데이터 계약."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Protocol, Set

import numpy as np


Repr = Dict[str, Any]


@dataclass
class ReprStore:
    """모든 유사도 구현이 공유하는 고정 표현 저장소."""

    ids: List[str]
    fixed: Dict[str, np.ndarray]
    ragged: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    meta: Dict[str, Any] = field(default_factory=dict)
    _index: Dict[str, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Representation store contains duplicate IDs.")
        self._index = {motion_id: index for index, motion_id in enumerate(self.ids)}
        for key, value in self.fixed.items():
            array = np.asarray(value)
            if array.ndim < 2 or array.shape[0] != len(self.ids):
                raise ValueError(
                    f"fixed['{key}'] first dimension must equal len(ids): {array.shape}"
                )
            if not np.isfinite(array).all():
                raise ValueError(f"fixed['{key}'] contains NaN or Inf values.")
            self.fixed[key] = (
                array if np.issubdtype(array.dtype, np.floating)
                else array.astype(np.float32)
            )
        for key, values in self.ragged.items():
            if len(values) != len(self.ids):
                raise ValueError(
                    f"ragged['{key}'] length must equal len(ids): {len(values)}"
                )
            checked = []
            for index, value in enumerate(values):
                array = np.asarray(value)
                if not np.isfinite(array).all():
                    raise ValueError(f"ragged['{key}'][{index}] contains NaN or Inf.")
                checked.append(
                    array if np.issubdtype(array.dtype, np.floating)
                    else array.astype(np.float32)
                )
            self.ragged[key] = checked

    def __len__(self) -> int:
        return len(self.ids)

    def __contains__(self, motion_id: str) -> bool:
        return motion_id in self._index

    def index_of(self, motion_id: str) -> int:
        return self._index[motion_id]

    def get(self, key: str, index: int) -> np.ndarray:
        if key in self.fixed:
            return self.fixed[key][index]
        if key in self.ragged:
            return self.ragged[key][index]
        raise KeyError(key)

    def has(self, key: str) -> bool:
        return key in self.fixed or key in self.ragged

    def repr_at(self, index: int) -> Repr:
        result: Repr = {key: value[index] for key, value in self.fixed.items()}
        result.update({key: value[index] for key, value in self.ragged.items()})
        return result

    def subset(self, indices: List[int]) -> "ReprStore":
        return ReprStore(
            ids=[self.ids[index] for index in indices],
            fixed={key: value[indices] for key, value in self.fixed.items()},
            ragged={key: [value[index] for index in indices] for key, value in self.ragged.items()},
            meta=dict(self.meta),
        )


@dataclass(frozen=True)
class Probe:
    """한 query의 정답과 검색 제외 대상을 명시한다."""

    qid: str
    query_index: int
    positives: Set[int]
    exclude: Set[int]
    group: str
    repr: Repr | None = None
    transform: str = "identity"


class Similarity(Protocol):
    """멀티모달 확장을 위한 공통 similarity 계약."""

    name: str
    requires: frozenset[str]
    params: Dict[str, Any]

    def prepare(self, db: ReprStore, device: Any = None) -> None: ...

    def score_reprs(
        self,
        queries: List[Repr],
        db: ReprStore,
        chunk: int = 4096,
    ) -> Any: ...
