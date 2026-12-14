"""파일 입출력 유틸리티.

pickle, yaml, numpy 파일을 다루는 공통 함수들을 모아둔 곳.
"""
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from omegaconf import DictConfig, OmegaConf


def load_config(config_path: str = "./config.yaml") -> DictConfig:
    """config.yaml을 OmegaConf 객체로 로드.

    OmegaConf를 쓰는 이유: dict처럼 cfg['models']['tmr']로도 쓰고,
    cfg.models.tmr 처럼 점 표기법으로도 쓸 수 있어 편함.
    """
    cfg = OmegaConf.load(config_path)
    return cfg


def save_pickle(obj: Any, path: str) -> None:
    """객체를 pickle로 저장. 부모 디렉토리는 자동 생성."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: str) -> Any:
    """pickle 파일 로드."""
    with open(path, "rb") as f:
        return pickle.load(f)


def save_npy(array: np.ndarray, path: str) -> None:
    """NumPy 배열 저장."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)


def load_npy(path: str) -> np.ndarray:
    """NumPy 배열 로드."""
    return np.load(path, allow_pickle=True)


def list_motion_files(motions_dir: str) -> list:
    """data/motions/ 폴더의 모든 모션 파일 경로를 반환.

    지원 확장자: .npy, .npz
    """
    motions_dir = Path(motions_dir)
    files = []
    for ext in ["*.npy", "*.npz"]:
        files.extend(motions_dir.glob(ext))
    return sorted(files)


def get_device(device_spec: str = "auto") -> str:
    """device 설정. 'auto'면 GPU 가능 여부에 따라 자동 결정."""
    import torch

    if device_spec == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device_spec
