"""
HumanML3D의 263차원 특징 파일들을 TMR motion encoder로 인코딩해서
256차원 잠재벡터 DB를 구축한다.

사용 예:
    python tools/build_database.py \
        --feature_dir data/humanml3d/new_joint_vecs \
        --split_file data/humanml3d/all.txt \
        --mean_file data/humanml3d/Mean.npy \
        --std_file data/humanml3d/Std.npy \
        --output data/humanml3d_db.pt \
        --exclude_mirror

산출물 (data/humanml3d_db.pt):
    {
        'vectors': torch.FloatTensor (N, 256),  # 단위벡터로 미리 정규화
        'ids': List[str] (길이 N),               # 모션 ID
        'meta': {                                # 재현 가능성용 메타데이터
            'feature_dim': 263,
            'latent_dim': 256,
            'fps': 20,
            'exclude_mirror': bool,
            'total_processed': N,
            'total_skipped': dict,
        }
    }
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modules.motion_encoder import MotionEncoder


def load_split_ids(split_file: Path, exclude_mirror: bool) -> List[str]:
    """split 파일에서 모션 ID 리스트를 읽는다.

    HumanML3D의 ID 규약:
      - 원본:   '000000', '000001', ...
      - 미러:   'M000000', 'M000001', ...  (좌우 반전)
    """
    with open(split_file, "r") as f:
        ids = [line.strip() for line in f if line.strip()]

    if exclude_mirror:
        ids = [i for i in ids if not i.startswith("M")]

    return ids


def encode_motion(
    encoder: MotionEncoder,
    feature: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    """HumanML3D (T, 263) 특징을 정규화해 잠재벡터를 얻는다.

    `device`는 기존 호출 호환용이다. 인코더가 배치 축과 장치 이동을 처리한다.
    """
    normalized_features = ((feature - mean) / (std + 1e-8)).astype(np.float32)
    embedding = encoder.encode(normalized_features)
    if isinstance(embedding, np.ndarray):
        embedding = torch.from_numpy(embedding)
    return embedding.detach().float().reshape(-1).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature_dir", type=Path, required=True,
                        help="HumanML3D new_joint_vecs 디렉토리")
    parser.add_argument("--split_file", type=Path, required=True,
                        help="처리할 모션 ID 리스트 (예: all.txt)")
    parser.add_argument("--mean_file", type=Path, required=True,
                        help="HumanML3D Mean.npy")
    parser.add_argument("--std_file", type=Path, required=True,
                        help="HumanML3D Std.npy")
    parser.add_argument("--output", type=Path, required=True,
                        help="출력 DB 경로 (.pt)")
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT / "assets/tmr/motion_encoder.pt",
                        help="TMR motion encoder 가중치")
    parser.add_argument("--exclude_mirror", action="store_true",
                        help="좌우 반전 augmentation (M*) 제외")
    parser.add_argument("--min_frames", type=int, default=20,
                        help="너무 짧은 모션 제외 (default: 1초)")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[build_db] device = {device}")

    # 1. 정규화 통계 로드
    mean = np.load(args.mean_file)
    std = np.load(args.std_file)
    assert mean.shape == (263,), f"Mean shape {mean.shape}, 263 기대"
    assert std.shape == (263,), f"Std shape {std.shape}, 263 기대"

    # 2. 인코더 로드 (mock=False — 진짜 가중치 사용)
    print(f"[build_db] loading encoder from {args.checkpoint}")
    encoder = MotionEncoder(
        checkpoint_path=str(args.checkpoint),
        device=str(device),
        mock=False,
    )

    # 3. 처리할 ID 목록 결정
    ids = load_split_ids(args.split_file, exclude_mirror=args.exclude_mirror)
    print(f"[build_db] candidate motions: {len(ids)} "
          f"(exclude_mirror={args.exclude_mirror})")

    # 4. 각 모션 인코딩
    vectors = []
    valid_ids = []
    skipped = {"missing": 0, "too_short": 0, "shape_mismatch": 0, "error": 0}
    t0 = time.time()

    for mid in tqdm(ids, desc="encoding"):
        fpath = args.feature_dir / f"{mid}.npy"
        if not fpath.exists():
            skipped["missing"] += 1
            continue

        try:
            feature = np.load(fpath)  # (T, 263)
            if feature.ndim != 2 or feature.shape[1] != 263:
                skipped["shape_mismatch"] += 1
                continue
            if feature.shape[0] < args.min_frames:
                skipped["too_short"] += 1
                continue

            z = encode_motion(encoder, feature, mean, std, device)
            # 단위벡터로 정규화 — retrieval시 dot product = cosine
            z = z / (z.norm() + 1e-8)

            vectors.append(z)
            valid_ids.append(mid)
        except Exception as e:
            skipped["error"] += 1
            tqdm.write(f"[skip {mid}] {type(e).__name__}: {e}")

    elapsed = time.time() - t0

    if not vectors:
        raise SystemExit(f"No motions encoded from {args.split_file}. Skipped: {skipped}")
    vectors_tensor = torch.stack(vectors, dim=0)  # (N, 256)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "vectors": vectors_tensor,
        "ids": valid_ids,
        "meta": {
            "feature_dim": 263,
            "latent_dim": int(vectors_tensor.shape[1]),
            "fps": 20,
            "exclude_mirror": args.exclude_mirror,
            "total_processed": len(valid_ids),
            "total_skipped": skipped,
            "encoder_checkpoint": str(args.checkpoint),
            "build_time_seconds": elapsed,
        },
    }, args.output)

    # 6. 리포트
    print()
    print(f"[build_db] DONE in {elapsed/60:.1f} min")
    print(f"[build_db] saved: {args.output}")
    print(f"[build_db] vectors shape: {tuple(vectors_tensor.shape)}")
    print(f"[build_db] skipped: {skipped}")


if __name__ == "__main__":
    main()
