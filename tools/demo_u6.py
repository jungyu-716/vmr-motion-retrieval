"""Run U6 on a small synthetic joint gallery on CPU."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.event_retrieval.ivf_reference import IVFConfig, SphericalIVFFlat
from src.pipeline.ann_tensor_dtw import FinalANNDTWIndex, _frame_tokens, _pose_compatibility, _sequence
from src.simlab.canonical import canonicalize_joints


def identity_example(config: IVFConfig) -> tuple[list[str], np.ndarray, np.ndarray]:
    generator = np.random.default_rng(config.seed)
    motion_ids = [f"synthetic_{index:02d}" for index in range(12)]
    frame_count = 40

    # An artificial pose with a defined hip and shoulder direction. The random
    # frame displacements vary across motions and have no action labels.
    rest_pose = generator.normal(size=(22, 3)).astype(np.float32)
    rest_pose[[1, 2, 16, 17], 0] = [0.2, -0.2, 0.4, -0.4]
    frame_displacements = generator.normal(
        scale=0.04, size=(len(motion_ids), frame_count, 22, 3)
    ).astype(np.float32)
    gallery_joints = rest_pose + np.cumsum(frame_displacements, axis=1)
    return motion_ids, gallery_joints, gallery_joints[3]


def arm_motion(progress: np.ndarray, turn: float, *, left: bool) -> np.ndarray:
    """Animate one arm on an artificial, Y-up 22-joint body."""
    rest_pose = np.array([
        [0, 1, 0], [-.12, 1, 0], [.12, 1, 0], [0, 1.12, 0],
        [-.12, .55, 0], [.12, .55, 0], [0, 1.25, 0],
        [-.12, .12, 0], [.12, .12, 0], [0, 1.37, 0],
        [-.12, .08, .14], [.12, .08, .14], [0, 1.52, 0],
        [-.09, 1.43, 0], [.09, 1.43, 0], [0, 1.68, 0],
        [-.22, 1.43, 0], [.22, 1.43, 0], [-.22, 1.16, 0],
        [.22, 1.16, 0], [-.22, .91, 0], [.22, .91, 0],
    ], dtype=np.float32)
    joints = np.repeat(rest_pose[None], len(progress), axis=0)
    shoulder, elbow, wrist = (16, 18, 20) if left else (17, 19, 21)
    angle = turn * progress
    direction = np.stack([
        (-1.0 if left else 1.0) * np.sin(angle),
        -np.cos(angle),
        np.zeros_like(angle),
    ], axis=-1)
    joints[:, elbow] = joints[:, shoulder] + 0.27 * direction
    joints[:, wrist] = joints[:, elbow] + 0.25 * direction
    return joints


def temporal_example() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Use equal pose sets in opposite orders and a slower-starting query."""
    gallery_time = np.linspace(0, 1, 51, dtype=np.float32)
    lift = arm_motion(gallery_time, 2.4, left=False)
    # Reversal preserves the six sampled poses when the frame count is 51.
    motions = [lift, lift[::-1]]
    motion_ids = ["arm_lift", "arm_lower"]
    for index, turn in enumerate(np.linspace(0.3, 2.0, 10)):
        motions.append(arm_motion(gallery_time, float(turn), left=True))
        motion_ids.append(f"left_arm_{index:02d}")
    query_time = np.linspace(0, 1, 61, dtype=np.float32)
    query_joints = arm_motion(query_time ** 1.35, 2.4, left=False)
    return motion_ids, np.stack(motions), query_joints


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("identity", "temporal"), default="identity")
    args = parser.parse_args()
    torch.set_num_threads(4)
    config = IVFConfig()
    if args.scenario == "temporal":
        motion_ids, gallery_joints, query_joints = temporal_example()
        query_id = "slower_start_arm_lift"
        protocol = "synthetic_temporal_order_demo"
    else:
        motion_ids, gallery_joints, query_joints = identity_example(config)
        query_id = "synthetic_03"
        protocol = "synthetic_identity_sanity_check"
    canonical_gallery = [canonicalize_joints(joints) for joints in gallery_joints]
    gallery_tokens = np.stack([_frame_tokens(joints) for joints in canonical_gallery])
    gallery_sequences = np.stack([_sequence(joints) for joints in canonical_gallery])
    device = torch.device("cpu")
    # U6's 64 IVF clusters need at least 64 token rows. Twelve clips supply 72.
    ivf = SphericalIVFFlat(config).fit(gallery_tokens.reshape(-1, 66), device=device)
    index = FinalANNDTWIndex(
        ids=motion_ids, tokens=gallery_tokens, centroids=ivf.centroids, members=ivf.members,
        sequences=gallery_sequences, device=device,
    )

    results, diagnostics = index.search(
        query_joints, top_k=len(motion_ids) if args.scenario == "temporal" else 3,
    )
    report = {
        "experiment_id": f"u6_synthetic_{args.scenario}_demo",
        "protocol": protocol,
        "device": str(device),
        "seed": config.seed,
        "query_id": query_id,
        "query_shape": list(query_joints.shape),
        "assumed_fps": 20,
        "results": [asdict(result) for result in results[:3]],
        "diagnostics": diagnostics,
    }
    if args.scenario == "temporal":
        query_tokens = _frame_tokens(canonicalize_joints(query_joints))
        coarse_scores = _pose_compatibility(query_tokens, gallery_tokens)
        by_id = {result.motion_id: result for result in results}
        report["order_comparison"] = [
            {**asdict(by_id[motion_id]), "pose_coverage": float(coarse_scores[index])}
            for index, motion_id in enumerate(motion_ids[:2])
        ]
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
