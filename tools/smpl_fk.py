"""Convert GVHMR SMPL axis-angle output to 22 Cartesian body joints.

SAM3D hand fitting and SMPL-H hand fusion are intentionally outside the
project scope.  This script accepts the 24-pose SMPL representation emitted by
GVHMR and returns only the 22 body joints required by HumanML3D/TMR.

Example:
    python tools/smpl_fk.py \
        --input data/motions/gvhmr_query.npy \
        --smpl_model_dir /path/to/body_models \
        --model_type smpl \
        --output data/motions/gvhmr_query_joints.npy
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import smplx
import torch


def slice_body_pose(smpl_params: np.ndarray) -> np.ndarray:
    """Return SMPL's 23 non-root body rotations as ``(T, 69)``."""
    params = np.asarray(smpl_params)
    if params.ndim != 3 or params.shape[1] < 24 or params.shape[2] != 3:
        raise ValueError(
            "GVHMR SMPL pose must have shape (T, >=24, 3); "
            f"received {params.shape}."
        )
    return params[:, 1:24].reshape(params.shape[0], 69).astype(np.float32)


def _load_input(path: str) -> dict:
    data = np.load(path, allow_pickle=True)
    if isinstance(data, np.ndarray) and data.dtype == object:
        data = data.item()
    if not isinstance(data, dict):
        raise ValueError("Expected a dictionary-style GVHMR .npy output.")
    required = {"smpl_params", "global_orient", "transl", "betas"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"GVHMR output is missing keys: {sorted(missing)}")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument(
        "--smpl_model_dir",
        required=True,
        help="Directory containing the SMPL model files",
    )
    parser.add_argument(
        "--model_type",
        default="smpl",
        choices=["smpl"],
        help="Only body-only SMPL is supported; SAM3D/SMPL-H is excluded",
    )
    parser.add_argument("--gender", default="neutral", choices=["neutral", "male", "female"])
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    data = _load_input(args.input)
    smpl_params = np.asarray(data["smpl_params"])
    body_pose_np = slice_body_pose(smpl_params)
    frame_count = smpl_params.shape[0]

    global_orient = np.asarray(data["global_orient"], dtype=np.float32)
    translation = np.asarray(data["transl"], dtype=np.float32)
    betas = np.asarray(data["betas"], dtype=np.float32)
    if global_orient.shape != (frame_count, 3):
        raise ValueError(f"global_orient must be (T,3), received {global_orient.shape}")
    if translation.shape != (frame_count, 3):
        raise ValueError(f"transl must be (T,3), received {translation.shape}")
    if betas.ndim == 1:
        betas = np.repeat(betas[None, :], frame_count, axis=0)
    elif betas.shape[0] == 1:
        betas = np.repeat(betas, frame_count, axis=0)
    if betas.ndim != 2 or betas.shape[0] != frame_count:
        raise ValueError(f"betas must be (10,), (1,10), or (T,10); received {betas.shape}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = smplx.create(
        args.smpl_model_dir,
        model_type="smpl",
        gender=args.gender,
        num_betas=betas.shape[1],
        batch_size=frame_count,
    ).to(device)

    tensor = lambda value: torch.as_tensor(value, dtype=torch.float32, device=device)
    with torch.no_grad():
        output = model(
            global_orient=tensor(global_orient),
            body_pose=tensor(body_pose_np),
            transl=tensor(translation),
            betas=tensor(betas),
            return_verts=False,
        )

    joints = output.joints[:, :22].detach().cpu().numpy().astype(np.float32)
    if joints.shape != (frame_count, 22, 3) or not np.isfinite(joints).all():
        raise RuntimeError(f"SMPL FK returned invalid joints: {joints.shape}")

    result = {
        "joints": joints,
        "fps": int(data.get("fps", 30)),
        "source": f"{data.get('source', 'gvhmr')}+smpl_fk_body22",
        "num_frames": frame_count,
        "hands_used": False,
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, result, allow_pickle=True)
    print(f"saved {output_path}: joints={joints.shape}, fps={result['fps']}, hands_used=False")


if __name__ == "__main__":
    main()
