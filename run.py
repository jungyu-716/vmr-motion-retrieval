"""Command-line inference for the packaged VMR models."""

from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import shlex
import sys
import time


ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_motion(path: Path, fps: float = 20.0):
    import numpy as np
    from src.pipeline.humanml3d_adapter import nearest_resample, validate_body_joints

    value = np.load(path, allow_pickle=True)
    if isinstance(value, np.ndarray) and value.dtype == object:
        value = value.item()
    if isinstance(value, dict):
        if "joints" not in value:
            raise ValueError("Input must contain Cartesian joints, not SMPL rotations. Use tools/smpl_fk.py first.")
        fps = float(value.get("fps", fps))
        value = value["joints"]
    joints = validate_body_joints(value)
    return nearest_resample(joints, fps, 20.0), fps


def select_device(requested: str) -> str:
    import torch
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Install the CUDA build of PyTorch, or use --device cpu.")
    return requested


def require_runtime_assets(model: str) -> None:
    required = ["assets/gallery/ann_index.npz", "assets/gallery/gallery_sequences.npy",
                "assets/gallery/gallery_manifest.json"] if model != "cosine" else []
    if model in ("d20", "cosine"):
        required.extend(["assets/tmr/motion_encoder.pt", "assets/tmr/database.pt",
                         "references/HumanML3D/tgt_offsets.npy",
                         "references/HumanML3D/HumanML3D/Mean.npy",
                         "references/HumanML3D/HumanML3D/Std.npy"])
    if model == "d20":
        required.extend(["assets/gallery/gallery_keys.npz", "assets/tmr/salient_cell_index.npz"])
    missing = [name for name in required if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(
            "Runtime assets are required for this model. "
            "Run 'python tools/import_assets.py --source PATH_TO_EXISTING_PACKAGE'. "
            f"See docs/INSTALL.md. First missing file: {missing[0]}"
        )


def search(model: str, joints, device: str, top_k: int):
    if model == "u6":
        from src.pipeline.ann_tensor_dtw import FinalANNDTWIndex
        engine = FinalANNDTWIndex.from_release(ROOT / "releases/u6/manifest.json", device=device)
        rows, diagnostics = engine.search(joints, top_k=top_k)
        return [asdict(row) for row in rows], diagnostics
    if model == "d20":
        from src.event_retrieval.router import CorrectedEventRouter
        release = json.loads((ROOT / "releases/d20/manifest.json").read_text(encoding="utf-8"))
        parameters = release["fixed_method"]
        engine = CorrectedEventRouter(
            root=ROOT, release_manifest=ROOT / release["deployment"]["base_release"]["path"],
            device=device, uncertainty_threshold=parameters["legacy_margin_threshold"],
            full_distance_threshold=parameters["full_top1_distance_threshold"],
        )
        rows, diagnostics = engine.search(joints, top_k=top_k)
        diagnostics.pop("full_results", None)
        return [asdict(row) for row in rows], diagnostics
    import numpy as np
    from src.modules.motion_encoder import MotionEncoder
    from src.pipeline.humanml3d_adapter import extract_tmr_features
    from src.pipeline.retrieval import MotionDatabase
    features, _ = extract_tmr_features(joints, original_fps=20.0, target_fps=20.0)
    encoder = MotionEncoder(str(ROOT / "assets/tmr/motion_encoder.pt"), device=device, mock=False)
    database = MotionDatabase.load(ROOT / "assets/tmr/database.pt")
    latent = encoder.encode(features)
    if not np.isfinite(latent).all():
        raise RuntimeError("Encoder returned non-finite values")
    rows = database.search(latent, top_k=top_k, normalize_score=False)
    return [{"motion_id": row[0], "rank": rank, "cosine_similarity": float(row[1])}
            for rank, row in enumerate(rows, 1)], {
                "model_id": "TMR-cosine", "gallery_count": len(database.ids),
                "score_semantics": "higher cosine similarity is better; not a probability"}


def main() -> None:
    parser = argparse.ArgumentParser(description="VMR motion retrieval from 20-fps Cartesian body joints.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    query = subparsers.add_parser("query", help="Search the locally prepared gallery")
    query.add_argument("--motion", type=Path, required=True, help="NPY array (T,22,3) or dictionary with joints and fps")
    query.add_argument("--model", choices=("u6", "d20", "cosine"), default="d20")
    query.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    query.add_argument("--fps", type=float, default=20.0)
    query.add_argument("--top-k", type=int, default=10)
    query.add_argument("--threads", type=int, default=4)
    query.add_argument("--output", type=Path)
    check = subparsers.add_parser("check", help="Verify source and local runtime file hashes")
    check.add_argument("--code-only", action="store_true")
    args = parser.parse_args()
    if args.command == "check":
        from tools.check_package import check_package
        print(json.dumps(check_package(ROOT, code_only=args.code_only), ensure_ascii=False, indent=2))
        return
    if not 1 <= args.top_k <= 100:
        parser.error("--top-k must be between 1 and 100")
    if args.threads < 1 or args.fps <= 0:
        parser.error("--threads and --fps must be positive")
    require_runtime_assets(args.model)
    import torch
    torch.set_num_threads(args.threads)
    torch.manual_seed(20260901)
    device = select_device(args.device)
    input_path = args.motion.expanduser().resolve()
    joints, original_fps = load_motion(input_path, args.fps)
    started = time.perf_counter()
    with redirect_stdout(sys.stderr):
        rows, diagnostics = search(args.model, joints, device, args.top_k)
    payload = {
        "model_id": diagnostics["model_id"], "command": shlex.join([sys.executable, *sys.argv]),
        "query": {"path": str(input_path), "sha256": sha256(input_path),
                  "original_fps": original_fps, "processed_fps": 20.0, "shape": list(joints.shape)},
        "device": device, "results": rows, "diagnostics": diagnostics,
        "load_and_search_seconds": time.perf_counter() - started,
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as error:
        raise SystemExit(str(error)) from error
