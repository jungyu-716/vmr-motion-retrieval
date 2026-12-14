"""Evaluate cosine retrieval between a query vector DB and a gallery vector DB."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline.retrieval import MotionDatabase
from src.utils.io import load_config


def _load_database(path: Path) -> MotionDatabase:
    if not path.exists():
        raise FileNotFoundError(f"Database not found: {path}")
    return MotionDatabase.load(path)


def load_pair_mapping(path: Path | None, query_ids: list[str]) -> dict[str, str]:
    """Load ``query_id -> gallery_id`` JSON or use equal IDs by default."""
    if path is None:
        return {query_id: query_id for query_id in query_ids}
    with path.open("r", encoding="utf-8") as handle:
        mapping = json.load(handle)
    if not isinstance(mapping, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in mapping.items()
    ):
        raise ValueError("Pair mapping must be a JSON object of string IDs.")
    return mapping


def evaluate_paired_retrieval(
    query_db: MotionDatabase,
    gallery_db: MotionDatabase,
    pairs: dict[str, str],
    k_values: tuple[int, ...] = (1, 5, 10),
) -> dict:
    query_index = {motion_id: i for i, motion_id in enumerate(query_db.ids)}
    gallery_ids = set(gallery_db.ids)
    ranks: list[int] = []
    missing_queries: list[str] = []
    missing_targets: list[str] = []

    for query_id, target_id in pairs.items():
        if query_id not in query_index:
            missing_queries.append(query_id)
            continue
        if target_id not in gallery_ids:
            missing_targets.append(target_id)
            continue
        results = gallery_db.search(
            np.asarray(query_db.vectors[query_index[query_id]]),
            top_k=len(gallery_db),
            normalize_score=False,
        )
        ranked_ids = [motion_id for motion_id, _ in results]
        ranks.append(ranked_ids.index(target_id) + 1)

    if not ranks:
        raise ValueError("No valid query-target pairs were available for evaluation.")

    rank_array = np.asarray(ranks)
    metrics = {
        "num_queries": int(rank_array.size),
        "median_rank": float(np.median(rank_array)),
        "mean_rank": float(np.mean(rank_array)),
    }
    for k in k_values:
        metrics[f"R@{k}"] = float(np.mean(rank_array <= k))
    return {
        "metrics": metrics,
        "missing_queries": sorted(set(missing_queries)),
        "missing_targets": sorted(set(missing_targets)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="./config.yaml",
                        help="Legacy config used only when --gallery_db is omitted")
    parser.add_argument("--gallery_db", type=Path, default=None)
    parser.add_argument(
        "--query_db",
        type=Path,
        default=None,
        help="Vectors reconstructed independently from rendered/query videos",
    )
    parser.add_argument("--pairs", type=Path, default=None)
    parser.add_argument("--identity_check", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    if args.identity_check and args.query_db is not None:
        parser.error("--identity_check cannot be combined with --query_db.")
    if not args.identity_check and args.query_db is None:
        parser.error("--query_db is required for paired evaluation. "
                     "Use --identity_check to check a gallery against itself.")

    gallery_path = args.gallery_db
    if gallery_path is None:
        if not Path(args.config).is_file():
            parser.error(f"Provide --gallery_db or a config with paths.database. Missing: {args.config}")
        gallery_path = Path(load_config(args.config).paths.database)
    gallery = _load_database(gallery_path)

    if args.identity_check:
        query = gallery
        protocol = "identity_sanity_check"
        print("Identity check uses gallery vectors as queries.")
    else:
        query = _load_database(args.query_db)
        protocol = "paired_reconstructed_query_to_original_gallery"

    pairs = load_pair_mapping(args.pairs, query.ids)
    result = evaluate_paired_retrieval(query, gallery, pairs)
    result["protocol"] = protocol
    result["query_db"] = str(args.query_db or gallery_path)
    result["gallery_db"] = str(gallery_path)

    print(f"protocol: {protocol}")
    print(f"queries: {result['metrics']['num_queries']}")
    for k in (1, 5, 10):
        print(f"R@{k}: {result['metrics'][f'R@{k}']:.4f}")
    print(f"median rank: {result['metrics']['median_rank']:.2f}")
    print(f"mean rank: {result['metrics']['mean_rank']:.2f}")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
        print(f"saved: {args.output}")


if __name__ == "__main__":
    main()
