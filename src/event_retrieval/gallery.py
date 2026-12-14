"""Portable gallery loading and selected-key index construction."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from src.event_retrieval.ivf_reference import IVFConfig, SphericalIVFFlat, ann_motion_candidates, raw_joint_frame_tokens, row_unit
from src.event_retrieval.representations import cached_salient_tokens, keyframe_positions, sequence
from src.event_retrieval.coverage import CoverageANN, gather_keys, retrieval_indices
from src.event_retrieval.selected_keys import select_batch
from src.simlab.canonical import canonicalize_joints

ROOT = Path(__file__).resolve().parents[2]
CURRENT = ROOT / "assets/gallery"
KEY_CACHE = CURRENT
SEED = 20260904

def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

class Gallery:
    def __init__(self, ids):
        manifest = read(CURRENT / "gallery_manifest.json")
        self.full_ids = manifest["ids"]
        lookup = {m: i for i, m in enumerate(self.full_ids)}
        self.indices = np.asarray([lookup[m] for m in ids])
        self.ids = ids
        self.paths = {v["id"]: ROOT / v["path"] for v in manifest["sources"]}
        self.source_hashes = {v["id"]: v["sha256"] for v in manifest["sources"]}
        source = np.load(CURRENT / "ann_index.npz")
        self.uniform = source["tokens"][self.indices]
        cell = np.load(ROOT / "assets/tmr/salient_cell_index.npz")
        cl = {str(v): i for i, v in enumerate(cell["ids"])}
        ci = [cl[mid] for mid in ids]
        self.salient = cached_salient_tokens(cell["vectors"][ci])
        self.positions = cell["positions"][ci]
        db = torch.load(ROOT / "assets/tmr/database.pt", map_location="cpu", weights_only=False)
        dl = {str(v): i for i, v in enumerate(db["ids"])}
        self.vectors = row_unit(np.asarray(db["vectors"], dtype=np.float32)[[dl[mid] for mid in ids]])
        self.old_sequences = np.load(CURRENT / "gallery_sequences.npy", mmap_mode="r")
        self.balanced = {}
        self.checked_sources = {}
        sampled = np.random.default_rng(SEED).choice(len(ids), min(20, len(ids)), replace=False)
        self.cache_error = 0.0
        for i in sampled:
            joints = self.load(int(i))
            actual = raw_joint_frame_tokens(canonicalize_joints(joints), self.positions[i])
            self.cache_error = max(self.cache_error, float(np.max(np.abs(actual - self.salient[i]))))
        if self.cache_error > 2e-5:
            raise RuntimeError("Salient cached landmark recovery failed parity")
        self.indexes = {}

    def load(self, index):
        mid = self.ids[index]
        p = self.paths[mid]
        if mid not in self.checked_sources:
            actual = sha(p)
            if actual != self.source_hashes[mid]:
                raise RuntimeError("Gallery source changed")
            self.checked_sources[mid] = actual
        return np.load(p)

    def array(self, indices, rep):
        if rep == "legacy":
            return np.array(self.old_sequences[self.indices[indices]])
        for i in indices:
            if int(i) not in self.balanced:
                self.balanced[int(i)] = sequence(self.load(int(i)), "balanced")
        return np.stack([self.balanced[int(i)] for i in indices])

    def coarse(self, joints, selector, excluded):
        tokens = getattr(self, selector)
        if selector not in self.indexes:
            self.indexes[selector] = SphericalIVFFlat(IVFConfig()).fit(tokens.reshape(-1, 66), device=torch.device("cuda"))
        positions = keyframe_positions(joints, selector)
        qt = raw_joint_frame_tokens(canonicalize_joints(joints), positions)
        result = ann_motion_candidates(qt, tokens, self.indexes[selector], count=100, excluded=excluded)
        result["query_keyframe_positions"] = positions
        return result


def selected_galleries(gallery, device="cuda"):
    full_ids = read(CURRENT / "gallery_manifest.json")["ids"]
    full_lookup = {motion_id: index for index, motion_id in enumerate(full_ids)}
    rows = np.asarray([full_lookup[motion_id] for motion_id in gallery.ids])
    loaded = np.load(KEY_CACHE / "gallery_keys.npz")
    cache = {name: loaded[name][rows] for name in ("uniform6", "salient6", "salient_adaptive")}
    selectors = ("salient4_interior", "salient6_boundary", "adaptive_boundary")
    sequences = np.array(gallery.old_sequences[gallery.indices])
    result = {}
    for selector in selectors:
        indices = retrieval_indices(cache, selector)
        keys, mask = gather_keys(sequences, indices)
        result[selector] = {"indices": indices, "keys": keys, "mask": mask,
                            "index": CoverageANN(keys, mask, device=str(device))}
    return result


def query_keys(full, device="cuda"):
    selected, audit = select_batch(full[None], device=str(device))
    cache = {name: selected[name] for name in selected}
    result = {}
    for selector in ("salient4_interior", "salient6_boundary", "adaptive_boundary"):
        indices = retrieval_indices(cache, selector)
        keys, mask = gather_keys(full[None], indices)
        result[selector] = {"indices": indices[0, indices[0] >= 0], "keys": keys[0, mask[0]]}
    return result, audit

