"""Verify source files and the separately prepared runtime assets."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def package_path(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or path.drive or ".." in path.parts:
        raise ValueError(f"Invalid package path: {relative}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Package path escapes its directory: {relative}")
    return resolved


def check_package(root: Path, *, code_only: bool = False) -> dict:
    manifests = [root / "FILE_MANIFEST.json"]
    if not code_only:
        manifests.append(root / "RUNTIME_ASSETS.json")
    checked = 0
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for record in manifest["files"]:
            path = package_path(root, record["path"])
            if not path.is_file():
                raise FileNotFoundError(
                    f"Missing file: {record['path']}. "
                    "See docs/INSTALL.md for runtime asset preparation. "
                    "Use 'python run.py check --code-only' to check the source checkout."
                )
            if file_sha256(path) != record["sha256"]:
                raise RuntimeError(f"File hash mismatch: {record['path']}")
            checked += 1
    return {"passed": True, "checked_file_count": checked, "code_only": code_only}
