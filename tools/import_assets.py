"""Copy and verify runtime files from an existing authorized VMR package."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.check_package import file_sha256, package_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Existing VMR package containing assets, examples and references")
    args = parser.parse_args()
    source = args.source.expanduser().resolve()
    if source == ROOT:
        parser.error("--source must point to the existing package, not this checkout")
    records = json.loads((ROOT / "RUNTIME_ASSETS.json").read_text(encoding="utf-8"))["files"]
    copied, reused = 0, 0
    for index, record in enumerate(records, 1):
        src = package_path(source, record["path"])
        dst = package_path(ROOT, record["path"])
        if dst.is_file():
            if file_sha256(dst) != record["sha256"]:
                raise RuntimeError(f"Existing runtime file differs: {record['path']}")
            reused += 1
            continue
        if not src.is_file():
            raise FileNotFoundError(f"Runtime source file is missing: {src}")
        dst.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=dst.parent, suffix=".partial", delete=False) as tmp:
            staged = Path(tmp.name)
        try:
            shutil.copyfile(src, staged)
            if staged.stat().st_size != record["bytes"] or file_sha256(staged) != record["sha256"]:
                raise RuntimeError(f"Runtime source hash mismatch: {record['path']}")
            staged.replace(dst)
        finally:
            staged.unlink(missing_ok=True)
        copied += 1
        if index % 4000 == 0:
            print(f"Verified {index}/{len(records)} runtime files", flush=True)
    print(json.dumps({"passed": True, "copied": copied, "reused": reused,
                      "checked_files": len(records)}, indent=2))


if __name__ == "__main__":
    main()
