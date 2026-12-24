"""Verify or download v2 UCI archives against pinned SHA-256 checksums."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "configs" / "datasets_manifest_v2.json"
RAW_DIR = ROOT / "data" / "raw"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for ds_name, meta in manifest["datasets"].items():
        arch = meta["archive"]
        p = RAW_DIR / arch["filename"]
        if not p.exists() or sha256_file(p) != arch["sha256"]:
            cmd = ["curl.exe" if sys.platform == "win32" else "curl", "-L", "--retry", "3", "--max-time", "120", "-sS", "-o", str(p), arch["url"]]
            subprocess.run(cmd, check=True)
        actual = sha256_file(p)
        if actual != arch["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {ds_name}: {actual} != {arch['sha256']}")
        print(f"OK {arch['filename']}: {actual} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
