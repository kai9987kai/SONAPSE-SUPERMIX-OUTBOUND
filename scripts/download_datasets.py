"""Download Family C raw datasets and verify pinned SHA-256 checksums."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "configs" / "datasets_manifest.json"
RAW_DIR = ROOT / "data" / "raw"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def download_url(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["curl.exe" if sys.platform == "win32" else "curl", "-L", "--retry", "3", "--max-time", "120", "-sS", "-o", str(dest), url]
    subprocess.run(cmd, check=True)


def verify_or_fetch() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    # Adult
    adult = manifest["datasets"]["adult"]["files"]
    for fname, meta in adult.items():
        p = RAW_DIR / fname
        if not p.exists() or sha256_file(p) != meta["sha256"]:
            print(f"Downloading {fname} from {meta['url']}...")
            download_url(meta["url"], p)
        actual = sha256_file(p)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {actual}, expected {meta['sha256']}")
        print(f"OK {fname}: {actual} ({p.stat().st_size} bytes)")

    # Heart Disease
    hd = manifest["datasets"]["heart_disease"]
    arch = hd["archive"]
    zpath = RAW_DIR / arch["filename"]
    if not zpath.exists() or sha256_file(zpath) != arch["sha256"]:
        print(f"Downloading {arch['filename']} from {arch['url']}...")
        download_url(arch["url"], zpath)
    actual_z = sha256_file(zpath)
    if actual_z != arch["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch for {arch['filename']}: got {actual_z}, expected {arch['sha256']}")
    hd_dir = RAW_DIR / "heart_disease"
    hd_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(hd_dir)
    for fname, meta in hd["extracted_files"].items():
        ep = hd_dir / fname
        actual = sha256_file(ep)
        if actual != meta["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: got {actual}, expected {meta['sha256']}")
        print(f"OK heart_disease/{fname}: {actual} ({ep.stat().st_size} bytes)")


if __name__ == "__main__":
    verify_or_fetch()
