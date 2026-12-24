"""One-command CPU replication runner (H6).

Verifies pinned dataset checksums, re-runs the frozen sealed experiment matrix,
and invokes the zero-dependency stdlib verifier (verifier/verify_verdict.py).
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    t0 = time.perf_counter()
    steps = [
        ("Verify/fetch datasets", [sys.executable, "-u", "scripts/download_datasets.py"]),
        ("Run sealed matrix (replicate)", [sys.executable, "-u", "scripts/phase4_seal_and_run.py", "--replicate"]),
        ("Verify verdict (stdlib only)", [sys.executable, "-u", "verifier/verify_verdict.py"]),
    ]
    for label, cmd in steps:
        print(f"\n>>> {label}: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=ROOT)
        if res.returncode != 0:
            print(f"FAILED step: {label} (exit {res.returncode})", flush=True)
            return res.returncode
    dt = time.perf_counter() - t0
    print(f"\n>>> REPLICATION PASSED in {dt:.1f}s ({dt/60.0:.2f} min)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
