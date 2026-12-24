"""Single machine-readable results registry writer, loader, and integrity check."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def save_json(path: Path, payload: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    return sha256_file(path)


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_registry(registry: Dict[str, Any]) -> List[str]:
    """Validate structural invariants of the single results registry."""
    errors: List[str] = []
    for key in [
        "schema_version",
        "protocol_version",
        "prereg_tag",
        "prereg_commit",
        "sealed_manifest_sha256",
        "arms",
        "runs",
        "comparisons",
        "hypotheses",
        "gates",
        "verdict",
    ]:
        if key not in registry:
            errors.append(f"Missing top-level registry key: {key}")

    runs = registry.get("runs", [])
    if not isinstance(runs, list) or len(runs) == 0:
        errors.append("Registry 'runs' must be a non-empty list")

    required_run_keys = {
        "family",
        "regime",
        "budget",
        "arm",
        "n_cases",
        "n_correct",
        "accuracy_pp",
        "mean_questions",
        "mean_cost",
        "fallback_rate",
        "trigger_reach",
        "deployed_bytes",
        "offline_plan_time_s",
        "offline_search_evals",
        "eval_time_s",
    }
    seen = set()
    for i, r in enumerate(runs):
        missing = required_run_keys - set(r.keys())
        if missing:
            errors.append(f"Run[{i}] missing keys: {sorted(missing)}")
        k = (r.get("family"), r.get("regime"), r.get("budget"), r.get("arm"))
        if k in seen:
            errors.append(f"Duplicate registry run key: {k}")
        seen.add(k)
        n = r.get("n_cases", 0)
        c = r.get("n_correct", 0)
        if n > 0:
            recomputed = 100.0 * c / n
            if abs(recomputed - r.get("accuracy_pp", -999.0)) > 1e-6:
                errors.append(
                    f"Run {k}: accuracy_pp={r.get('accuracy_pp')} != 100*{c}/{n}={recomputed}"
                )
    return errors
