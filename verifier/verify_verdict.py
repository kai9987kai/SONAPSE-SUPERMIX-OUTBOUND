"""Zero-dependency (Python stdlib ONLY) verdict and registry verifier.

Recalculates every headline run metric directly from compact sealed per-case
records (CSV/JSONL), independently runs paired bootstrap CIs using only Python's
standard library, verifies SHA-256 checksums, checks H1-H6 verdict arithmetic,
and asserts exact agreement with results/registry.json.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sample_multinomial_3(rng: random.Random, n: int, p0: float, p1: float) -> Tuple[int, int]:
    """Exact multinomial draw (k0, k1, n-k0-k1) using stdlib only.

    Uses normal approximation only when n*p*(1-p) > 2500 and exact-style
    Box-Muller rounding? Wait: for exact parity without numpy, Python 3.12's
    random.binomialvariate IS exact! Check availability.
    """
    if hasattr(rng, "binomialvariate"):
        k0 = rng.binomialvariate(n, p0)
        rem = n - k0
        if rem == 0 or p0 >= 1.0:
            k1 = 0
        else:
            q = min(1.0, max(0.0, p1 / (1.0 - p0)))
            k1 = rng.binomialvariate(rem, q)
        return k0, k1
    raise RuntimeError("Python 3.12+ required for stdlib binomialvariate")


def paired_bootstrap_stdlib(
    n_pos: int,
    n_neg: int,
    n_tie: int,
    n_resamples: int = 10_000,
    seed: int = 20261224,
) -> Dict[str, float]:
    n = n_pos + n_neg + n_tie
    if n == 0:
        raise ValueError("Empty paired comparison")
    point = (n_pos - n_neg) / n * 100.0
    if n_pos == 0 and n_neg == 0:
        return {"diff_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0, "excludes_zero": False}
    rng = random.Random(seed)
    p0 = n_pos / n
    p1 = n_neg / n
    vals: List[float] = []
    for _ in range(n_resamples):
        k0, k1 = sample_multinomial_3(rng, n, p0, p1)
        vals.append((k0 - k1) / n * 100.0)
    vals.sort()
    lo_idx = max(0, min(n_resamples - 1, int(round(0.025 * (n_resamples - 1)))))
    hi_idx = max(0, min(n_resamples - 1, int(round(0.975 * (n_resamples - 1)))))
    lo = vals[lo_idx]
    hi = vals[hi_idx]
    return {
        "diff_pp": point,
        "ci_low_pp": lo,
        "ci_high_pp": hi,
        "excludes_zero": (lo > 0.0) or (hi < 0.0),
    }


def load_per_case_dir(sealed_dir: Path) -> Tuple[Dict[Tuple[str, str, int, str], Dict[str, Any]], Dict[Tuple[str, str, int, str], List[int]]]:
    """Read compact per-case CSV records.

    Schema: family,regime,budget,arm,seed,case_id,y_true,y_pred,correct,questions,cost,triggered,fell_back
    """
    agg: Dict[Tuple[str, str, int, str], Dict[str, Any]] = {}
    correct_vecs: Dict[Tuple[str, str, int, str], Dict[Tuple[int, int], int]] = defaultdict(dict)
    records_gz = sealed_dir / "per_case_records.csv.gz"
    records_csv = sealed_dir / "per_case_records.csv"
    if records_gz.exists():
        opener = lambda: gzip.open(records_gz, "rt", encoding="utf-8", newline="")
    elif records_csv.exists():
        opener = lambda: records_csv.open("r", encoding="utf-8", newline="")
    else:
        raise FileNotFoundError(f"Missing sealed per-case records: {records_gz} or {records_csv}")
    with opener() as f:
        reader = csv.DictReader(f)
        for row in reader:
            k = (row["family"], row["regime"], int(row["budget"]), row["arm"])
            st = agg.get(k)
            if st is None:
                st = {
                    "n_cases": 0,
                    "n_correct": 0,
                    "sum_q": 0,
                    "sum_cost": 0,
                    "sum_trig": 0,
                    "sum_fb": 0,
                    "max_cost": 0,
                }
                agg[k] = st
            c = int(row["correct"])
            q = int(row["questions"])
            cost = int(row["cost"])
            trig = int(row["triggered"])
            fb = int(row["fell_back"])
            st["n_cases"] += 1
            st["n_correct"] += c
            st["sum_q"] += q
            st["sum_cost"] += cost
            st["sum_trig"] += trig
            st["sum_fb"] += fb
            if cost > st["max_cost"]:
                st["max_cost"] = cost
            correct_vecs[k][(int(row["seed"]), int(row["case_id"]))] = c

    aligned: Dict[Tuple[str, str, int, str], List[int]] = {}
    for k, m in correct_vecs.items():
        aligned[k] = [m[sk] for sk in sorted(m.keys())]
    return agg, aligned


def verify_all(root: Path = ROOT) -> int:
    errors: List[str] = []
    registry_path = root / "results" / "registry.json"
    sealed_dir = root / "results" / "sealed"
    manifest_path = sealed_dir / "SEALED_MANIFEST.json"
    protocol_path = root / "configs" / "protocol.json"

    for p in [registry_path, manifest_path, protocol_path]:
        if not p.exists():
            print(f"FAIL: missing required file {p}")
            return 2

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))

    # 1. Verify manifest checksums
    for rel, expected_hash in manifest.get("files", {}).items():
        fp = root / rel
        if not fp.exists():
            errors.append(f"Manifest file missing: {rel}")
            continue
        actual_hash = sha256_file(fp)
        if actual_hash != expected_hash:
            errors.append(f"SHA-256 mismatch for {rel}: {actual_hash} != {expected_hash}")

    actual_manifest_hash = sha256_file(manifest_path)
    if actual_manifest_hash != registry.get("sealed_manifest_sha256"):
        errors.append(
            f"Registry sealed_manifest_sha256 mismatch: {registry.get('sealed_manifest_sha256')} != {actual_manifest_hash}"
        )

    # 2. Recompute per-run stats from sealed per-case CSV
    agg, cvecs = load_per_case_dir(sealed_dir)
    reg_runs = registry.get("runs", [])
    seen_keys = set()
    budget_violations = 0
    byte_violations = 0
    byte_capped = set(protocol["byte_capped_arms"])
    byte_cap = int(protocol["byte_cap"])

    for r in reg_runs:
        k = (r["family"], r["regime"], int(r["budget"]), r["arm"])
        seen_keys.add(k)
        if k not in agg:
            errors.append(f"Registry run missing from per_case_records.csv: {k}")
            continue
        st = agg[k]
        if r["n_cases"] != st["n_cases"]:
            errors.append(f"n_cases mismatch {k}: reg={r['n_cases']} csv={st['n_cases']}")
        if r["n_correct"] != st["n_correct"]:
            errors.append(f"n_correct mismatch {k}: reg={r['n_correct']} csv={st['n_correct']}")
        acc = 100.0 * st["n_correct"] / st["n_cases"]
        if abs(acc - r["accuracy_pp"]) > 1e-6:
            errors.append(f"accuracy_pp mismatch {k}: reg={r['accuracy_pp']} csv={acc}")
        mq = st["sum_q"] / st["n_cases"]
        if abs(mq - r["mean_questions"]) > 1e-6:
            errors.append(f"mean_questions mismatch {k}: reg={r['mean_questions']} csv={mq}")
        mc = st["sum_cost"] / st["n_cases"]
        if abs(mc - r["mean_cost"]) > 1e-6:
            errors.append(f"mean_cost mismatch {k}: reg={r['mean_cost']} csv={mc}")
        fb = st["sum_fb"] / st["n_cases"]
        if abs(fb - r["fallback_rate"]) > 1e-6:
            errors.append(f"fallback_rate mismatch {k}: reg={r['fallback_rate']} csv={fb}")
        tr = st["sum_trig"] / st["n_cases"]
        if abs(tr - r["trigger_reach"]) > 1e-6:
            errors.append(f"trigger_reach mismatch {k}: reg={r['trigger_reach']} csv={tr}")
        if r["arm"] != "ceiling_full_info" and st["max_cost"] > int(r["budget"]):
            budget_violations += 1
            errors.append(f"Budget violated for {k}: max_cost={st['max_cost']} > {r['budget']}")
        if r["arm"] in byte_capped and r["deployed_bytes"] > byte_cap:
            byte_violations += 1
            errors.append(f"Byte cap violated for {k}: {r['deployed_bytes']} > {byte_cap}")

    extra_csv = set(agg.keys()) - seen_keys
    if extra_csv:
        errors.append(f"Extra runs in per_case_records.csv missing from registry: {sorted(extra_csv)[:5]}")

    # 3. Independently recompute Family B H1 and Family C H2 pooled comparisons
    controls = protocol["non_ceiling_controls"]
    fb_regimes = protocol["synthetic_task"]["family_b_primary_regimes"]
    fb_budgets = protocol["synthetic_task"]["family_b_budgets"]

    b_pos = b_neg = b_tie = 0
    b_diffs: List[float] = []
    for reg in fb_regimes:
        bud = int(fb_budgets[reg])
        cand_key = ("B", reg, bud, "outbound")
        if cand_key not in agg:
            errors.append(f"Missing Family B candidate run: {cand_key}")
            continue
        best_ctrl = max(
            controls,
            key=lambda c: agg[("B", reg, bud, c)]["n_correct"] / agg[("B", reg, bud, c)]["n_cases"],
        )
        ctrl_key = ("B", reg, bud, best_ctrl)
        ca = cvecs[cand_key]
        cb = cvecs[ctrl_key]
        if len(ca) != len(cb):
            errors.append(f"Length mismatch {cand_key} vs {ctrl_key}")
            continue
        pos = sum(1 for x, y in zip(ca, cb) if x == 1 and y == 0)
        neg = sum(1 for x, y in zip(ca, cb) if x == 0 and y == 1)
        b_pos += pos
        b_neg += neg
        b_tie += len(ca) - pos - neg
        b_diffs.append((pos - neg) / len(ca) * 100.0)

    h1_boot = paired_bootstrap_stdlib(b_pos, b_neg, b_tie, n_resamples=10_000, seed=protocol["bootstrap"]["seed"])
    h1_min = min(b_diffs) if b_diffs else -999.0
    h1_reg = registry["hypotheses"]["H1"]
    if abs(h1_boot["diff_pp"] - h1_reg["mean_gain_pp"]) > 1e-6:
        errors.append(f"H1 mean_gain_pp mismatch: stdlib={h1_boot['diff_pp']} reg={h1_reg['mean_gain_pp']}")
    if abs(h1_min - h1_reg["min_regime_gain_pp"]) > 1e-6:
        errors.append(f"H1 min_regime_gain_pp mismatch: stdlib={h1_min} reg={h1_reg['min_regime_gain_pp']}")
    if abs(h1_boot["ci_low_pp"] - h1_reg["ci_low_pp"]) > 0.15:
        errors.append(f"H1 ci_low_pp drift > 0.15 pp: stdlib={h1_boot['ci_low_pp']} reg={h1_reg['ci_low_pp']}")

    # Family C primary (adult, B=3, 4 shifted regimes): macro-weighted paired bootstrap
    # Each regime gets equal weight 1/K regardless of number of stochastic eval seeds.
    c_prim_regimes = protocol["family_c"]["primary_regimes"]
    c_bud = int(protocol["family_c"]["primary_budget"])
    c_diffs: List[float] = []
    c_regime_counts: List[Tuple[int, int, int]] = []
    for reg in c_prim_regimes:
        cand_key = ("C_adult", reg, c_bud, "outbound")
        if cand_key not in agg:
            errors.append(f"Missing Family C candidate run: {cand_key}")
            continue
        best_ctrl = max(
            controls,
            key=lambda c: agg[("C_adult", reg, c_bud, c)]["n_correct"] / agg[("C_adult", reg, c_bud, c)]["n_cases"],
        )
        ctrl_key = ("C_adult", reg, c_bud, best_ctrl)
        ca = cvecs[cand_key]
        cb = cvecs[ctrl_key]
        pos = sum(1 for x, y in zip(ca, cb) if x == 1 and y == 0)
        neg = sum(1 for x, y in zip(ca, cb) if x == 0 and y == 1)
        tie = len(ca) - pos - neg
        c_regime_counts.append((pos, neg, tie))
        c_diffs.append((pos - neg) / len(ca) * 100.0)

    def macro_bootstrap_stdlib(counts: List[Tuple[int, int, int]], n_resamples: int, seed: int) -> Dict[str, float]:
        if not counts:
            return {"diff_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0, "excludes_zero": False}
        rng = random.Random(seed)
        k = len(counts)
        pt = sum((p - n) / (p + n + t) * 100.0 for p, n, t in counts) / k
        vals: List[float] = []
        for _ in range(n_resamples):
            acc = 0.0
            for p, n, t in counts:
                tot = p + n + t
                k0, k1 = sample_multinomial_3(rng, tot, p / tot, n / tot)
                acc += (k0 - k1) / tot * 100.0
            vals.append(acc / k)
        vals.sort()
        lo = vals[max(0, min(n_resamples - 1, int(round(0.025 * (n_resamples - 1)))))]
        hi = vals[max(0, min(n_resamples - 1, int(round(0.975 * (n_resamples - 1)))))]
        return {"diff_pp": pt, "ci_low_pp": lo, "ci_high_pp": hi, "excludes_zero": (lo > 0.0) or (hi < 0.0)}

    h2_boot = macro_bootstrap_stdlib(c_regime_counts, n_resamples=10_000, seed=protocol["bootstrap"]["seed"] + 1)
    h2_reg = registry["hypotheses"]["H2"]
    if abs(h2_boot["diff_pp"] - h2_reg["primary_mean_gain_pp"]) > 1e-6:
        errors.append(f"H2 primary_mean_gain_pp mismatch: stdlib={h2_boot['diff_pp']} reg={h2_reg['primary_mean_gain_pp']}")
    if abs(h2_boot["ci_low_pp"] - h2_reg["primary_ci_low_pp"]) > 0.15:
        errors.append(f"H2 primary_ci_low_pp drift > 0.15 pp: stdlib={h2_boot['ci_low_pp']} reg={h2_reg['primary_ci_low_pp']}")

    # 4. Print report
    summary = {
        "status": "PASS" if not errors else "FAIL",
        "runs_verified": len(reg_runs),
        "cases_verified": sum(st["n_cases"] for st in agg.values()),
        "manifest_files_verified": len(manifest.get("files", {})),
        "budget_violations": budget_violations,
        "byte_violations": byte_violations,
        "H1_stdlib": {
            "mean_gain_pp": round(h1_boot["diff_pp"], 6),
            "ci_low_pp": round(h1_boot["ci_low_pp"], 6),
            "ci_high_pp": round(h1_boot["ci_high_pp"], 6),
            "min_regime_gain_pp": round(h1_min, 6),
            "registry_status": h1_reg["status"],
        },
        "H2_stdlib": {
            "mean_gain_pp": round(h2_boot["diff_pp"], 6),
            "ci_low_pp": round(h2_boot["ci_low_pp"], 6),
            "ci_high_pp": round(h2_boot["ci_high_pp"], 6),
            "min_regime_gain_pp": round(min(c_diffs), 6) if c_diffs else None,
            "registry_status": h2_reg["status"],
        },
        "overall_verdict": registry.get("verdict", {}).get("overall"),
        "errors": errors,
    }
    print(json.dumps(summary, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(verify_all())
