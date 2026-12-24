"""Zero-dependency (Python stdlib ONLY) verifier for v2 sealed records and registry."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

V2_ROOT = Path(__file__).resolve().parents[1]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            ch = f.read(65536)
            if not ch:
                break
            h.update(ch)
    return h.hexdigest()


def _sample_m3(rng: random.Random, n: int, p0: float, p1: float) -> Tuple[int, int]:
    k0 = rng.binomialvariate(n, p0)
    rem = n - k0
    if rem == 0 or p0 >= 1.0:
        return k0, 0
    return k0, rng.binomialvariate(rem, min(1.0, max(0.0, p1 / (1.0 - p0))))


def _macro_boot(counts: List[Tuple[int, int, int]], n_resamples: int, seed: int) -> Dict[str, float]:
    rng = random.Random(seed)
    k = len(counts)
    pt = sum((p - n) / (p + n + t) * 100.0 for p, n, t in counts) / k
    vals: List[float] = []
    for _ in range(n_resamples):
        s = 0.0
        for p, n, t in counts:
            tot = p + n + t
            k0, k1 = _sample_m3(rng, tot, p / tot, n / tot)
            s += (k0 - k1) / tot * 100.0
        vals.append(s / k)
    vals.sort()
    return {
        "diff_pp": pt,
        "ci_low_pp": vals[int(round(0.025 * (n_resamples - 1)))],
        "ci_high_pp": vals[int(round(0.975 * (n_resamples - 1)))],
    }


def main() -> int:
    errors: List[str] = []
    reg = json.loads((V2_ROOT / "results" / "registry_v2.json").read_text(encoding="utf-8"))
    man_path = V2_ROOT / "results" / "sealed" / "SEALED_MANIFEST_v2.json"
    man = json.loads(man_path.read_text(encoding="utf-8"))
    proto = json.loads((V2_ROOT / "configs" / "protocol_v2.json").read_text(encoding="utf-8"))

    for rel, exp in man["files"].items():
        fp = V2_ROOT.parent / rel
        if not fp.exists():
            errors.append(f"Missing manifest file: {rel}")
        elif sha256_file(fp) != exp:
            errors.append(f"SHA-256 mismatch: {rel}")
    if sha256_file(man_path) != reg["sealed_manifest_sha256"]:
        errors.append("Manifest SHA-256 mismatch vs registry_v2.json")

    agg: Dict[Tuple[str, str, int, str], Dict[str, Any]] = {}
    cvecs: Dict[Tuple[str, str, int, str], Dict[Tuple[int, int], int]] = defaultdict(dict)
    csv_gz = V2_ROOT / "results" / "sealed" / "per_case_records.csv.gz"
    with gzip.open(csv_gz, "rt", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            k = (row["dataset"], row["regime"], int(row["budget"]), row["arm"])
            st = agg.get(k)
            if st is None:
                st = {"n": 0, "c": 0, "q": 0, "cost": 0, "fb": 0, "max_cost": 0}
                agg[k] = st
            c = int(row["correct"]); co = int(row["cost"])
            st["n"] += 1; st["c"] += c; st["q"] += int(row["questions"]); st["cost"] += co; st["fb"] += int(row["fell_back"])
            if co > st["max_cost"]: st["max_cost"] = co
            cvecs[k][(int(row["seed"]), int(row["case_id"]))] = c

    byte_capped = set(proto["byte_capped_arms"])
    byte_v = bud_v = 0
    for r in reg["runs"]:
        k = (r["dataset"], r["regime"], int(r["budget"]), r["arm"])
        if k not in agg:
            errors.append(f"Run missing in CSV: {k}")
            continue
        st = agg[k]
        if r["n_cases"] != st["n"] or r["n_correct"] != st["c"]:
            errors.append(f"Count mismatch {k}")
        if abs(100.0 * st["c"] / st["n"] - r["accuracy_pp"]) > 1e-6:
            errors.append(f"Accuracy mismatch {k}")
        if r["arm"] != "ceiling_full_info" and st["max_cost"] > int(r["budget"]):
            bud_v += 1; errors.append(f"Budget violated {k}")
        if r["arm"] in byte_capped and r["deployed_bytes"] > int(proto["byte_cap"]):
            byte_v += 1; errors.append(f"Byte cap violated {k}")

    # Recompute macro-mean vs dropout_lr_mapper and greedy_ig on bank_marketing B=3
    ds = proto["primary_dataset"]; bud = int(proto["primary_budget"])
    regs = proto["primary_shifted_regimes"]
    out_comp = {}
    for idx_t, target in enumerate(["dropout_lr_mapper", "greedy_ig"]):
        counts = []
        for rg in regs:
            ma = cvecs[(ds, rg, bud, "outbound_v2")]
            mb = cvecs[(ds, rg, bud, target)]
            keys = sorted(ma.keys())
            pos = sum(1 for sk in keys if ma[sk] == 1 and mb[sk] == 0)
            neg = sum(1 for sk in keys if ma[sk] == 0 and mb[sk] == 1)
            counts.append((pos, neg, len(keys) - pos - neg))
        res = _macro_boot(counts, proto["bootstrap"]["n_resamples"], proto["bootstrap"]["seed"] + idx_t)
        reg_t = reg["hypotheses"]["V2_H1"][f"vs_{target}"]
        if abs(res["diff_pp"] - reg_t["diff_pp"]) > 1e-6:
            errors.append(f"V2_H1 vs {target} diff mismatch: stdlib={res['diff_pp']} reg={reg_t['diff_pp']}")
        out_comp[target] = res

    print(json.dumps({
        "status": "PASS" if not errors else "FAIL",
        "runs_verified": len(reg["runs"]),
        "cases_verified": sum(st["n"] for st in agg.values()),
        "manifest_files_verified": len(man["files"]),
        "budget_violations": bud_v,
        "byte_violations": byte_v,
        "stdlib_vs_targets": out_comp,
        "overall_verdict": reg["verdict"]["overall"],
        "errors": errors,
    }, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
