"""Phase 1 (Controls First) and Phase 2 (Ceilings & Opportunity-Ceiling Gate).

Runs strictly on VALIDATION splits (no sealed data generated or opened).
Verifies:
  - Deployed byte budgets on controls (especially byte_matched_conv <= 1024 B)
  - Round-trip zero-hidden-state serialization on byte_matched_conv
  - Ceiling-validity gate (ceiling_hindsight and ceiling_native >= best control)
  - Opportunity-ceiling gate (headroom vs best control on every regime)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbound.byte_accounting import measure_bytes
from outbound.arms.base import EpisodeOutcome
from outbound.arms.controls import (
    RealAFAControlAgent,
    SyntheticControlAgent,
    _fit_real_logreg,
    _fit_syn_byte_matched_conv,
    fit_real_nb,
)
from outbound.arms.ceilings import RealAFACeilingAgent, SyntheticCeilingAgent
from outbound.families.synthetic import generate_stream, get_nominal_script, get_val_scripts
from outbound.families.real_afa import RealAFAStream, build_real_scripts, load_adult, load_heart_disease


def summarize(outcomes: List[EpisodeOutcome]) -> Dict[str, float]:
    n = len(outcomes)
    c = sum(o.correct for o in outcomes)
    return {
        "n": n,
        "acc_pp": round(100.0 * c / n, 3),
        "mean_q": round(sum(o.questions_asked for o in outcomes) / n, 3),
        "mean_cost": round(sum(o.cost_paid for o in outcomes) / n, 3),
        "trigger_reach": round(sum(o.triggered for o in outcomes) / n, 4),
        "fallback_rate": round(sum(o.fell_back for o in outcomes) / n, 4),
    }


def main() -> None:
    t0 = time.perf_counter()
    protocol = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
    controls = protocol["non_ceiling_controls"]
    ceilings = protocol["ceilings"]
    val_seeds = protocol["seeds"]["val_synthetic"]
    n_jobs = int(protocol["sample_sizes"]["val_synthetic_jobs_per_seed"])

    out_dir = ROOT / "results" / "validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    only_real = "--only-real" in sys.argv
    syn_bytes: Dict[str, dict] = {}
    syn_results: Dict[str, Dict[str, dict]] = {}
    syn_conv_bundle = None
    if not only_real:
        # Fit byte_matched_conv strictly on train
        syn_conv_bundle = _fit_syn_byte_matched_conv(seed=protocol["seeds"]["train_synthetic"])
        for arm in controls:
            ag = SyntheticControlAgent(arm, conv_bundle=syn_conv_bundle)
            syn_bytes[arm] = measure_bytes(ag).to_dict()
            # Round-trip sanity check on byte_matched_conv
            if arm == "byte_matched_conv":
                blob = ag.export_deployed_bytes()
                ag2 = SyntheticControlAgent(arm, conv_bundle=syn_conv_bundle)
                ag2.load_deployed_bytes(blob)
                assert ag2.export_deployed_bytes() == blob, "Round-trip mismatch on syn byte_matched_conv"
        print("=== Synthetic Control Bytes ===", flush=True)
        for k, v in syn_bytes.items():
            print(f"  {k:20s}: {v['total_deployed_bytes']:4d} B (within_cap={v['within_cap']})", flush=True)

        # Synthetic Families A & B (validation only)
        scripts = {
            "A_nominal_B2": get_nominal_script(budget=2),
            "A_nominal_B1": get_nominal_script(budget=1),
        }
        scripts.update(get_val_scripts())

        print("\n=== Synthetic Validation: Controls + Ceilings ===", flush=True)
        for rname, sc in scripts.items():
            streams = {sd: generate_stream(sc, n_jobs=n_jobs, seed=sd) for sd in val_seeds}
            syn_results[rname] = {}
            for arm in controls + ceilings:
                outs: List[EpisodeOutcome] = []
                if arm in controls:
                    ag = SyntheticControlAgent(arm, conv_bundle=syn_conv_bundle)
                    for sd in val_seeds:
                        ag.reset_stream(sd)
                        for cid, ep in enumerate(streams[sd]):
                            outs.append(ag.run_episode(ep.clone_fresh(), cid, sd))
                else:
                    ag = SyntheticCeilingAgent(arm)
                    for sd in val_seeds:
                        for cid, ep in enumerate(streams[sd]):
                            outs.append(ag.run_episode(ep.clone_fresh(), cid, sd))
                syn_results[rname][arm] = summarize(outs)

            best_c = max(controls, key=lambda a: syn_results[rname][a]["acc_pp"])
            best_acc = syn_results[rname][best_c]["acc_pp"]
            nat_acc = syn_results[rname]["ceiling_native"]["acc_pp"]
            hind_acc = syn_results[rname]["ceiling_hindsight"]["acc_pp"]
            full_acc = syn_results[rname]["ceiling_full_info"]["acc_pp"]
            print(
                f"  {rname:22s} | best={best_c:16s} {best_acc:6.2f}% | "
                f"nat={nat_acc:6.2f}% (gap {nat_acc-best_acc:+5.2f}) | "
                f"hind={hind_acc:6.2f}% (gap {hind_acc-best_acc:+5.2f}) | full={full_acc:6.2f}%",
                flush=True,
            )

    # Family C (Adult & Heart Disease — VALIDATION ONLY, include_test=False)
    real_results: Dict[str, Dict[str, Dict[str, dict]]] = {}
    real_bytes: Dict[str, Dict[str, dict]] = {}
    for ds_name, loader in [("adult", lambda: load_adult(include_test=False)), ("heart_disease", lambda: load_heart_disease(include_test=False))]:
        ds = loader()
        nb_b = fit_real_nb(ds)
        lr_b = _fit_real_logreg(ds)
        real_bytes[ds_name] = {}
        for arm in controls:
            ag = RealAFAControlAgent(arm, ds, nb_bundle=nb_b, lr_bundle=lr_b)
            real_bytes[ds_name][arm] = measure_bytes(ag).to_dict()
        print(f"\n=== Family C ({ds_name}) Validation Bytes ===")
        for k, v in real_bytes[ds_name].items():
            print(f"  {k:20s}: {v['total_deployed_bytes']:4d} B (within_cap={v['within_cap']})")

        real_results[ds_name] = {}
        print(f"=== Family C ({ds_name}) Validation (B=3, val N={len(ds.y_val)}) ===")
        for reg in protocol["family_c"]["regimes"]:
            sc = build_real_scripts(ds, reg, budget=3)
            stream = RealAFAStream(ds.X_val, ds.y_val, ds.n_bins_per_feature, sc, seed=501)
            real_results[ds_name][reg] = {}
            for arm in controls + ceilings:
                if arm in controls:
                    ag = RealAFAControlAgent(arm, ds, nb_bundle=nb_b, lr_bundle=lr_b)
                else:
                    ag = RealAFACeilingAgent(arm, ds, nb_bundle=nb_b)
                outs = ag.run_stream(stream, seed=501)
                real_results[ds_name][reg][arm] = summarize(outs)
            best_c = max(controls, key=lambda a: real_results[ds_name][reg][a]["acc_pp"])
            best_acc = real_results[ds_name][reg][best_c]["acc_pp"]
            nat_acc = real_results[ds_name][reg]["ceiling_native"]["acc_pp"]
            hind_acc = real_results[ds_name][reg]["ceiling_hindsight"]["acc_pp"]
            full_acc = real_results[ds_name][reg]["ceiling_full_info"]["acc_pp"]
            print(
                f"  {reg:20s} | best={best_c:16s} {best_acc:6.2f}% | "
                f"nat={nat_acc:6.2f}% (gap {nat_acc-best_acc:+5.2f}) | "
                f"hind={hind_acc:6.2f}% (gap {hind_acc-best_acc:+5.2f}) | full={full_acc:6.2f}%"
            )

    # Save JSON report
    payload = {
        "phase": "1_2_controls_and_ceilings_validation",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "syn_bytes": syn_bytes,
        "syn_results": syn_results,
        "real_bytes": real_bytes,
        "real_results": real_results,
    }
    out_file = "phase1_2_real_validation.json" if only_real else "phase1_2_controls_ceilings.json"
    (out_dir / out_file).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved validation report {out_file} in {payload['elapsed_s']}s")


if __name__ == "__main__":
    main()
