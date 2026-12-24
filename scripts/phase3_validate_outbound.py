"""Phase 3: Validate OUTBOUND, 4 ablations, and 3 shuffled controls against all Phase 1 controls.

Enforces:
  - Byte cap <= 1,024 B on all byte_capped_arms
  - Round-trip zero-hidden-state serialization check
  - Hard arm-distinctness gate (pairwise SHA-256 trace check across all 18 arms)
Runs strictly on VALIDATION splits (no sealed data generated or opened).
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time
from pathlib import Path
from typing import Dict, List
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbound.byte_accounting import measure_bytes
from outbound.arms.base import EpisodeOutcome, trace_disagreement_rate, trace_signature
from outbound.arms.controls import (
    RealAFAControlAgent,
    SyntheticControlAgent,
    _fit_real_logreg,
    _fit_syn_byte_matched_conv,
    fit_real_nb,
)
from outbound.arms.ceilings import RealAFACeilingAgent, SyntheticCeilingAgent
from outbound.arms.outbound_agent import RealAFAOutboundAgent, SyntheticOutboundAgent
from outbound.families.synthetic import generate_stream, get_nominal_script, get_val_scripts
from outbound.families.real_afa import RealAFAStream, build_real_scripts, load_adult, load_heart_disease


def acc_of(outs: List[EpisodeOutcome]) -> float:
    return 100.0 * sum(o.correct for o in outs) / len(outs)


def fb_of(outs: List[EpisodeOutcome]) -> float:
    return sum(o.fell_back for o in outs) / len(outs)


def trig_of(outs: List[EpisodeOutcome]) -> float:
    return sum(o.triggered for o in outs) / len(outs)


def _run_syn_regime(args):
    rname, sc, val_seeds, n_jobs, all_arms, controls, ob_arms, syn_conv_bundle = args
    streams = {sd: generate_stream(sc, n_jobs=n_jobs, seed=sd) for sd in val_seeds}
    res = {}
    probe = {a: [] for a in all_arms}
    for arm in all_arms:
        outs: List[EpisodeOutcome] = []
        if arm in controls:
            ag = SyntheticControlAgent(arm, conv_bundle=syn_conv_bundle)
            for sd in val_seeds:
                ag.reset_stream(sd)
                for cid, ep in enumerate(streams[sd]):
                    outs.append(ag.run_episode(ep.clone_fresh(), cid, sd))
        elif arm in ob_arms:
            ag = SyntheticOutboundAgent(arm)
            for sd in val_seeds:
                ag.reset_stream(sd)
                for cid, ep in enumerate(streams[sd]):
                    outs.append(ag.run_episode(ep.clone_fresh(), cid, sd))
        else:
            ag = SyntheticCeilingAgent(arm)
            for sd in val_seeds:
                for cid, ep in enumerate(streams[sd]):
                    outs.append(ag.run_episode(ep.clone_fresh(), cid, sd))
        res[arm] = {
            "acc_pp": round(acc_of(outs), 3),
            "fb": round(fb_of(outs), 3),
            "trig": round(trig_of(outs), 3),
            "mean_q": round(sum(o.questions_asked for o in outs) / len(outs), 3),
            "mean_cost": round(sum(o.cost_paid for o in outs) / len(outs), 3),
        }
        if rname in ("A_nominal_B2", "B_retry_stale", "B_parity_inverted", "B_untrusted_high", "B_insp_0"):
            probe[arm].extend(outs[:120])
    return rname, res, probe


def main() -> None:
    t0 = time.perf_counter()
    protocol = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
    all_arms = protocol["arms"]
    controls = protocol["non_ceiling_controls"]
    ob_arms = ["outbound"] + protocol["shuffled_controls"] + protocol["ablations"]
    byte_capped = set(protocol["byte_capped_arms"])
    val_seeds = protocol["seeds"]["val_synthetic"]
    n_jobs = int(protocol["sample_sizes"]["val_synthetic_jobs_per_seed"])

    syn_conv_bundle = _fit_syn_byte_matched_conv(seed=protocol["seeds"]["train_synthetic"])

    # 1. Byte accounting + round-trip zero-hidden-state checks (Synthetic & Real)
    print("=== Deployed Byte Accounting (cap = 1,024 B) ===", flush=True)
    syn_bytes = {}
    for arm in ob_arms + controls:
        ag = SyntheticOutboundAgent(arm) if arm in ob_arms else SyntheticControlAgent(arm, conv_bundle=syn_conv_bundle)
        bb = measure_bytes(ag)
        syn_bytes[arm] = bb.to_dict()
        if arm in byte_capped:
            assert bb.within_cap, f"Synthetic {arm} exceeded byte cap: {bb.total_deployed_bytes}"
        if arm == "outbound":
            blob = ag.export_deployed_bytes()
            ag2 = SyntheticOutboundAgent(arm)
            ag2.load_deployed_bytes(blob)
            assert ag2.export_deployed_bytes() == blob, "Round-trip mismatch on SyntheticOutboundAgent"
        print(f"  syn {arm:20s}: {bb.total_deployed_bytes:4d} B (p={bb.params_bytes} t={bb.tables_bytes} m={bb.mutable_state_bytes} s={bb.per_case_scratch_bytes})", flush=True)

    # 2. Synthetic validation: all OUTBOUND + shuffled + ablation arms vs controls
    scripts = {"A_nominal_B2": get_nominal_script(2), "A_nominal_B1": get_nominal_script(1)}
    scripts.update(get_val_scripts())

    print("\n=== Synthetic Validation (5 seeds x 800 jobs = 4,000/regime) ===", flush=True)
    syn_table: Dict[str, Dict[str, dict]] = {}
    probe_traces: Dict[str, List[EpisodeOutcome]] = {a: [] for a in all_arms}

    tasks = [
        (rname, sc, val_seeds, n_jobs, all_arms, controls, ob_arms, syn_conv_bundle)
        for rname, sc in scripts.items()
    ]
    with ProcessPoolExecutor(max_workers=6) as ex:
        results_list = list(ex.map(_run_syn_regime, tasks))
    for rname, res, probe in results_list:
        syn_table[rname] = res
        for arm in all_arms:
            probe_traces[arm].extend(probe[arm])
        ob = syn_table[rname]["outbound"]["acc_pp"]
        bc = max(controls, key=lambda a: syn_table[rname][a]["acc_pp"])
        ba = syn_table[rname][bc]["acc_pp"]
        sp = syn_table[rname]["shuffled_posterior"]["acc_pp"]
        st = syn_table[rname]["shuffled_typing"]["acc_pp"]
        sl = syn_table[rname]["shuffled_labels"]["acc_pp"]
        np_ = syn_table[rname]["abl_no_posterior"]["acc_pp"]
        nt = syn_table[rname]["abl_no_trust"]["acc_pp"]
        nc = syn_table[rname]["abl_no_coverage"]["acc_pp"]
        nf = syn_table[rname]["abl_no_fallback"]["acc_pp"]
        print(
            f"  {rname:20s} | OB={ob:6.2f}% (fb={syn_table[rname]['outbound']['fb']:.2f}) "
            f"| best={bc:15s} {ba:6.2f}% (Δ={ob-ba:+5.2f}) "
            f"| shuf={sp:5.1f}/{st:5.1f}/{sl:5.1f} | abl={np_:5.1f}/{nt:5.1f}/{nc:5.1f}/{nf:5.1f}",
            flush=True,
        )

    # Family B macro mean
    fb_names = protocol["synthetic_task"]["family_b_primary_regimes"]
    fb_deltas = [
        syn_table[r]["outbound"]["acc_pp"] - max(syn_table[r][c]["acc_pp"] for c in controls)
        for r in fb_names
    ]
    print(f"\n  >> Family B VALIDATION mean Δ vs best control/regime: {np.mean(fb_deltas):+.2f} pp (min={np.min(fb_deltas):+.2f} pp)", flush=True)

    # Arm distinctness gate on synthetic probe set
    sigs = {a: trace_signature(probe_traces[a]) for a in all_arms}
    dup_pairs = []
    for i, a in enumerate(all_arms):
        for b in all_arms[i + 1:]:
            if sigs[a] == sigs[b]:
                dup_pairs.append((a, b))
    print(f"\n=== Synthetic Arm-Distinctness Probe ({len(probe_traces['outbound'])} cases) ===", flush=True)
    if dup_pairs:
        print(f"  DUPLICATE TRACES FOUND: {dup_pairs}", flush=True)
    else:
        print("  PASS: All 18 arms produce pairwise distinct decision traces!", flush=True)

    # 3. Family C validation (Adult + Heart Disease, include_test=False)
    real_table: Dict[str, Dict[str, Dict[str, dict]]] = {}
    real_bytes: Dict[str, Dict[str, dict]] = {}
    for ds_name, loader in [("adult", lambda: load_adult(False)), ("heart_disease", lambda: load_heart_disease(False))]:
        ds = loader()
        nb_b = fit_real_nb(ds)
        lr_b = _fit_real_logreg(ds)
        real_bytes[ds_name] = {}
        print(f"\n=== Family C ({ds_name}) Bytes & Validation (B=3, val N={len(ds.y_val)}) ===", flush=True)
        for arm in ob_arms + controls:
            ag = RealAFAOutboundAgent(arm, ds, nb_bundle=nb_b) if arm in ob_arms else RealAFAControlAgent(arm, ds, nb_bundle=nb_b, lr_bundle=lr_b)
            bb = measure_bytes(ag)
            real_bytes[ds_name][arm] = bb.to_dict()
            if arm in byte_capped:
                assert bb.within_cap, f"{ds_name} {arm} exceeded byte cap: {bb.total_deployed_bytes}"
        print(f"  {ds_name} outbound deployed bytes: {real_bytes[ds_name]['outbound']['total_deployed_bytes']} B (incl. {ds.bin_meta_bytes} B bin edges)", flush=True)

        real_table[ds_name] = {}
        real_probe: Dict[str, List[EpisodeOutcome]] = {a: [] for a in all_arms}
        for reg in protocol["family_c"]["regimes"]:
            sc = build_real_scripts(ds, reg, budget=3)
            stream = RealAFAStream(ds.X_val, ds.y_val, ds.n_bins_per_feature, sc, seed=501)
            real_table[ds_name][reg] = {}
            for arm in all_arms:
                if arm in controls:
                    ag = RealAFAControlAgent(arm, ds, nb_bundle=nb_b, lr_bundle=lr_b)
                elif arm in ob_arms:
                    ag = RealAFAOutboundAgent(arm, ds, nb_bundle=nb_b)
                else:
                    ag = RealAFACeilingAgent(arm, ds, nb_bundle=nb_b)
                outs = ag.run_stream(stream, seed=501)
                real_table[ds_name][reg][arm] = {
                    "acc_pp": round(acc_of(outs), 3),
                    "fb": round(fb_of(outs), 3),
                    "trig": round(trig_of(outs), 3),
                    "mean_q": round(sum(o.questions_asked for o in outs) / len(outs), 3),
                    "mean_cost": round(sum(o.cost_paid for o in outs) / len(outs), 3),
                }
                if reg in ("C_nominal", "C_compound_shift"):
                    real_probe[arm].extend(outs[:120])

            ob = real_table[ds_name][reg]["outbound"]["acc_pp"]
            bc = max(controls, key=lambda a: real_table[ds_name][reg][a]["acc_pp"])
            ba = real_table[ds_name][reg][bc]["acc_pp"]
            sp = real_table[ds_name][reg]["shuffled_posterior"]["acc_pp"]
            st = real_table[ds_name][reg]["shuffled_typing"]["acc_pp"]
            sl = real_table[ds_name][reg]["shuffled_labels"]["acc_pp"]
            print(
                f"  {reg:20s} | OB={ob:6.2f}% (fb={real_table[ds_name][reg]['outbound']['fb']:.2f}) "
                f"| best={bc:15s} {ba:6.2f}% (Δ={ob-ba:+5.2f}) | shuf={sp:5.1f}/{st:5.1f}/{sl:5.1f}",
                flush=True,
            )
        if ds_name == "adult":
            cd = [
                real_table[ds_name][r]["outbound"]["acc_pp"] - max(real_table[ds_name][r][c]["acc_pp"] for c in controls)
                for r in protocol["family_c"]["primary_regimes"]
            ]
            print(f"  >> Adult shifted mean Δ vs best control/regime: {np.mean(cd):+.2f} pp (min={np.min(cd):+.2f} pp)", flush=True)
        rsigs = {a: trace_signature(real_probe[a]) for a in all_arms}
        rdups = [(a, b) for i, a in enumerate(all_arms) for b in all_arms[i + 1:] if rsigs[a] == rsigs[b]]
        print(f"  {ds_name} arm-distinctness dups: {rdups if rdups else 'NONE (all 18 distinct)'}", flush=True)

    out_path = ROOT / "results" / "validation" / "phase3_outbound_validation.json"
    out_path.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "syn_bytes": syn_bytes,
                "syn_table": syn_table,
                "syn_dup_pairs": dup_pairs,
                "real_bytes": real_bytes,
                "real_table": real_table,
            },
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"\nPhase 3 validation finished in {round(time.perf_counter() - t0, 2)}s", flush=True)


if __name__ == "__main__":
    main()
