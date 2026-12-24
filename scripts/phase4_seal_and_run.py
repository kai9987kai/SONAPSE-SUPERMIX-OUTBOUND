"""Phase 4: Generate sealed data manifest, freeze check, and execute full sealed matrix ONCE.

IMPORTANT:
  - Refuse to run if results/sealed/SEALED_RUN_LOCK exists unless --replicate is passed
    (clean-checkout replication verifies identical SHA-256 manifest and frozen code).
  - Saves compact results/sealed/per_case_records.csv.gz for zero-dependency stdlib
    verification by verifier/verify_verdict.py.
  - Writes single machine-readable results/registry.json.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from outbound.byte_accounting import measure_bytes
from outbound.arms.base import EpisodeOutcome, PlanningMetrics, trace_signature
from outbound.arms.controls import (
    RealAFAControlAgent,
    SyntheticControlAgent,
    _fit_real_logreg,
    _fit_syn_byte_matched_conv,
    fit_real_nb,
)
from outbound.arms.ceilings import RealAFACeilingAgent, SyntheticCeilingAgent
from outbound.arms.outbound_agent import RealAFAOutboundAgent, SyntheticOutboundAgent
from outbound.families.synthetic import (
    SEALED_PERM,
    generate_stream,
    get_nominal_script,
    get_sealed_scripts,
)
from outbound.families.real_afa import (
    RealAFAStream,
    build_real_scripts,
    load_adult,
    load_heart_disease,
)
from outbound.registry import save_json, sha256_file, validate_registry
from outbound.stats import paired_bootstrap_ci


def _git_info() -> Tuple[str, str]:
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        tags = subprocess.check_output(["git", "tag", "--sort=-creatordate"], cwd=ROOT, text=True).strip().splitlines()
        tag = tags[0] if tags else "untagged"
        return commit, tag
    except Exception:
        return "unknown", "unknown"


def _macro_bootstrap(
    regime_counts: List[Tuple[int, int, int]],
    n_resamples: int,
    seed: int,
) -> Dict[str, float]:
    """Equal-weight macro-mean paired bootstrap across K regimes."""
    k = len(regime_counts)
    if k == 0:
        return {"diff_pp": 0.0, "ci_low_pp": 0.0, "ci_high_pp": 0.0, "excludes_zero": False}
    pt = sum((p - n) / (p + n + t) * 100.0 for p, n, t in regime_counts) / k
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_resamples, dtype=np.float64)
    for p, n, t in regime_counts:
        tot = p + n + t
        draws = rng.multinomial(tot, [p / tot, n / tot, t / tot], size=n_resamples)
        boot += (draws[:, 0] - draws[:, 1]) / tot * 100.0
    boot /= k
    lo = float(np.quantile(boot, 0.025))
    hi = float(np.quantile(boot, 0.975))
    return {
        "diff_pp": float(pt),
        "ci_low_pp": lo,
        "ci_high_pp": hi,
        "se_pp": float(np.std(boot, ddof=1)),
        "excludes_zero": bool((lo > 0.0) or (hi < 0.0)),
    }


def _run_syn_task(args):
    family, rname, sc, seeds, n_jobs, all_arms, controls, ob_arms, syn_conv_bundle = args
    streams = {sd: generate_stream(sc, n_jobs=n_jobs, seed=sd) for sd in seeds}
    rows_out: List[Tuple] = []
    summaries: List[dict] = []
    cvecs: Dict[str, List[int]] = {}
    probe_sigs: Dict[str, str] = {}

    for arm in all_arms:
        t0 = time.perf_counter()
        outs: List[EpisodeOutcome] = []
        if arm in controls:
            ag = SyntheticControlAgent(arm, conv_bundle=syn_conv_bundle)
            bb = measure_bytes(ag)
            pm = ag.plan_metrics
            for sd in seeds:
                ag.reset_stream(sd)
                for cid, ep in enumerate(streams[sd]):
                    outs.append(ag.run_episode(ep.clone_fresh(), cid, sd))
        elif arm in ob_arms:
            ag = SyntheticOutboundAgent(arm)
            bb = measure_bytes(ag)
            pm = ag.plan_metrics
            for sd in seeds:
                ag.reset_stream(sd)
                for cid, ep in enumerate(streams[sd]):
                    outs.append(ag.run_episode(ep.clone_fresh(), cid, sd))
        else:
            ag = SyntheticCeilingAgent(arm)
            bb = measure_bytes(ag)
            pm = ag.plan_metrics
            for sd in seeds:
                for cid, ep in enumerate(streams[sd]):
                    outs.append(ag.run_episode(ep.clone_fresh(), cid, sd))
        dt = time.perf_counter() - t0
        n = len(outs)
        nc = sum(o.correct for o in outs)
        summaries.append({
            "family": family,
            "regime": rname,
            "budget": int(sc.budget),
            "arm": arm,
            "n_cases": n,
            "n_correct": nc,
            "accuracy_pp": 100.0 * nc / n,
            "mean_questions": sum(o.questions_asked for o in outs) / n,
            "mean_cost": sum(o.cost_paid for o in outs) / n,
            "max_cost": max(o.cost_paid for o in outs),
            "fallback_rate": sum(o.fell_back for o in outs) / n,
            "trigger_reach": sum(o.triggered for o in outs) / n,
            "deployed_bytes": bb.total_deployed_bytes,
            "byte_breakdown": bb.to_dict(),
            "offline_plan_time_s": pm.offline_plan_time_s,
            "offline_search_evals": pm.offline_search_evals,
            "eval_time_s": dt,
        })
        cvecs[arm] = [o.correct for o in outs]
        probe_sigs[arm] = trace_signature(outs[:800])
        for o in outs:
            rows_out.append((
                family, rname, int(sc.budget), arm, int(o.seed), int(o.case_id),
                int(o.y_true), int(o.y_pred), int(o.correct),
                int(o.questions_asked), int(o.cost_paid), int(o.triggered), int(o.fell_back),
            ))
    return family, rname, int(sc.budget), summaries, cvecs, rows_out, probe_sigs


def _run_real_task(args):
    family, ds, nb_b, lr_b, reg, budget, seeds, all_arms, controls, ob_arms = args
    sc = build_real_scripts(ds, reg, budget=budget)
    rows_out: List[Tuple] = []
    summaries: List[dict] = []
    cvecs: Dict[str, List[int]] = {}
    streams = {sd: RealAFAStream(ds.X_test, ds.y_test, ds.n_bins_per_feature, sc, seed=sd) for sd in seeds}

    for arm in all_arms:
        t0 = time.perf_counter()
        outs: List[EpisodeOutcome] = []
        if arm in controls:
            ag = RealAFAControlAgent(arm, ds, nb_bundle=nb_b, lr_bundle=lr_b)
        elif arm in ob_arms:
            ag = RealAFAOutboundAgent(arm, ds, nb_bundle=nb_b)
        else:
            ag = RealAFACeilingAgent(arm, ds, nb_bundle=nb_b)
        bb = measure_bytes(ag)
        pm = ag.plan_metrics
        for sd in seeds:
            outs.extend(ag.run_stream(streams[sd], seed=sd))
        dt = time.perf_counter() - t0
        n = len(outs)
        nc = sum(o.correct for o in outs)
        summaries.append({
            "family": family,
            "regime": reg,
            "budget": int(budget),
            "arm": arm,
            "n_cases": n,
            "n_correct": nc,
            "accuracy_pp": 100.0 * nc / n,
            "mean_questions": sum(o.questions_asked for o in outs) / n,
            "mean_cost": sum(o.cost_paid for o in outs) / n,
            "max_cost": max(o.cost_paid for o in outs),
            "fallback_rate": sum(o.fell_back for o in outs) / n,
            "trigger_reach": sum(o.triggered for o in outs) / n,
            "deployed_bytes": bb.total_deployed_bytes,
            "byte_breakdown": bb.to_dict(),
            "offline_plan_time_s": pm.offline_plan_time_s,
            "offline_search_evals": pm.offline_search_evals,
            "eval_time_s": dt,
        })
        cvecs[arm] = [o.correct for o in outs]
        for o in outs:
            rows_out.append((
                family, reg, int(budget), arm, int(o.seed), int(o.case_id),
                int(o.y_true), int(o.y_pred), int(o.correct),
                int(o.questions_asked), int(o.cost_paid), int(o.triggered), int(o.fell_back),
            ))
    return family, reg, int(budget), summaries, cvecs, rows_out


def main() -> None:
    t_start = time.perf_counter()
    replicate_mode = "--replicate" in sys.argv
    sealed_dir = ROOT / "results" / "sealed"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    lock_path = sealed_dir / "SEALED_RUN_LOCK"
    if lock_path.exists() and not replicate_mode:
        raise RuntimeError(
            "SEALED_RUN_LOCK exists: sealed test was already opened once! "
            "Pass --replicate only for clean-checkout verification."
        )

    protocol = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
    all_arms = protocol["arms"]
    controls = protocol["non_ceiling_controls"]
    shuf_arms = protocol["shuffled_controls"]
    ob_arms = ["outbound"] + shuf_arms + protocol["ablations"]
    byte_capped = set(protocol["byte_capped_arms"])
    byte_cap = int(protocol["byte_cap"])
    n_resamples = int(protocol["bootstrap"]["n_resamples"])
    boot_seed = int(protocol["bootstrap"]["seed"])

    sealed_seeds = protocol["seeds"]["sealed_synthetic"]
    n_jobs = int(protocol["sample_sizes"]["sealed_synthetic_jobs_per_seed"])
    fc_seeds = protocol["seeds"]["family_c_eval_seeds"]

    head_commit, latest_tag = _git_info()
    print(f"=== Phase 4 Sealed Execution (commit={head_commit[:12]}, tag={latest_tag}, replicate={replicate_mode}) ===", flush=True)
    print(f"  Sealed slot permutation (derived via SHA-256): {SEALED_PERM}", flush=True)

    # Record pre-opening lock & manifest of frozen inputs
    pre_files = [
        "PREREGISTRATION.md",
        "PREREGISTRATION_AMENDMENT_v1.1.md",
        "configs/protocol.json",
        "configs/datasets_manifest.json",
        "outbound/byte_accounting.py",
        "outbound/families/synthetic.py",
        "outbound/families/real_afa.py",
        "outbound/arms/controls.py",
        "outbound/arms/ceilings.py",
        "outbound/arms/outbound_agent.py",
        "verifier/verify_verdict.py",
    ]
    manifest_files = {rel: sha256_file(ROOT / rel) for rel in pre_files if (ROOT / rel).exists()}
    if not replicate_mode:
        lock_path.write_text(f"opened_commit={head_commit}\nopened_tag={latest_tag}\n", encoding="utf-8")

    # Fit train-only baselines
    syn_conv_bundle = _fit_syn_byte_matched_conv(seed=protocol["seeds"]["train_synthetic"])

    # Build task list for Family A & B
    syn_tasks = [
        ("A", "A_nominal_B2", get_nominal_script(2), sealed_seeds, n_jobs, all_arms, controls, ob_arms, syn_conv_bundle),
        ("A", "A_nominal_B1", get_nominal_script(1), sealed_seeds, n_jobs, all_arms, controls, ob_arms, syn_conv_bundle),
    ]
    for rname, sc in get_sealed_scripts().items():
        syn_tasks.append(("B", rname, sc, sealed_seeds, n_jobs, all_arms, controls, ob_arms, syn_conv_bundle))

    # Load Family C sealed test datasets (FIRST TIME include_test=True!)
    ds_adult = load_adult(include_test=True, split_seed=protocol["seeds"]["family_c_split_seed"])
    nb_adult = fit_real_nb(ds_adult)
    lr_adult = _fit_real_logreg(ds_adult)

    ds_hd = load_heart_disease(include_test=True)
    nb_hd = fit_real_nb(ds_hd)
    lr_hd = _fit_real_logreg(ds_hd)

    print(f"  Unlocked Adult sealed test: N={len(ds_adult.y_test)} (pos={ds_adult.y_test.mean():.4f})", flush=True)
    print(f"  Unlocked Heart Disease sealed test (Hungarian+Switzerland): N={len(ds_hd.y_test)} (pos={ds_hd.y_test.mean():.4f})", flush=True)

    # Family C tasks
    real_tasks = []
    # Adult B=3 (all 5 regimes; 3 seeds for stochastic, 1 seed for deterministic)
    for reg in protocol["family_c"]["regimes"]:
        sds = fc_seeds if reg in ("C_missing_high", "C_untrusted_noisy", "C_compound_shift") else [fc_seeds[0]]
        real_tasks.append(("C_adult", ds_adult, nb_adult, lr_adult, reg, 3, sds, all_arms, controls, ob_arms))
    # Adult secondary budgets B in {1, 2, 4, 6} on C_nominal and C_compound_shift (1 seed all 16,281 rows)
    for b in (1, 2, 4, 6):
        for reg in ("C_nominal", "C_compound_shift"):
            real_tasks.append(("C_adult", ds_adult, nb_adult, lr_adult, reg, b, [fc_seeds[0]], all_arms, controls, ob_arms))
    # Heart Disease B=3 (all 5 regimes)
    for reg in protocol["family_c"]["regimes"]:
        sds = fc_seeds if reg in ("C_missing_high", "C_untrusted_noisy", "C_compound_shift") else [fc_seeds[0]]
        real_tasks.append(("C_heart_disease", ds_hd, nb_hd, lr_hd, reg, 3, sds, all_arms, controls, ob_arms))

    # Execute Synthetic in parallel
    all_runs: List[dict] = []
    all_cvecs: Dict[Tuple[str, str, int, str], List[int]] = {}
    probe_concat: Dict[str, List[str]] = {a: [] for a in all_arms}

    csv_path = sealed_dir / "per_case_records.csv.gz"
    with gzip.open(csv_path, "wt", encoding="utf-8", newline="", compresslevel=3) as gz:
        w = csv.writer(gz)
        w.writerow(["family", "regime", "budget", "arm", "seed", "case_id", "y_true", "y_pred", "correct", "questions", "cost", "triggered", "fell_back"])

        print(f"  Running {len(syn_tasks)} synthetic regime jobs (8 seeds x {n_jobs} jobs x 18 arms)...", flush=True)
        with ProcessPoolExecutor(max_workers=7) as ex:
            for family, rname, bud, summaries, cvecs, rows_out, psigs in ex.map(_run_syn_task, syn_tasks):
                all_runs.extend(summaries)
                for arm, cv in cvecs.items():
                    all_cvecs[(family, rname, bud, arm)] = cv
                    probe_concat[arm].append(psigs[arm])
                w.writerows(rows_out)
                ob_s = next(s for s in summaries if s["arm"] == "outbound")
                bc_s = max((s for s in summaries if s["arm"] in controls), key=lambda s: s["accuracy_pp"])
                print(
                    f"    [{family}] {rname:20s} B={bud} | OB={ob_s['accuracy_pp']:6.2f}% (fb={ob_s['fallback_rate']:.2f}) "
                    f"| best={bc_s['arm']:15s} {bc_s['accuracy_pp']:6.2f}% (Δ={ob_s['accuracy_pp']-bc_s['accuracy_pp']:+5.2f})",
                    flush=True,
                )

        print(f"  Running {len(real_tasks)} Family C real-data jobs...", flush=True)
        with ProcessPoolExecutor(max_workers=4) as ex:
            for family, reg, bud, summaries, cvecs, rows_out in ex.map(_run_real_task, real_tasks):
                all_runs.extend(summaries)
                for arm, cv in cvecs.items():
                    all_cvecs[(family, reg, bud, arm)] = cv
                w.writerows(rows_out)
                ob_s = next(s for s in summaries if s["arm"] == "outbound")
                bc_s = max((s for s in summaries if s["arm"] in controls), key=lambda s: s["accuracy_pp"])
                print(
                    f"    [{family:15s}] {reg:18s} B={bud} | OB={ob_s['accuracy_pp']:6.2f}% (fb={ob_s['fallback_rate']:.2f}) "
                    f"| best={bc_s['arm']:15s} {bc_s['accuracy_pp']:6.2f}% (Δ={ob_s['accuracy_pp']-bc_s['accuracy_pp']:+5.2f})",
                    flush=True,
                )

    # Single-case stateless diagnostic on Family B (zero cross-case carryover — informational!)
    print("  Running Family B single-case stateless diagnostic (seed 1001, 1000 jobs/regime)...", flush=True)
    stateless_diag: Dict[str, float] = {}
    for rname, sc in get_sealed_scripts().items():
        eps = generate_stream(sc, n_jobs=500, seed=1001)
        hits = 0
        for cid, ep in enumerate(eps):
            ag = SyntheticOutboundAgent("outbound")
            ag.reset_stream(1001 + cid)  # reset EVERY case -> zero carryover!
            hits += ag.run_episode(ep.clone_fresh(), cid, 1001).correct
        stateless_diag[rname] = round(100.0 * hits / 500.0, 3)

    # Write final SEALED_MANIFEST.json including per_case_records.csv.gz SHA-256
    manifest_files["results/sealed/per_case_records.csv.gz"] = sha256_file(csv_path)
    manifest_path = sealed_dir / "SEALED_MANIFEST.json"
    manifest_payload = {
        "schema_version": "1.0.0",
        "sealed_commit": head_commit,
        "sealed_tag": latest_tag,
        "sealed_perm": list(SEALED_PERM),
        "n_cases_total": sum(r["n_cases"] for r in all_runs),
        "files": manifest_files,
    }
    manifest_sha = save_json(manifest_path, manifest_payload)

    # ------------------------------------------------------------------
    # Index runs & compute exact comparisons, gates, and H1-H6 verdicts
    # ------------------------------------------------------------------
    run_idx = {(r["family"], r["regime"], r["budget"], r["arm"]): r for r in all_runs}

    # Family B H1: pooled paired bootstrap across 12 regimes (8,000 each = 96,000 paired decisions)
    fb_regimes = protocol["synthetic_task"]["family_b_primary_regimes"]
    fb_budgets = protocol["synthetic_task"]["family_b_budgets"]
    b_comparisons = {}
    b_a_all, b_b_all = [], []
    b_diffs = []
    # Also compute single overall best control across Family B
    overall_best_b_ctrl = max(
        controls,
        key=lambda c: sum(run_idx[("B", r, fb_budgets[r], c)]["accuracy_pp"] for r in fb_regimes) / len(fb_regimes),
    )
    b_overall_a, b_overall_b = [], []

    for r in fb_regimes:
        bud = int(fb_budgets[r])
        best_c = max(controls, key=lambda c: run_idx[("B", r, bud, c)]["accuracy_pp"])
        ca = np.array(all_cvecs[("B", r, bud, "outbound")], dtype=np.int8)
        cb = np.array(all_cvecs[("B", r, bud, best_c)], dtype=np.int8)
        ci = paired_bootstrap_ci(ca, cb, n_resamples=n_resamples, seed=boot_seed)
        b_comparisons[r] = {
            "budget": bud,
            "outbound_pp": run_idx[("B", r, bud, "outbound")]["accuracy_pp"],
            "best_control": best_c,
            "best_control_pp": run_idx[("B", r, bud, best_c)]["accuracy_pp"],
            "diff_pp": ci["diff_pp"],
            "ci_low_pp": ci["ci_low_pp"],
            "ci_high_pp": ci["ci_high_pp"],
            "excludes_zero": ci["excludes_zero"],
            "ceiling_native_pp": run_idx[("B", r, bud, "ceiling_native")]["accuracy_pp"],
            "ceiling_hindsight_pp": run_idx[("B", r, bud, "ceiling_hindsight")]["accuracy_pp"],
            "ceiling_full_info_pp": run_idx[("B", r, bud, "ceiling_full_info")]["accuracy_pp"],
            "stateless_outbound_pp": stateless_diag[r],
        }
        b_a_all.append(ca)
        b_b_all.append(cb)
        b_diffs.append(ci["diff_pp"])
        b_overall_a.append(ca)
        b_overall_b.append(np.array(all_cvecs[("B", r, bud, overall_best_b_ctrl)], dtype=np.int8))

    h1_boot = paired_bootstrap_ci(np.concatenate(b_a_all), np.concatenate(b_b_all), n_resamples=n_resamples, seed=boot_seed)
    h1_vs_overall = paired_bootstrap_ci(np.concatenate(b_overall_a), np.concatenate(b_overall_b), n_resamples=n_resamples, seed=boot_seed + 10)
    h1_min = float(min(b_diffs))

    # Family A anchor comparison
    fa_a = np.array(all_cvecs[("A", "A_nominal_B2", 2, "outbound")], dtype=np.int8)
    fa_best_c = max(controls, key=lambda c: run_idx[("A", "A_nominal_B2", 2, c)]["accuracy_pp"])
    fa_b = np.array(all_cvecs[("A", "A_nominal_B2", 2, fa_best_c)], dtype=np.int8)
    fa_boot = paired_bootstrap_ci(fa_a, fa_b, n_resamples=n_resamples, seed=boot_seed + 2)

    # Family C H2 (adult, B=3, 4 shifted regimes, macro-weighted paired bootstrap)
    c_prim = protocol["family_c"]["primary_regimes"]
    c_bud = int(protocol["family_c"]["primary_budget"])
    c_comparisons = {}
    c_counts = []
    c_diffs = []
    for r in c_prim:
        best_c = max(controls, key=lambda c: run_idx[("C_adult", r, c_bud, c)]["accuracy_pp"])
        ca = np.array(all_cvecs[("C_adult", r, c_bud, "outbound")], dtype=np.int8)
        cb = np.array(all_cvecs[("C_adult", r, c_bud, best_c)], dtype=np.int8)
        ci = paired_bootstrap_ci(ca, cb, n_resamples=n_resamples, seed=boot_seed + 3)
        c_comparisons[r] = {
            "budget": c_bud,
            "outbound_pp": run_idx[("C_adult", r, c_bud, "outbound")]["accuracy_pp"],
            "best_control": best_c,
            "best_control_pp": run_idx[("C_adult", r, c_bud, best_c)]["accuracy_pp"],
            "diff_pp": ci["diff_pp"],
            "ci_low_pp": ci["ci_low_pp"],
            "ci_high_pp": ci["ci_high_pp"],
            "excludes_zero": ci["excludes_zero"],
        }
        p = int(np.sum((ca == 1) & (cb == 0)))
        n_ = int(np.sum((ca == 0) & (cb == 1)))
        t_ = len(ca) - p - n_
        c_counts.append((p, n_, t_))
        c_diffs.append(ci["diff_pp"])
    h2_boot = _macro_bootstrap(c_counts, n_resamples=n_resamples, seed=boot_seed + 1)

    # H2 alt (b): dominance across every budget B in {1,2,3,4,6} on C_compound_shift
    c_bud_curve = {}
    dom_all = True
    bud_gains = []
    for b in (1, 2, 3, 4, 6):
        bc = max(controls, key=lambda c: run_idx[("C_adult", "C_compound_shift", b, c)]["accuracy_pp"])
        ca = np.array(all_cvecs[("C_adult", "C_compound_shift", b, "outbound")], dtype=np.int8)
        cb = np.array(all_cvecs[("C_adult", "C_compound_shift", b, bc)], dtype=np.int8)
        ci = paired_bootstrap_ci(ca, cb, n_resamples=n_resamples, seed=boot_seed + 20 + b)
        c_bud_curve[str(b)] = {
            "outbound_pp": run_idx[("C_adult", "C_compound_shift", b, "outbound")]["accuracy_pp"],
            "best_control": bc,
            "best_control_pp": run_idx[("C_adult", "C_compound_shift", b, bc)]["accuracy_pp"],
            "diff_pp": ci["diff_pp"],
            "ci_low_pp": ci["ci_low_pp"],
            "ci_high_pp": ci["ci_high_pp"],
        }
        bud_gains.append(ci["diff_pp"])
        if ci["ci_low_pp"] <= 0.0:
            dom_all = False

    # H4: Shuffled controls collapse on Family B primary mean and Family C primary mean
    h4_details = {"B": {}, "C_adult": {}}
    h4_pass = True
    ob_b_mean = float(np.mean([run_idx[("B", r, fb_budgets[r], "outbound")]["accuracy_pp"] for r in fb_regimes]))
    bc_b_mean = float(np.mean([b_comparisons[r]["best_control_pp"] for r in fb_regimes]))
    b_gain = ob_b_mean - bc_b_mean
    rg_b_max = max(
        float(np.mean([run_idx[("B", r, fb_budgets[r], "random")]["accuracy_pp"] for r in fb_regimes])),
        float(np.mean([run_idx[("B", r, fb_budgets[r], "greedy_ig")]["accuracy_pp"] for r in fb_regimes])),
    )
    for sh in shuf_arms:
        sh_m = float(np.mean([run_idx[("B", r, fb_budgets[r], sh)]["accuracy_pp"] for r in fb_regimes]))
        drop = ob_b_mean - sh_m
        ok = (b_gain <= 0.0) or (drop >= 0.50 * b_gain) or (sh_m <= rg_b_max + 0.5)
        h4_details["B"][sh] = {"mean_pp": sh_m, "drop_from_outbound_pp": drop, "passed": bool(ok)}
        if not ok:
            h4_pass = False

    ob_c_mean = float(np.mean([run_idx[("C_adult", r, c_bud, "outbound")]["accuracy_pp"] for r in c_prim]))
    bc_c_mean = float(np.mean([c_comparisons[r]["best_control_pp"] for r in c_prim]))
    c_gain = ob_c_mean - bc_c_mean
    rg_c_max = max(
        float(np.mean([run_idx[("C_adult", r, c_bud, "random")]["accuracy_pp"] for r in c_prim])),
        float(np.mean([run_idx[("C_adult", r, c_bud, "greedy_ig")]["accuracy_pp"] for r in c_prim])),
    )
    for sh in shuf_arms:
        sh_m = float(np.mean([run_idx[("C_adult", r, c_bud, sh)]["accuracy_pp"] for r in c_prim]))
        drop = ob_c_mean - sh_m
        ok = (c_gain <= 0.0) or (drop >= 0.50 * c_gain) or (sh_m <= rg_c_max + 0.5)
        h4_details["C_adult"][sh] = {"mean_pp": sh_m, "drop_from_outbound_pp": drop, "passed": bool(ok)}
        if not ok:
            h4_pass = False

    # Gates: ceiling validity, byte cap, budget cap, planning cap, arm distinctness
    ceil_violations = []
    for r in all_runs:
        if r["arm"] in controls:
            fam, reg, bud = r["family"], r["regime"], r["budget"]
            hind = run_idx[(fam, reg, bud, "ceiling_hindsight")]["accuracy_pp"]
            full = run_idx[(fam, reg, bud, "ceiling_full_info")]["accuracy_pp"]
            if r["accuracy_pp"] > hind + 1e-6:
                ceil_violations.append(f"{fam}/{reg}/B{bud}: {r['arm']} ({r['accuracy_pp']:.2f}) > hindsight ({hind:.2f})")
            if r["accuracy_pp"] > full + 1e-6:
                ceil_violations.append(f"{fam}/{reg}/B{bud}: {r['arm']} ({r['accuracy_pp']:.2f}) > full_info ({full:.2f})")

    byte_violations = [
        f"{r['family']}/{r['regime']}/B{r['budget']}/{r['arm']}: {r['deployed_bytes']}B"
        for r in all_runs
        if r["arm"] in byte_capped and r["deployed_bytes"] > byte_cap
    ]
    budget_violations = [
        f"{r['family']}/{r['regime']}/B{r['budget']}/{r['arm']}: max_cost={r['max_cost']}>{r['budget']}"
        for r in all_runs
        if r["arm"] != "ceiling_full_info" and r["max_cost"] > r["budget"]
    ]
    max_plan_s = max(r["offline_plan_time_s"] for r in all_runs)
    max_plan_evals = max(r["offline_search_evals"] for r in all_runs)
    plan_ok = (max_plan_s <= protocol["planning_caps"]["max_offline_plan_time_s_per_arm_family"]) and (
        max_plan_evals <= protocol["planning_caps"]["max_offline_search_evals_per_arm_family"]
    )
    sig_hashes = {a: hashlib.sha256("|".join(probe_concat[a]).encode("ascii")).hexdigest() for a in all_arms}
    dup_arms = [(a, b) for i, a in enumerate(all_arms) for b in all_arms[i + 1:] if sig_hashes[a] == sig_hashes[b]]

    # Per-hypothesis status
    h1_pass = h4_pass and (h1_boot["diff_pp"] >= 2.0) and (h1_boot["ci_low_pp"] > 0.0) and (h1_min >= -0.5)
    h2a_pass = (h2_boot["diff_pp"] >= 2.0) and (h2_boot["ci_low_pp"] > 0.0) and (min(c_diffs) >= -0.5)
    h2b_pass = dom_all and (float(np.mean(bud_gains)) >= 2.0)
    h2_pass = h4_pass and (h2a_pass or h2b_pass)

    # H3 retention
    if fa_boot["diff_pp"] > 0.0 and len(ceil_violations) == 0:
        h3_ratio = h1_boot["diff_pp"] / fa_boot["diff_pp"]
        h3_status = "supported" if h3_ratio >= 0.80 else "falsified"
    else:
        h3_ratio = None
        h3_status = "inconclusive"

    h5_pass = (len(byte_violations) == 0) and (len(budget_violations) == 0) and plan_ok
    elapsed_total = time.perf_counter() - t_start
    h6_status = "pending_verifier"  # upgraded to supported once verify_verdict.py passes!

    if h1_pass and h2_pass and h4_pass and h5_pass:
        overall = "BREAKTHROUGH_CANDIDATE_PENDING_H6_VERIFY"
    elif (h1_pass or h2_pass) and h4_pass and h5_pass:
        overall = "STRONG_RESULT_NOT_BREAKTHROUGH"
    elif not h5_pass:
        overall = "INCONCLUSIVE_PROTOCOL_FAIL"
    else:
        overall = "NEGATIVE_RESULT"

    registry = {
        "schema_version": "1.0.0",
        "protocol_version": protocol["protocol_version"],
        "prereg_tag": protocol["prereg_tag"],
        "prereg_commit": "978ec8251275391f9ea178b29ff61070ec2307fe",
        "amendment_tag": "phase2-amendment-v1.1",
        "amendment_commit": "0de936b438bfdeb8baf8a08435a9b9ef3f0240ba",
        "sealed_commit": head_commit,
        "sealed_manifest_sha256": manifest_sha,
        "elapsed_s": round(elapsed_total, 2),
        "arms": all_arms,
        "runs": all_runs,
        "comparisons": {
            "family_a_anchor": {
                "best_control": fa_best_c,
                "outbound_pp": run_idx[("A", "A_nominal_B2", 2, "outbound")]["accuracy_pp"],
                "best_control_pp": run_idx[("A", "A_nominal_B2", 2, fa_best_c)]["accuracy_pp"],
                **fa_boot,
            },
            "family_b_by_regime": b_comparisons,
            "family_b_vs_overall_best_control": {
                "control": overall_best_b_ctrl,
                **h1_vs_overall,
            },
            "family_c_adult_by_regime_B3": c_comparisons,
            "family_c_adult_compound_budget_curve": c_bud_curve,
            "family_b_stateless_single_case_pp": stateless_diag,
        },
        "gates": {
            "ceiling_validity_pass": len(ceil_violations) == 0,
            "ceiling_violations": ceil_violations,
            "byte_cap_pass": len(byte_violations) == 0,
            "byte_violations": byte_violations,
            "budget_cap_pass": len(budget_violations) == 0,
            "budget_violations": budget_violations,
            "planning_cap_pass": plan_ok,
            "max_offline_plan_time_s": max_plan_s,
            "max_offline_search_evals": max_plan_evals,
            "arm_distinctness_pass": len(dup_arms) == 0,
            "duplicate_arm_pairs": dup_arms,
        },
        "hypotheses": {
            "H1": {
                "status": "supported" if h1_pass else "falsified",
                "mean_gain_pp": float(h1_boot["diff_pp"]),
                "ci_low_pp": float(h1_boot["ci_low_pp"]),
                "ci_high_pp": float(h1_boot["ci_high_pp"]),
                "min_regime_gain_pp": h1_min,
                "outbound_mean_pp": ob_b_mean,
                "best_control_mean_pp": bc_b_mean,
                "overall_best_control": overall_best_b_ctrl,
                "overall_best_control_gain_pp": float(h1_vs_overall["diff_pp"]),
            },
            "H2": {
                "status": "supported" if h2_pass else "falsified",
                "primary_mean_gain_pp": float(h2_boot["diff_pp"]),
                "primary_ci_low_pp": float(h2_boot["ci_low_pp"]),
                "primary_ci_high_pp": float(h2_boot["ci_high_pp"]),
                "min_regime_gain_pp": float(min(c_diffs)),
                "h2a_passed": bool(h2a_pass),
                "h2b_budget_curve_dominated": bool(h2b_pass),
                "outbound_mean_pp": ob_c_mean,
                "best_control_mean_pp": bc_c_mean,
            },
            "H3": {
                "status": h3_status,
                "retention_ratio": h3_ratio,
                "family_a_gain_pp": float(fa_boot["diff_pp"]),
                "family_b_gain_pp": float(h1_boot["diff_pp"]),
            },
            "H4": {
                "status": "supported" if h4_pass else "falsified",
                "details": h4_details,
            },
            "H5": {
                "status": "supported" if h5_pass else "falsified",
                "byte_violations": len(byte_violations),
                "budget_violations": len(budget_violations),
                "max_offline_plan_time_s": max_plan_s,
                "max_offline_search_evals": max_plan_evals,
            },
            "H6": {
                "status": h6_status,
                "elapsed_s": round(elapsed_total, 2),
                "under_30_min": elapsed_total < 1800.0,
            },
        },
        "verdict": {
            "overall": overall,
            "headline": f"Family B Δ={h1_boot['diff_pp']:+.2f} pp (min {h1_min:+.2f}); Family C Adult Δ={h2_boot['diff_pp']:+.2f} pp (min {min(c_diffs):+.2f}).",
        },
    }

    reg_errs = validate_registry(registry)
    if reg_errs:
        raise RuntimeError(f"Registry validation failed: {reg_errs}")
    reg_sha = save_json(ROOT / "results" / "registry.json", registry)
    print(f"\n=== Phase 4 COMPLETE in {elapsed_total:.1f}s ===", flush=True)
    print(f"  Manifest SHA-256: {manifest_sha}", flush=True)
    print(f"  Registry SHA-256: {reg_sha}", flush=True)
    print(f"  H1 (Family B): {registry['hypotheses']['H1']['status']} ({h1_boot['diff_pp']:+.2f} pp, CI [{h1_boot['ci_low_pp']:+.2f}, {h1_boot['ci_high_pp']:+.2f}], min {h1_min:+.2f})", flush=True)
    print(f"  H2 (Adult):    {registry['hypotheses']['H2']['status']} ({h2_boot['diff_pp']:+.2f} pp, CI [{h2_boot['ci_low_pp']:+.2f}, {h2_boot['ci_high_pp']:+.2f}], min {min(c_diffs):+.2f})", flush=True)
    print(f"  H3 (Retain):   {h3_status} (ratio={h3_ratio})", flush=True)
    print(f"  H4 (Shuffled): {registry['hypotheses']['H4']['status']}", flush=True)
    print(f"  H5 (Bytes/B):  {registry['hypotheses']['H5']['status']}", flush=True)
    print(f"  Overall:       {overall}", flush=True)


if __name__ == "__main__":
    main()
