"""v2 Sealed Runner: opens Bank Marketing final-20% future test and Wine Quality red wine ONCE."""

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

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from outbound.byte_accounting import measure_bytes
from outbound.arms.base import EpisodeOutcome, trace_signature
from outbound.registry import save_json, sha256_file
from outbound.stats import paired_bootstrap_ci
from v2.outbound_v2.data import V2Stream, build_v2_script, load_online_shoppers, load_wine_quality
from v2.outbound_v2.arms import V2Agent, fit_core_models


def _git_info() -> Tuple[str, str]:
    try:
        c = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        t = subprocess.check_output(["git", "tag", "--sort=-creatordate"], cwd=ROOT, text=True).strip().splitlines()[0]
        return c, t
    except Exception:
        return "unknown", "unknown"


def _macro_boot(counts: List[Tuple[int, int, int]], n_resamples: int, seed: int) -> Dict[str, float]:
    k = len(counts)
    pt = sum((p - n) / (p + n + t) * 100.0 for p, n, t in counts) / k
    rng = np.random.default_rng(seed)
    boot = np.zeros(n_resamples, dtype=np.float64)
    for p, n, t in counts:
        tot = p + n + t
        draws = rng.multinomial(tot, [p / tot, n / tot, t / tot], size=n_resamples)
        boot += (draws[:, 0] - draws[:, 1]) / tot * 100.0
    boot /= k
    lo = float(np.quantile(boot, 0.025))
    hi = float(np.quantile(boot, 0.975))
    return {"diff_pp": float(pt), "ci_low_pp": lo, "ci_high_pp": hi, "excludes_zero": bool((lo > 0.0) or (hi < 0.0))}


def _bal_acc(outs: List[EpisodeOutcome]) -> float:
    pt = sum(1 for o in outs if o.y_true == 1)
    nt = sum(1 for o in outs if o.y_true == 0)
    tpr = sum(1 for o in outs if o.y_true == 1 and o.y_pred == 1) / max(1, pt)
    tnr = sum(1 for o in outs if o.y_true == 0 and o.y_pred == 0) / max(1, nt)
    return 50.0 * (tpr + tnr)


def _run_task(args):
    ds, core_ok, core_sh, reg, bud, seeds, arms = args
    sc = build_v2_script(ds, reg, bud)
    streams = {sd: V2Stream(ds.X_test, ds.y_test, ds.n_bins_per_feature, sc, seed=sd) for sd in seeds}
    rows_out = []
    summaries = []
    cvecs = {}
    psigs = {}
    for a in arms:
        t0 = time.perf_counter()
        ag = V2Agent(a, ds, core_sh if a == "shuffled_labels" else core_ok)
        bb = measure_bytes(ag)
        outs: List[EpisodeOutcome] = []
        for sd in seeds:
            outs.extend(ag.run_stream(streams[sd], seed=sd))
        dt = time.perf_counter() - t0
        n = len(outs)
        nc = sum(o.correct for o in outs)
        summaries.append({
            "dataset": ds.name, "regime": reg, "budget": int(bud), "arm": a,
            "n_cases": n, "n_correct": nc, "accuracy_pp": 100.0 * nc / n,
            "balanced_acc_pp": _bal_acc(outs),
            "mean_questions": sum(o.questions_asked for o in outs) / n,
            "mean_cost": sum(o.cost_paid for o in outs) / n,
            "max_cost": max(o.cost_paid for o in outs),
            "fallback_rate": sum(o.fell_back for o in outs) / n,
            "deployed_bytes": bb.total_deployed_bytes,
            "byte_breakdown": bb.to_dict(),
            "offline_plan_time_s": ag.plan_metrics.offline_plan_time_s,
            "eval_time_s": dt,
        })
        cvecs[a] = [o.correct for o in outs]
        psigs[a] = trace_signature(outs[:200])
        for o in outs:
            rows_out.append((
                ds.name, reg, int(bud), a, int(o.seed), int(o.case_id),
                int(o.y_true), int(o.y_pred), int(o.correct),
                int(o.questions_asked), int(o.cost_paid), int(o.triggered), int(o.fell_back),
            ))
    return ds.name, reg, int(bud), summaries, cvecs, rows_out, psigs


def main() -> None:
    t0 = time.perf_counter()
    replicate = "--replicate" in sys.argv
    v2_dir = ROOT / "v2"
    sealed_dir = v2_dir / "results" / "sealed"
    sealed_dir.mkdir(parents=True, exist_ok=True)
    lock = sealed_dir / "SEALED_V2_LOCK"
    if lock.exists() and not replicate:
        raise RuntimeError("SEALED_V2_LOCK exists! Pass --replicate only for replication.")

    proto = json.loads((v2_dir / "configs" / "protocol_v2.json").read_text(encoding="utf-8"))
    arms = proto["arms"]
    controls = proto["non_ceiling_controls"]
    shuf_arms = proto["shuffled_controls"]
    byte_capped = set(proto["byte_capped_arms"])
    byte_cap = int(proto["byte_cap"])
    n_res = int(proto["bootstrap"]["n_resamples"])
    bseed = int(proto["bootstrap"]["seed"])

    commit, tag = _git_info()
    print(f"=== v2 Sealed Execution (commit={commit[:12]}, tag={tag}) ===", flush=True)
    if not replicate:
        lock.write_text(f"opened_commit={commit}\nopened_tag={tag}\n", encoding="utf-8")

    pre_files = [
        "v2/PREREGISTRATION_v2.md",
        "v2/PREREGISTRATION_AMENDMENT_v2.1.md",
        "v2/configs/protocol_v2.json",
        "v2/configs/datasets_manifest_v2.json",
        "v2/outbound_v2/data.py",
        "v2/outbound_v2/arms.py",
        "v2/verifier/verify_v2.py",
    ]
    man_files = {rel: sha256_file(ROOT / rel) for rel in pre_files}

    ds_shop = load_online_shoppers(include_test=True)
    core_shop_ok = fit_core_models(ds_shop, shuffled_labels=False, seed=42)
    core_shop_sh = fit_core_models(ds_shop, shuffled_labels=True, seed=42)
    ds_wine = load_wine_quality(include_test=True, split_seed=42)
    core_wine_ok = fit_core_models(ds_wine, shuffled_labels=False, seed=42)
    core_wine_sh = fit_core_models(ds_wine, shuffled_labels=True, seed=42)

    print(f"  Unlocked online_shoppers Nov-Dec sealed_test: N={len(ds_shop.y_test)} pos={ds_shop.y_test.mean():.4f} (maj={100*max(ds_shop.y_test.mean(),1-ds_shop.y_test.mean()):.2f}%)", flush=True)
    print(f"  Unlocked wine_quality red sealed_test: N={len(ds_wine.y_test)} pos={ds_wine.y_test.mean():.4f} (maj={100*max(ds_wine.y_test.mean(),1-ds_wine.y_test.mean()):.2f}%)", flush=True)

    stoch = set(proto["stochastic_regimes"])
    eval_seeds = proto["eval_seeds"]
    tasks = []
    for rg in proto["regimes"]:
        sds = eval_seeds if rg in stoch else [eval_seeds[0]]
        tasks.append((ds_shop, core_shop_ok, core_shop_sh, rg, 3, sds, arms))
    for b in (1, 2, 4, 6):
        for rg in ("C_nominal", "C_compound_shift"):
            tasks.append((ds_shop, core_shop_ok, core_shop_sh, rg, b, [eval_seeds[0]], arms))
    for rg in proto["regimes"]:
        sds = eval_seeds if rg in stoch else [eval_seeds[0]]
        tasks.append((ds_wine, core_wine_ok, core_wine_sh, rg, 3, sds, arms))

    all_runs = []
    all_cvecs = {}
    probe_concat: Dict[str, List[str]] = {a: [] for a in arms}
    csv_gz = sealed_dir / "per_case_records.csv.gz"
    with gzip.open(csv_gz, "wt", encoding="utf-8", newline="", compresslevel=3) as gz:
        w = csv.writer(gz)
        w.writerow(["dataset", "regime", "budget", "arm", "seed", "case_id", "y_true", "y_pred", "correct", "questions", "cost", "triggered", "fell_back"])
        with ProcessPoolExecutor(max_workers=4) as ex:
            for dsn, reg, bud, sums, cvecs, rows_out, psigs in ex.map(_run_task, tasks):
                all_runs.extend(sums)
                for a, cv in cvecs.items():
                    all_cvecs[(dsn, reg, bud, a)] = cv
                    if dsn == "online_shoppers" and bud == 3:
                        probe_concat[a].append(psigs[a])
                w.writerows(rows_out)
                ob = next(s for s in sums if s["arm"] == "outbound_v2")
                mp = next(s for s in sums if s["arm"] == "dropout_lr_mapper")
                mr = next(s for s in sums if s["arm"] == "dropout_lr_mapper_recovery")
                gi = next(s for s in sums if s["arm"] == "greedy_ig")
                print(
                    f"  [{dsn:14s}] {reg:20s} B={bud} | OB={ob['accuracy_pp']:6.2f}% (bal={ob['balanced_acc_pp']:5.1f} fb={ob['fallback_rate']:.2f}) "
                    f"| map={mp['accuracy_pp']:5.2f} mrec={mr['accuracy_pp']:5.2f} gig={gi['accuracy_pp']:5.2f}",
                    flush=True,
                )

    man_files["v2/results/sealed/per_case_records.csv.gz"] = sha256_file(csv_gz)
    man_path = sealed_dir / "SEALED_MANIFEST_v2.json"
    man_sha = save_json(man_path, {"schema_version": "2.0.0", "sealed_commit": commit, "sealed_tag": tag, "files": man_files})

    ridx = {(r["dataset"], r["regime"], r["budget"], r["arm"]): r for r in all_runs}
    p_ds = proto["primary_dataset"]
    p_bud = int(proto["primary_budget"])
    p_regs = proto["primary_shifted_regimes"]

    # V2-H1: macro-mean vs dropout_lr_mapper and greedy_ig (plus dropout_lr_mapper_recovery and best control)
    vs_targets = {}
    for idx_t, target in enumerate(["dropout_lr_mapper", "greedy_ig", "dropout_lr_mapper_recovery", "dropout_lr_local"]):
        counts = []
        for rg in p_regs:
            ca = np.array(all_cvecs[(p_ds, rg, p_bud, "outbound_v2")], dtype=np.int8)
            cb = np.array(all_cvecs[(p_ds, rg, p_bud, target)], dtype=np.int8)
            p = int(np.sum((ca == 1) & (cb == 0)))
            n_ = int(np.sum((ca == 0) & (cb == 1)))
            counts.append((p, n_, len(ca) - p - n_))
        vs_targets[f"vs_{target}"] = _macro_boot(counts, n_res, bseed + idx_t)

    # Also vs per-regime best control
    bc_counts = []
    per_reg = {}
    for rg in p_regs:
        bc = max(controls, key=lambda c: ridx[(p_ds, rg, p_bud, c)]["accuracy_pp"])
        ca = np.array(all_cvecs[(p_ds, rg, p_bud, "outbound_v2")], dtype=np.int8)
        cb = np.array(all_cvecs[(p_ds, rg, p_bud, bc)], dtype=np.int8)
        ci = paired_bootstrap_ci(ca, cb, n_resamples=n_res, seed=bseed + 10)
        p = int(np.sum((ca == 1) & (cb == 0))); n_ = int(np.sum((ca == 0) & (cb == 1)))
        bc_counts.append((p, n_, len(ca) - p - n_))
        per_reg[rg] = {
            "outbound_v2_pp": ridx[(p_ds, rg, p_bud, "outbound_v2")]["accuracy_pp"],
            "best_control": bc, "best_control_pp": ridx[(p_ds, rg, p_bud, bc)]["accuracy_pp"],
            "diff_pp": ci["diff_pp"], "ci_low_pp": ci["ci_low_pp"], "ci_high_pp": ci["ci_high_pp"],
        }
    vs_bc_macro = _macro_boot(bc_counts, n_res, bseed + 20)

    # V2-H2: Shuffled collapse (>=50% of gain over max(dropout_lr_mapper, greedy_ig))
    ob_m = float(np.mean([ridx[(p_ds, rg, p_bud, "outbound_v2")]["accuracy_pp"] for rg in p_regs]))
    base_m = max(
        float(np.mean([ridx[(p_ds, rg, p_bud, "dropout_lr_mapper")]["accuracy_pp"] for rg in p_regs])),
        float(np.mean([ridx[(p_ds, rg, p_bud, "greedy_ig")]["accuracy_pp"] for rg in p_regs])),
    )
    ref_gain = ob_m - base_m
    shuf_details = {}
    h2_pass = True
    for sh in shuf_arms:
        sm = float(np.mean([ridx[(p_ds, rg, p_bud, sh)]["accuracy_pp"] for rg in p_regs]))
        drop = ob_m - sm
        ok = (ref_gain > 0.0) and (drop >= 0.50 * ref_gain)
        shuf_details[sh] = {"mean_pp": sm, "drop_from_outbound_pp": drop, "retained_fraction": (1.0 - drop / ref_gain) if ref_gain > 0 else None, "passed": bool(ok)}
        if not ok:
            h2_pass = False

    # V2-H3: Gates
    byte_v = [f"{r['dataset']}/{r['regime']}/B{r['budget']}/{r['arm']}: {r['deployed_bytes']}" for r in all_runs if r["arm"] in byte_capped and r["deployed_bytes"] > byte_cap]
    bud_v = [f"{r['dataset']}/{r['regime']}/B{r['budget']}/{r['arm']}: {r['max_cost']}>{r['budget']}" for r in all_runs if r["arm"] != "ceiling_full_info" and r["max_cost"] > r["budget"]]
    ceil_v = []
    for r in all_runs:
        if r["arm"] in controls:
            fi = ridx[(r["dataset"], r["regime"], r["budget"], "ceiling_full_info")]["accuracy_pp"]
            hi = ridx[(r["dataset"], r["regime"], r["budget"], "ceiling_hindsight")]["accuracy_pp"]
            if r["accuracy_pp"] > hi + 1e-6:
                ceil_v.append(f"{r['dataset']}/{r['regime']}/B{r['budget']}: {r['arm']} ({r['accuracy_pp']:.2f}) > hind ({hi:.2f})")
            if r["accuracy_pp"] > fi + 1e-6:
                ceil_v.append(f"{r['dataset']}/{r['regime']}/B{r['budget']}: {r['arm']} ({r['accuracy_pp']:.2f}) > full_info ({fi:.2f})")

    sigs = {a: hashlib.sha256("|".join(probe_concat[a]).encode("ascii")).hexdigest() for a in arms}
    dups = [(a, b) for i, a in enumerate(arms) for b in arms[i + 1:] if sigs[a] == sigs[b]]

    dm = vs_targets["vs_dropout_lr_mapper"]
    gi = vs_targets["vs_greedy_ig"]
    h1_pass = h2_pass and (dm["diff_pp"] >= 2.0) and (dm["ci_low_pp"] > 0.0) and (gi["diff_pp"] >= 2.0) and (gi["ci_low_pp"] > 0.0)
    h3_pass = (len(byte_v) == 0) and (len(bud_v) == 0) and (len(ceil_v) == 0)
    overall = "V2_BREAKTHROUGH_CANDIDATE" if (h1_pass and h2_pass and h3_pass) else "V2_NEGATIVE_RESULT"

    reg_v2 = {
        "schema_version": "2.0.0",
        "prereg_tag": proto["prereg_tag"],
        "sealed_commit": commit,
        "sealed_manifest_sha256": man_sha,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "datasets_meta": {
            "online_shoppers_test_n": int(len(ds_shop.y_test)),
            "online_shoppers_test_pos": float(ds_shop.y_test.mean()),
            "online_shoppers_test_majority_pp": float(100.0 * max(ds_shop.y_test.mean(), 1.0 - ds_shop.y_test.mean())),
            "wine_quality_test_n": int(len(ds_wine.y_test)),
            "wine_quality_test_pos": float(ds_wine.y_test.mean()),
            "wine_quality_test_majority_pp": float(100.0 * max(ds_wine.y_test.mean(), 1.0 - ds_wine.y_test.mean())),
        },
        "arms": arms,
        "runs": all_runs,
        "comparisons": {"online_shoppers_B3_per_regime_vs_best": per_reg, "online_shoppers_B3_macro_vs_best_control": vs_bc_macro},
        "gates": {
            "byte_cap_pass": len(byte_v) == 0, "byte_violations": byte_v,
            "budget_cap_pass": len(bud_v) == 0, "budget_violations": bud_v,
            "ceiling_validity_pass": len(ceil_v) == 0, "ceiling_violations": ceil_v,
            "arm_distinctness_pass": len(dups) == 0, "duplicate_arm_pairs": dups,
        },
        "hypotheses": {
            "V2_H1": {"status": "supported" if h1_pass else "falsified", "outbound_mean_pp": ob_m, **vs_targets},
            "V2_H2": {"status": "supported" if h2_pass else "falsified", "reference_gain_pp": ref_gain, "details": shuf_details},
            "V2_H3": {"status": "supported" if h3_pass else "falsified"},
        },
        "verdict": {"overall": overall},
    }
    save_json(v2_dir / "results" / "registry_v2.json", reg_v2)
    print(f"\n=== v2 Sealed COMPLETE in {reg_v2['elapsed_s']}s ===", flush=True)
    print(f"  vs dropout_lr_mapper: {dm['diff_pp']:+.2f} pp [{dm['ci_low_pp']:+.2f}, {dm['ci_high_pp']:+.2f}]", flush=True)
    print(f"  vs greedy_ig:         {gi['diff_pp']:+.2f} pp [{gi['ci_low_pp']:+.2f}, {gi['ci_high_pp']:+.2f}]", flush=True)
    print(f"  vs best_ctrl/regime:  {vs_bc_macro['diff_pp']:+.2f} pp [{vs_bc_macro['ci_low_pp']:+.2f}, {vs_bc_macro['ci_high_pp']:+.2f}]", flush=True)
    print(f"  V2_H1={reg_v2['hypotheses']['V2_H1']['status']} V2_H2={reg_v2['hypotheses']['V2_H2']['status']} V2_H3={reg_v2['hypotheses']['V2_H3']['status']} Overall={overall}", flush=True)


if __name__ == "__main__":
    main()
