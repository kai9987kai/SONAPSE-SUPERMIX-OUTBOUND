"""Generate publication figures and registry-grounded Markdown tables from results/registry.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    reg_path = ROOT / "results" / "registry.json"
    registry = json.loads(reg_path.read_text(encoding="utf-8"))
    protocol = json.loads((ROOT / "configs" / "protocol.json").read_text(encoding="utf-8"))
    controls = protocol["non_ceiling_controls"]
    shuf_arms = protocol["shuffled_controls"]

    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    run_idx = {(r["family"], r["regime"], r["budget"], r["arm"]): r for r in registry["runs"]}

    # 1. Family B shift comparison bar chart (OUTBOUND vs Best Control vs Shuffled Posterior vs Native Ceiling)
    fb_regimes = protocol["synthetic_task"]["family_b_primary_regimes"]
    fb_budgets = protocol["synthetic_task"]["family_b_budgets"]
    x = np.arange(len(fb_regimes))
    w = 0.20
    ob_vals = [run_idx[("B", r, fb_budgets[r], "outbound")]["accuracy_pp"] for r in fb_regimes]
    bc_vals = [max(run_idx[("B", r, fb_budgets[r], c)]["accuracy_pp"] for c in controls) for r in fb_regimes]
    sp_vals = [run_idx[("B", r, fb_budgets[r], "shuffled_posterior")]["accuracy_pp"] for r in fb_regimes]
    nat_vals = [run_idx[("B", r, fb_budgets[r], "ceiling_native")]["accuracy_pp"] for r in fb_regimes]

    fig, ax = plt.subplots(figsize=(14, 5.5), dpi=160)
    ax.bar(x - 1.5 * w, ob_vals, w, label="OUTBOUND (415 B)", color="#1f77b4")
    ax.bar(x - 0.5 * w, bc_vals, w, label="Best Control (per regime)", color="#ff7f0e")
    ax.bar(x + 0.5 * w, sp_vals, w, label="Shuffled Posterior", color="#d62728", alpha=0.85)
    ax.bar(x + 1.5 * w, nat_vals, w, label="Ceiling Native (oracle script)", color="#2ca02c", alpha=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels([r.replace("B_", "") for r in fb_regimes], rotation=30, ha="right", fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_title("Family B Sealed Changed-Structure Regimes (8 seeds x 1,000 jobs/regime)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower left", ncol=2, fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "family_b_shift_comparison.png")
    plt.close(fig)

    # 2. Family C Adult Accuracy-vs-Budget curves (C_nominal and C_compound_shift)
    budgets = [1, 2, 3, 4, 6]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=160, sharey=True)
    series = [
        ("outbound", "OUTBOUND (370 B)", "#1f77b4", "-o", 2.2),
        ("mapper_recovery", "Mapper+Recovery", "#2ca02c", "-s", 1.8),
        ("greedy_ig", "Greedy IG", "#ff7f0e", "--^", 1.6),
        ("local", "Local (nominal)", "#9467bd", "--d", 1.6),
        ("byte_matched_conv", "Byte-Matched LR", "#8c564b", ":v", 1.6),
        ("random", "Random", "#7f7f7f", ":x", 1.3),
        ("ceiling_full_info", "Ceiling Full-Info (LR)", "#111111", "--", 1.5),
    ]
    for ax, reg, title in zip(axes, ["C_nominal", "C_compound_shift"], ["Adult: C_nominal (N=16,281)", "Adult: C_compound_shift (N=16,281)"]):
        for arm, label, color, fmt, lw in series:
            ys = [run_idx[("C_adult", reg, b, arm)]["accuracy_pp"] for b in budgets]
            ax.plot(budgets, ys, fmt, color=color, label=label, linewidth=lw, markersize=5)
        ax.set_xlabel("Declared Cost Budget (B)")
        ax.set_xticks(budgets)
        ax.set_title(title)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Accuracy (%)")
    axes[1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_dir / "family_c_adult_budget_curve.png")
    plt.close(fig)

    # 3. Family C Adult Accuracy-vs-Actual-Cost-Paid curve (C_compound_shift)
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=160)
    for arm, label, color, fmt, lw in series[:-1]:
        xs = [run_idx[("C_adult", "C_compound_shift", b, arm)]["mean_cost"] for b in budgets]
        ys = [run_idx[("C_adult", "C_compound_shift", b, arm)]["accuracy_pp"] for b in budgets]
        ax.plot(xs, ys, fmt, color=color, label=label, linewidth=lw, markersize=5.5)
    ax.set_xlabel("Mean Cost Actually Paid per Case")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Adult C_compound_shift: Accuracy vs Actual Cost Paid")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "family_c_adult_cost_curve.png")
    plt.close(fig)

    # 4. Write exact markdown tables snippet derived solely from registry.json
    lines: List[str] = []
    lines.append("| Family | Regime | B | OUTBOUND | Best Control | Δ (pp) | 95% CI | Shuf Post / Type / Label | Native / Hind / Full | OB Bytes | Q / Cost | FB |")
    lines.append("|---|---|---:|---:|---|---:|---|---|---|---:|---|---:|")

    def add_row(fam: str, reg: str, b: int) -> None:
        ob = run_idx[(fam, reg, b, "outbound")]
        bc_name = max(controls, key=lambda c: run_idx[(fam, reg, b, c)]["accuracy_pp"])
        bc = run_idx[(fam, reg, b, bc_name)]
        sp = run_idx[(fam, reg, b, "shuffled_posterior")]["accuracy_pp"]
        st = run_idx[(fam, reg, b, "shuffled_typing")]["accuracy_pp"]
        sl = run_idx[(fam, reg, b, "shuffled_labels")]["accuracy_pp"]
        nat = run_idx[(fam, reg, b, "ceiling_native")]["accuracy_pp"]
        hind = run_idx[(fam, reg, b, "ceiling_hindsight")]["accuracy_pp"]
        full = run_idx[(fam, reg, b, "ceiling_full_info")]["accuracy_pp"]
        ci_str = "—"
        if fam == "A" and reg == "A_nominal_B2":
            ca = registry["comparisons"]["family_a_anchor"]
            ci_str = f"[{ca['ci_low_pp']:+.2f}, {ca['ci_high_pp']:+.2f}]"
        elif fam == "B":
            cb = registry["comparisons"]["family_b_by_regime"][reg]
            ci_str = f"[{cb['ci_low_pp']:+.2f}, {cb['ci_high_pp']:+.2f}]"
        elif fam == "C_adult" and b == 3 and reg in registry["comparisons"]["family_c_adult_by_regime_B3"]:
            cc = registry["comparisons"]["family_c_adult_by_regime_B3"][reg]
            ci_str = f"[{cc['ci_low_pp']:+.2f}, {cc['ci_high_pp']:+.2f}]"
        delta = ob["accuracy_pp"] - bc["accuracy_pp"]
        lines.append(
            f"| {fam} | `{reg}` | {b} | {ob['accuracy_pp']:.2f}% | `{bc_name}` {bc['accuracy_pp']:.2f}% "
            f"| {delta:+.2f} | {ci_str} | {sp:.1f} / {st:.1f} / {sl:.1f} "
            f"| {nat:.1f} / {hind:.1f} / {full:.1f} | {ob['deployed_bytes']} B "
            f"| {ob['mean_questions']:.2f} / {ob['mean_cost']:.2f} | {ob['fallback_rate']:.3f} |"
        )

    add_row("A", "A_nominal_B2", 2)
    add_row("A", "A_nominal_B1", 1)
    for r in fb_regimes:
        add_row("B", r, fb_budgets[r])
    for r in protocol["family_c"]["regimes"]:
        add_row("C_adult", r, 3)
    for r in protocol["family_c"]["regimes"]:
        add_row("C_heart_disease", r, 3)

    (ROOT / "results" / "headline_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Also write trigger-reach & opportunity-ceiling table
    op_lines = [
        "| Family | Regime | B | Best Control | Hindsight | Opp. Gap (pp) | Native | Full-Info | OB Trig. Reach | No-Cov Trig. Reach |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    def add_op(fam: str, reg: str, b: int) -> None:
        bc_name = max(controls, key=lambda c: run_idx[(fam, reg, b, c)]["accuracy_pp"])
        bc = run_idx[(fam, reg, b, bc_name)]["accuracy_pp"]
        hind = run_idx[(fam, reg, b, "ceiling_hindsight")]["accuracy_pp"]
        nat = run_idx[(fam, reg, b, "ceiling_native")]["accuracy_pp"]
        full = run_idx[(fam, reg, b, "ceiling_full_info")]["accuracy_pp"]
        tr_ob = run_idx[(fam, reg, b, "outbound")]["trigger_reach"]
        tr_nc = run_idx[(fam, reg, b, "abl_no_coverage")]["trigger_reach"]
        op_lines.append(
            f"| {fam} | `{reg}` | {b} | `{bc_name}` {bc:.2f}% | {hind:.2f}% | {hind-bc:+.2f} | {nat:.2f}% | {full:.2f}% | {tr_ob:.3f} | {tr_nc:.3f} |"
        )
    add_op("A", "A_nominal_B2", 2)
    add_op("A", "A_nominal_B1", 1)
    for r in fb_regimes:
        add_op("B", r, fb_budgets[r])
    for r in protocol["family_c"]["regimes"]:
        add_op("C_adult", r, 3)
    for r in protocol["family_c"]["regimes"]:
        add_op("C_heart_disease", r, 3)
    (ROOT / "results" / "opportunity_table.md").write_text("\n".join(op_lines) + "\n", encoding="utf-8")
    print("Generated figures and registry-grounded markdown tables.")


if __name__ == "__main__":
    main()
