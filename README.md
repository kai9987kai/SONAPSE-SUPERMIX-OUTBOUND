# SONAPSE-SUPERMIX-OUTBOUND

**Verdict: `NEGATIVE_RESULT` — breakthrough bar NOT met.**  
See [`VERDICT.md`](VERDICT.md) for the complete per-hypothesis verdict, [`NEGATIVE_LEDGER.md`](NEGATIVE_LEDGER.md) for every preserved failure and negative finding (linked here on the first screen), [`PREREGISTRATION.md`](PREREGISTRATION.md) + [`PREREGISTRATION_AMENDMENT_v1.1.md`](PREREGISTRATION_AMENDMENT_v1.1.md) for the frozen protocol, and [`REPLICATE.md`](REPLICATE.md) for one-command CPU replication.

---

## Abstract / Summary

We tested whether **OUTBOUND** — a `≤ 1,024`-byte active question selector combining a factorized unsupervised script-hypothesis posterior, minimax-regret value-of-information planning, coverage-first triggering, epistemic trust typing (`EVIDENCE` vs `DRAFT`), and honest fallback — preserves active questioning advantages under **changed inspection structure** (Family B, 12 unseen changed scripts, `96,000` paired decisions across 8 sealed seeds) and on **non-synthetic real-world datasets** (Family C: UCI Adult `adult.test`, `N=16,281`; UCI Heart Disease hospital-site-disjoint `Hungarian + Switzerland`, `N=417`).

**Key findings (all from `results/registry.json`, SHA-256 verified over `7,666,668` sealed per-case records by zero-dependency stdlib `verifier/verify_verdict.py`):**

- **Strong synthetic changed-structure transfer (Family B, `415 B`):** `OUTBOUND` achieved **`82.24%`** mean accuracy vs **`74.09%`** per-regime best control (**`+8.15 pp`**, 95% CI `[+7.94, +8.36]`, worst regime **`−0.35 pp`**, vs overall best control `greedy_ig` `71.68%`: **`+10.56 pp`**). All three Family B shuffled controls collapsed (`shuffled_labels` `14.50%`, `shuffled_posterior` `24.71%`, `shuffled_typing` `55.77%`), and ablating script posterior (`73.73%`), trust typing (`75.50%`), or coverage-first triggering (`66.68%`) hurt substantially. However, removing cross-case stream state (stateless single-case diagnostic) collapsed Family B mean accuracy to `56.7%` (`35.0%–75.0%`).
- **Real-data failure vs preregistered bar (Family C):** On UCI Adult (`370 B`, `B=3`), `OUTBOUND` beat the overall best single control `mapper_recovery` (`77.92%`) by `+1.91 pp` and won `C_compound_shift` at **5/5 declared budgets** (`B ∈ {1, 2, 3, 4, 6}`, `+0.96` to `+2.41 pp`, all CIs > 0), **but** macro-mean gain vs per-regime best control was only **`+0.80 pp`** (CI `[+0.64, +0.97]`, losing **`−2.73 pp`** to **`greedy_ig` `83.06%`** on `C_cost_skewed`). Moreover, `shuffled_posterior` matched `OUTBOUND` on Adult (`79.830%` vs `79.828%`, **falsifying H4**, which also couples into **H1**), showing epistemic trust typing (`shuffled_typing` `−3.67 pp`, `abl_no_trust` `−3.44 pp`) drove the Adult shift gain.
- **Conventional control won cross-site clinical shift (Heart Disease, `417` patients):** Our strengthened **155-byte feature-dropout-calibrated `LogisticRegression` (`byte_matched_conv`)** scored **`78.18%`** on `C_cost_skewed` and **`73.38%`** on `C_compound_shift` — beating `OUTBOUND` (`331 B`) by **`+17.03 pp`** and **`+16.07 pp`**, and exceeding Naive Bayes `ceiling_full_info` (`72.18%`).

Prior programme evidence motivating this study is **source-reported** (not re-verified here): COUNTERPOINT V11 (`+0.05` to `+0.44 pp` mostly, Retry `0/8`, Parity `1/8` vs Guarded), TRANSFER (`63–66%` OOD retention), PARALLAX (`−2.28 pp` reversal), REBOUND (trigger-reach opportunity ceiling), ARBOR (latch/shuffled matched `48/48`), and PRINCIPIA H6 (epistemic typing `0.82%` vs `98.1%`).

---

## Headline Table (Generated Directly from `results/registry.json`)

| Family | Regime | B | OUTBOUND | Best Control | Δ (pp) | 95% CI | Shuf Post / Type / Label | Native / Hind / Full | OB Bytes | Q / Cost | FB |
|---|---|---:|---:|---|---:|---|---|---|---:|---|---:|
| A | `A_nominal_B2` | 2 | 91.88% | `mapper_recovery` 88.41% | +3.46 | [+2.85, +4.08] | 23.8 / 75.8 / 6.2 | 92.8 / 99.8 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| A | `A_nominal_B1` | 1 | 84.99% | `guarded` 85.24% | -0.25 | — | 22.7 / 68.8 / 9.3 | 85.2 / 96.4 / 100.0 | 415 B | 1.00 / 1.00 | 0.000 |
| B | `B_retry_stale` | 2 | 81.22% | `local` 80.66% | +0.56 | [+0.00, +1.11] | 24.0 / 52.3 / 12.4 | 82.0 / 98.9 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_retry_fresh_noisy` | 2 | 87.78% | `mapper_recovery` 84.00% | +3.78 | [+3.15, +4.39] | 24.5 / 62.4 / 8.9 | 89.2 / 99.9 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_parity_removed` | 2 | 88.22% | `mapper_recovery` 77.35% | +10.88 | [+10.08, +11.68] | 24.2 / 70.1 / 9.7 | 90.5 / 99.5 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_parity_inverted` | 2 | 91.83% | `local` 65.14% | +26.69 | [+25.62, +27.76] | 22.3 / 74.6 / 6.2 | 92.8 / 99.8 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_insp_50` | 2 | 85.10% | `mapper_recovery` 83.34% | +1.76 | [+1.31, +2.20] | 24.3 / 68.2 / 12.4 | 85.7 / 99.8 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_insp_25` | 2 | 81.08% | `mapper_recovery` 80.53% | +0.55 | [+0.20, +0.90] | 24.3 / 63.0 / 16.1 | 81.6 / 99.8 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_insp_0` | 2 | 77.33% | `local` 77.55% | -0.22 | [-0.39, -0.06] | 24.5 / 58.7 / 19.5 | 77.5 / 99.8 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_cost_skewed` | 3 | 76.17% | `greedy_ig` 76.53% | -0.35 | [-0.68, -0.03] | 24.5 / 65.9 / 21.0 | 79.4 / 99.9 / 100.0 | 415 B | 2.07 / 3.00 | 0.000 |
| B | `B_permuted_slots` | 2 | 76.12% | `mapper` 34.08% | +42.05 | [+40.74, +43.35] | 25.7 / 30.6 / 18.3 | 90.3 / 99.8 / 100.0 | 415 B | 2.00 / 2.00 | 0.001 |
| B | `B_untrusted_high` | 2 | 90.50% | `mapper_recovery` 84.28% | +6.22 | [+5.42, +7.03] | 26.8 / 45.4 / 6.8 | 91.0 / 99.8 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_compound_A` | 2 | 80.12% | `mapper_recovery` 74.10% | +6.03 | [+5.38, +6.70] | 21.9 / 41.8 / 17.2 | 81.2 / 99.8 / 100.0 | 415 B | 2.00 / 2.00 | 0.000 |
| B | `B_compound_B` | 3 | 71.38% | `mapper` 71.55% | -0.17 | [-0.31, -0.05] | 29.5 / 36.1 / 25.5 | 72.3 / 100.0 / 100.0 | 415 B | 2.00 / 3.00 | 0.000 |
| C_adult | `C_nominal` | 3 | 80.66% | `local` 80.64% | +0.02 | — | 80.7 / 78.8 / 76.4 | 80.6 / 99.5 / 85.2 | 370 B | 3.00 / 3.00 | 0.000 |
| C_adult | `C_cost_skewed` | 3 | 80.33% | `greedy_ig` 83.06% | -2.73 | [-3.28, -2.18] | 80.4 / 78.6 / 76.4 | 80.3 / 99.3 / 85.2 | 370 B | 2.97 / 3.00 | 0.000 |
| C_adult | `C_missing_high` | 3 | 79.85% | `local` 79.90% | -0.06 | [-0.18, +0.06] | 79.9 / 78.2 / 76.4 | 79.8 / 96.9 / 85.2 | 370 B | 3.00 / 3.00 | 0.000 |
| C_adult | `C_untrusted_noisy` | 3 | 79.70% | `mapper_recovery` 76.12% | +3.58 | [+3.29, +3.86] | 79.7 / 74.0 / 76.4 | 79.7 / 95.6 / 85.2 | 370 B | 3.00 / 3.00 | 0.521 |
| C_adult | `C_compound_shift` | 3 | 79.44% | `mapper_recovery` 77.02% | +2.41 | [+2.21, +2.62] | 79.3 / 73.8 / 76.4 | 79.5 / 92.1 / 85.2 | 370 B | 2.97 / 3.00 | 0.418 |
| C_heart_disease | `C_nominal` | 3 | 63.07% | `mapper_recovery` 64.03% | -0.96 | — | 56.1 / 58.0 / 61.6 | 47.5 / 100.0 / 72.2 | 331 B | 3.00 / 3.00 | 0.000 |
| C_heart_disease | `C_cost_skewed` | 3 | 61.15% | `byte_matched_conv` 78.18% | -17.03 | — | 53.5 / 60.0 / 55.4 | 52.8 / 100.0 / 72.2 | 331 B | 2.98 / 3.00 | 0.000 |
| C_heart_disease | `C_missing_high` | 3 | 51.48% | `mapper_recovery` 64.67% | -13.19 | — | 57.0 / 55.6 / 54.5 | 68.1 / 99.9 / 72.2 | 331 B | 3.00 / 3.00 | 0.000 |
| C_heart_disease | `C_untrusted_noisy` | 3 | 56.99% | `mapper_recovery` 56.20% | +0.80 | — | 56.8 / 52.5 / 53.2 | 55.3 / 99.9 / 72.2 | 331 B | 3.00 / 3.00 | 0.942 |
| C_heart_disease | `C_compound_shift` | 3 | 57.31% | `byte_matched_conv` 73.38% | -16.07 | — | 62.4 / 55.4 / 53.3 | 63.5 / 99.1 / 72.2 | 331 B | 2.87 / 3.00 | 0.396 |

*(Offline planning cost across all runs: max `10.75 s` CPU, max `80,000` search evaluations — `OUTBOUND` itself uses `0` offline search on synthetic and `0` on real with `use_damping=False`.)*

---

## Figures

![Family B Changed-Structure Comparison](results/figures/family_b_shift_comparison.png)

![Family C Adult Accuracy vs Budget](results/figures/family_c_adult_budget_curve.png)

![Family C Adult Accuracy vs Actual Cost](results/figures/family_c_adult_cost_curve.png)

---

## Trigger-Reach & Opportunity-Ceiling Table

| Family | Regime | B | Best Control | Hindsight | Opp. Gap (pp) | Native | Full-Info | OB Trig. Reach | No-Cov Trig. Reach |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| A | `A_nominal_B2` | 2 | `mapper_recovery` 88.41% | 99.81% | +11.40 | 92.76% | 100.00% | 1.000 | 0.978 |
| A | `A_nominal_B1` | 1 | `guarded` 85.24% | 96.41% | +11.17 | 85.24% | 100.00% | 1.000 | 0.982 |
| B | `B_retry_stale` | 2 | `local` 80.66% | 98.86% | +18.20 | 82.01% | 100.00% | 1.000 | 0.980 |
| B | `B_retry_fresh_noisy` | 2 | `mapper_recovery` 84.00% | 99.88% | +15.88 | 89.24% | 100.00% | 1.000 | 0.978 |
| B | `B_parity_removed` | 2 | `mapper_recovery` 77.35% | 99.55% | +22.20 | 90.51% | 100.00% | 1.000 | 0.982 |
| B | `B_parity_inverted` | 2 | `local` 65.14% | 99.81% | +34.67 | 92.76% | 100.00% | 1.000 | 0.978 |
| B | `B_insp_50` | 2 | `mapper_recovery` 83.34% | 99.75% | +16.41 | 85.72% | 100.00% | 1.000 | 0.494 |
| B | `B_insp_25` | 2 | `mapper_recovery` 80.53% | 99.80% | +19.27 | 81.59% | 100.00% | 1.000 | 0.245 |
| B | `B_insp_0` | 2 | `local` 77.55% | 99.80% | +22.25 | 77.55% | 100.00% | 1.000 | 0.000 |
| B | `B_cost_skewed` | 3 | `greedy_ig` 76.53% | 99.94% | +23.41 | 79.44% | 100.00% | 1.000 | 0.248 |
| B | `B_permuted_slots` | 2 | `mapper` 34.08% | 99.84% | +65.76 | 90.28% | 100.00% | 1.000 | 0.797 |
| B | `B_untrusted_high` | 2 | `mapper_recovery` 84.28% | 99.78% | +15.50 | 91.03% | 100.00% | 1.000 | 0.980 |
| B | `B_compound_A` | 2 | `mapper_recovery` 74.10% | 99.81% | +25.71 | 81.20% | 100.00% | 1.000 | 0.246 |
| B | `B_compound_B` | 3 | `mapper` 71.55% | 99.95% | +28.40 | 72.35% | 100.00% | 1.000 | 0.000 |
| C_adult | `C_nominal` | 3 | `local` 80.64% | 99.51% | +18.87 | 80.64% | 85.25% | 1.000 | 1.000 |
| C_adult | `C_cost_skewed` | 3 | `greedy_ig` 83.06% | 99.28% | +16.22 | 80.34% | 85.25% | 1.000 | 1.000 |
| C_adult | `C_missing_high` | 3 | `local` 79.90% | 96.89% | +16.99 | 79.76% | 85.25% | 1.000 | 1.000 |
| C_adult | `C_untrusted_noisy` | 3 | `mapper_recovery` 76.12% | 95.58% | +19.46 | 79.71% | 85.25% | 1.000 | 1.000 |
| C_adult | `C_compound_shift` | 3 | `mapper_recovery` 77.02% | 92.10% | +15.08 | 79.46% | 85.25% | 1.000 | 1.000 |
| C_heart_disease | `C_nominal` | 3 | `mapper_recovery` 64.03% | 100.00% | +35.97 | 47.48% | 72.18% | 1.000 | 1.000 |
| C_heart_disease | `C_cost_skewed` | 3 | `byte_matched_conv` 78.18% | 100.00% | +21.82 | 52.76% | 72.18% | 1.000 | 1.000 |
| C_heart_disease | `C_missing_high` | 3 | `mapper_recovery` 64.67% | 99.92% | +35.25 | 68.11% | 72.18% | 1.000 | 1.000 |
| C_heart_disease | `C_untrusted_noisy` | 3 | `mapper_recovery` 56.20% | 99.92% | +43.73 | 55.32% | 72.18% | 1.000 | 1.000 |
| C_heart_disease | `C_compound_shift` | 3 | `byte_matched_conv` 73.38% | 99.12% | +25.74 | 63.55% | 72.18% | 1.000 | 1.000 |

---

## Dataset Provenance & Acknowledgements

- **UCI Adult Census Income** (ID 2, DOI `10.24432/C5XW20`, CC BY 4.0): Official `adult.data` (`32,561` rows) split stratified 80/20 (seed `42`) into train/val; official `adult.test` (`16,281` rows) sealed. Shift introduced solely through the questioning process (zero relabelling).
- **UCI Heart Disease** (ID 45, DOI `10.24432/C52P4X`, CC BY 4.0): 4-hospital site-disjoint split (`train = Cleveland`, `val = VA Long Beach`, `sealed_test = Hungarian + Switzerland`, `417` rows). Principal investigators acknowledged per dataset request: **Andras Janosi, M.D.** (Hungarian Institute of Cardiology, Budapest); **William Steinbrunn, M.D.** (University Hospital, Zurich); **Matthias Pfisterer, M.D.** (University Hospital, Basel); **Robert Detrano, M.D., Ph.D.** (V.A. Medical Center, Long Beach and Cleveland Clinic Foundation).
- Exact URLs and SHA-256 checksums: [`configs/datasets_manifest.json`](configs/datasets_manifest.json).

---

## Quick Verification

```bash
# Zero-dependency stdlib verifier (verifies hashes + 7,666,668 per-case records + CIs)
python verifier/verify_verdict.py

# Full CPU replication (< 30 min)
python scripts/replicate.py
```

---

## Follow-Up Experiment (v2): Dropout-LR `OUTBOUND v2` on Fresh Real Shifted Datasets

**v2 Verdict: `V2_NEGATIVE_RESULT`** (tagged `v2-verdict-v1.0`, commit `d298e5b`; full report in [`v2/VERDICT_v2.md`](v2/VERDICT_v2.md), negative log in [`v2/NEGATIVE_LEDGER_v2.md`](v2/NEGATIVE_LEDGER_v2.md), registry in [`v2/results/registry_v2.json`](v2/results/registry_v2.json)). All v1 sealed artifacts remain untouched.

- **Datasets (zero overlap with v1):**
  - **Primary:** UCI Online Shoppers Purchasing Intention (ID 468, DOI `10.24432/C5F88Q`, CC BY 4.0) — chronological monthly split (`train = Feb–Jul`, `N=6,175`; `val = Aug–Oct`, `N=1,430`; `sealed_test = Nov–Dec`, `N=4,725`, `pos=20.66%`).
  - **Secondary:** UCI Wine Quality (ID 186, DOI `10.24432/C56S3T`, CC BY 4.0) — cross-cultivar split (`train/val = white`, `sealed_test = red`, `N=1,599`, `pos=53.47%`).
  - *(Note: UCI Bank Marketing ID 222 chronological split failed Gate #4 on validation with `0.00 pp` opportunity gap and was replaced prior to sealed opening via [`v2/PREREGISTRATION_AMENDMENT_v2.1.md`](v2/PREREGISTRATION_AMENDMENT_v2.1.md).)*
- **Results (`outbound_v2`, `476 B` on Online Shoppers, `409 B` on Wine Quality):**
  - On Online Shoppers `Nov–Dec` (`B=3`, macro-mean across 5 shifted regimes): **`+5.20 pp` vs `dropout_lr_mapper`** (95% CI `[+4.95, +5.45]`), **`+4.38 pp` vs `greedy_ig`** (CI `[+4.13, +4.64]`), `+0.52 pp` vs `dropout_lr_mapper_recovery` (`80.85%`), **but `−0.91 pp`** (CI `[−1.05, −0.76]`) vs per-regime best control (`greedy_ig` won `C_missing_high` and `C_untrusted_reliable`).
  - **`V2-H2` falsified:** `shuffled_posterior` (`81.35%`, `bal=57.82%`) did not collapse (`−0.02 pp`, `99.5%` retained); `shuffled_labels` (`79.34%`, `bal=50.0%`) retained `53.7%` above `greedy_ig` due to the `79.34%` majority baseline; only `shuffled_typing` collapsed (`78.43%`, `−2.94 pp`).
  - **Wine Quality (`white → red`):** static `217 B` `dropout_lr_conv_impact` (`61.86%`, `bal=61.03%`), `dropout_lr_mapper` (`61.12%`), `greedy_ig` (`60.48%`), and `shuffled_posterior` (`58.30%`) all beat `outbound_v2` (`57.42%`, `bal=55.29%`).
  - **`V2-H3` ceiling-validity failed** (`58` violations: source-trained unmasked full-feature LR was beaten by 3-feature controls under real distribution shift). Byte and budget caps: `0` violations.
- **v2 stdlib verifier:** `python v2/verifier/verify_v2.py` → `PASS` (`320` runs, `2,021,376` sealed per-case records, `8` SHA-256 manifest hashes, `errors: []`).

## Clean-Clone Bit-for-Bit Replication Proof (Same Host)

Both campaigns were replicated from a fresh `git clone --depth 1` in an isolated scratch directory with fresh UCI archive downloads:

- **v1 (`python scripts/replicate.py`):** `exit=0`, `1,138.6 s` (`18.98 min < 30 min`), stdlib verifier `PASS` (`7,666,668` cases), decompressed `results/sealed/per_case_records.csv.gz` SHA-256 **exact match** (`d7c8dd29832ccb21...`), `registry.json` run tuples **exact match** (`576/576`).
- **v2 (`download_v2_datasets.py` + `run_sealed_v2.py --replicate` + `verify_v2.py`):** `exit=0`, `329.45 s` (`5.49 min`), stdlib verifier `PASS` (`2,021,376` cases), decompressed `v2/results/sealed/per_case_records.csv.gz` SHA-256 **exact match** (`2784ca98d41c710a...`), `registry_v2.json` run tuples **exact match** (`320/320`).
- *(Cross-OS and independent third-party replication remain external work.)*
