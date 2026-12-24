# VERDICT — SONAPSE-SUPERMIX-OUTBOUND

**Overall preregistered verdict:** **`NEGATIVE_RESULT`** (Breakthrough bar **NOT met**.)

**Plain statement:** Under our frozen, one-shot sealed evaluation (`phase3-frozen-v1.0`, commit `9b485b05b8be89ab91cdeb89ac99ec3e88fb57f5`, manifest SHA-256 `98f1121debd5889f2e1b77abca4667d6db2a07cc333cac671a6dd150d3456dcf`), **OUTBOUND** (415 B synthetic, 370 B Adult, 331 B Heart Disease) delivered a large, statistically crisp changed-structure gain on **synthetic Family B** (**+8.15 pp** mean over per-regime best control, 95% CI `[+7.94, +8.36] pp`, worst regime `−0.35 pp`, `+10.56 pp` over overall best control `greedy_ig`, all three Family B shuffled controls collapsing by `26.46–67.74 pp`), and dominated **Adult `C_compound_shift`** at 5/5 budgets (`+0.96` to `+2.41 pp`, all CIs > 0). However, the breakthrough claim is **falsified** because: (1) on non-synthetic **UCI Adult (`adult.test`, N=16,281)**, `OUTBOUND` gained only **`+0.80 pp`** macro-mean across the 4 primary shifted regimes at `B=3` (CI `[+0.64, +0.97] pp`, losing **`−2.73 pp`** to **`greedy_ig` `83.06%`** on `C_cost_skewed`), and `C_compound_shift` budget-curve mean gain was **`+1.65 pp`** (< `+2.0 pp` bar); (2) **`shuffled_posterior`** did **not** collapse on `C_adult` (`79.830%` vs `79.828%`, drop `−0.002 pp`), falsifying **H4** (and coupling into **H1**); and (3) on hospital-site-disjoint **UCI Heart Disease (`Hungarian + Switzerland`, N=417)**, the strengthened **155-byte dropout-calibrated `LogisticRegression` (`byte_matched_conv`)** beat `OUTBOUND` by **`+17.03 pp`** on `C_cost_skewed` (`78.18%` vs `61.15%`) and **`+16.07 pp`** on `C_compound_shift` (`73.38%` vs `57.31%`), and violated the NB `ceiling_full_info` ceiling (`72.18%`).

---

## Provable Freeze Chain

| Phase | Git Tag | Commit SHA | Purpose |
|---|---|---|---|
| Phase 0 | `phase0-prereg-v1.0` | `978ec8251275391f9ea178b29ff61070ec2307fe` | Frozen `PREREGISTRATION.md`, `configs/protocol.json`, `configs/datasets_manifest.json`, byte accounting, stdlib verifier |
| Phase 2 | `phase2-amendment-v1.1` | `0de936b438bfdeb8baf8a08435a9b9ef3f0240ba` | Pre-OUTBOUND, pre-sealed amendment strengthening `byte_matched_conv` (dropout-LR) and upgrading Adult `ceiling_full_info` to full-feature LR |
| Phase 3 | `phase3-frozen-v1.0` | `9b485b05b8be89ab91cdeb89ac99ec3e88fb57f5` | Frozen OUTBOUND implementation, ablations, shuffled controls, Phase 4 & replication runners prior to sealed opening |

**Sealed dataset SHA-256 checksums:**
- `adult.data`: `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`
- `adult.test`: `a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05`
- `heart_disease.zip`: `b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc`
- `results/sealed/SEALED_MANIFEST.json`: `98f1121debd5889f2e1b77abca4667d6db2a07cc333cac671a6dd150d3456dcf`
- `results/registry.json`: `3dbb1a1defb5fb7d4a0f4ea15b535bea9ead378eb421f7c900c7431f26567c0f`

---

## Per-Hypothesis Outcomes

| Hypothesis | Status | Registry Metrics (Sealed) | Exact Reason |
|---|---|---|---|
| **H1 — Changed-structure transfer** | **falsified** *(strict H4 coupling)* | Family B mean `82.24%` vs per-regime best control `74.09%`, **Δ = `+8.15 pp`** (95% CI `[+7.94, +8.36]`, worst regime `−0.35 pp` on `B_cost_skewed`; vs overall best control `greedy_ig` `71.68%`: **`+10.56 pp`**) | All numeric thresholds passed (`+8.15 ≥ +2.0`, `ci_low = +7.94 > 0`, `min = −0.35 ≥ −0.5`), and Family B shuffled controls all collapsed — **but** preregistered H1 explicitly fails if H4 fails (`shuffled_posterior` did not collapse on `C_adult`). |
| **H2 — Non-synthetic validity** | **falsified** | Adult `B=3` shifted macro-mean `79.83%` vs per-regime best control `79.03%`, **Δ = `+0.80 pp`** (95% CI `[+0.64, +0.97]`, min `−2.73 pp` on `C_cost_skewed`). `C_compound_shift` budget curve (`B∈{1,2,3,4,6}`): `+1.70, +2.03, +2.41, +1.16, +0.96 pp` (mean `+1.65 pp`). | Neither H2a (mean ≥ `+2.0 pp`, min ≥ `−0.5 pp`) nor H2b (budget-curve mean ≥ `+2.0 pp` across all 5 budgets) passed; `greedy_ig` won `C_cost_skewed` (`83.06%` vs `80.33%`). |
| **H3 — Retention** | **inconclusive** | Family A `A_nominal_B2` Δ = `+3.46 pp` (`91.88%` vs `mapper_recovery` `88.41%`); Family B Δ = `+8.15 pp` | Retention ratio withheld (`null`) because `ceiling_validity_pass = False` on `C_heart_disease` (`byte_matched_conv` beat NB `ceiling_full_info`). Note also Family A's `+3.46 pp` gain came from 2-step lookahead DP (`abl_no_posterior` `92.45%` > `outbound` `91.88%`), not script adaptation. |
| **H4 — Controls collapse** | **falsified** | **Family B:** `shuf_labels` `14.50%` (`−67.74 pp`), `shuf_posterior` `24.71%` (`−57.53 pp`), `shuf_typing` `55.77%` (`−26.46 pp`) — all PASS. **Adult `B=3`:** `shuf_labels` `76.38%` (`−3.45 pp`, PASS), `shuf_typing` `76.16%` (`−3.67 pp`, PASS), **`shuf_posterior` `79.83%` (`−0.002 pp`, FAIL)**. | `shuffled_posterior` matched `outbound` on `C_adult`, proving epistemic trust typing — not script-posterior permutation — accounted for the Adult shift gain. |
| **H5 — Byte and cost frontier** | **supported** | Deployed bytes: `415 B` (synthetic), `370 B` (Adult), `331 B` (Heart Disease) — all `≤ 1,024 B`. `0` byte violations, `0` budget violations across `7,666,668` cases. Max offline planning: `10.75 s` (`≤ 30.0 s`), `80,000` search evals (`≤ 250,000`). | All byte, cost, and planning caps respected; fallback rates reported per regime. |
| **H6 — Replication** | **supported (verifier PASS; clean-clone rerun not executed)** | Phase 4 elapsed `1,377.7 s` (`22.96 min < 30 min`). Zero-dependency stdlib `verifier/verify_verdict.py` returned **`"status": "PASS"`**, `576` runs verified, `7,666,668` per-case records verified, `12` manifest SHA-256 hashes verified, `errors: []`. *(Note: `registry.json` leaves `H6.status = "pending_verifier"` because verification ran strictly after writing the registry.)* | Verifier arithmetic matches registry exactly (`H1_stdlib: +8.146875 pp`, `H2_stdlib: +0.801548 pp`). Full second `scripts/replicate.py` run from a fresh clone was not executed in this session. |

---

## Where the Breakthrough Died

1. **Synthetic vs real-data gap (Naive Bayes independence bias):** On Adult `C_cost_skewed`, `greedy_ig` (`175 B`, `83.06%`) beat both `OUTBOUND` (`80.33%`) and oracle NB `ceiling_native` (`80.34%`). On Heart Disease cross-site shift, **`byte_matched_conv` (`155 B` dropout-calibrated `LogisticRegression`)** crushed `OUTBOUND` by **`+17.03 pp`** (`C_cost_skewed`) and **`+16.07 pp`** (`C_compound_shift`). Active question selection inside a Naive Bayes model cannot beat a correlated-feature linear model when real features are redundant or hospital missingness shifts catastrophically.
2. **Trust typing ≠ script posterior on real data:** On `C_adult`, `OUTBOUND`'s `+3.58 pp` (`C_untrusted_noisy`) and `+2.41 pp` (`C_compound_shift`) gains came almost entirely from **epistemic trust typing** (`abl_no_trust` plunged `−6.55 pp` and `−7.21 pp`; `shuffled_typing` fell `−3.67 pp`), whereas `shuffled_posterior` tied `outbound` (`−0.002 pp`).
3. **Stream dependence (synthetic):** On single-case stateless evaluation (resetting stream state every job), Family B accuracy collapsed to `35.0%–75.0%` (mean `56.7%` vs `74.09%` best control). OUTBOUND needs a **label-free fleet stream** of ~10–60 jobs to identify unseen parity flips, stale caches, inverted drafts, and permutations.
4. **Hard protocol gates caught two real limits:** (a) Heart Disease NB `ceiling_full_info` (`72.18%`) was beaten by `byte_matched_conv` (`78.18%`), triggering ceiling-validity failure and blocking H3; (b) `outbound` and `abl_no_fallback` had identical traces on the synthetic seed-`1001` `outs[:800]` probe (`fb = 0.0001` across Family B, firing only on rare seeds of `B_permuted_slots`: `76.12%` vs `75.09%`, `+1.03 pp`).

---

## Winning Controls (Headlines Where Controls Won)

- **Family C Adult `C_cost_skewed` (`B=3`):** **`greedy_ig` (`175 B`) — `83.06%`** (`+2.73 pp` over `OUTBOUND` `80.33%`).
- **Family C Adult `C_nominal` (`B=4`, `B=6`):** **`byte_matched_conv` (`175 B` dropout-LR) — `82.51%` / `84.50%`** (`+1.23 pp` / `+0.41 pp` over `OUTBOUND`).
- **Family C Heart Disease `C_cost_skewed` & `C_compound_shift` (`B=3`):** **`byte_matched_conv` (`155 B` dropout-LR) — `78.18%` / `73.38%`** (`+17.03 pp` / `+16.07 pp` over `OUTBOUND`).
- **Family C Heart Disease `C_missing_high` & `C_nominal` (`B=3`):** **`mapper_recovery` (`194 B`) — `64.67%` / `64.03%`** (`+13.19 pp` / `+0.96 pp` over `OUTBOUND`).
- **Family A `A_nominal_B1` (`B=1`):** **`guarded` (`156 B`) — `85.24%`** (`+0.25 pp` over `OUTBOUND` `84.99%`).
- **Family B `B_cost_skewed`, `B_insp_0`, `B_compound_B`:** **`greedy_ig` / `local` / `mapper`** edged `OUTBOUND` by `+0.35 pp`, `+0.22 pp`, and `+0.17 pp` respectively (all within the `−0.50 pp` floor).

---

## Next Decisive Experiment

Replace the Naive Bayes core in `OUTBOUND` (on Family C) with a **≤ 1,024-byte feature-dropout-calibrated L2 `LogisticRegression` + epistemic trust typing + script-posterior-weighted acquisition** (combining the `155 B` dropout-LR that won Heart Disease `78.18%` and Adult `B=4/6` with the trust-typing mechanism that added `+3.58 pp` on `C_untrusted_noisy` and `+2.41 pp` on `C_compound_shift`), tested on a **new sealed real multi-site dataset** (e.g., UCI Bank Marketing temporal split or a freshly sealed Adult/Heart-Disease rerun under a new preregistration tag) with **bar**: beat BOTH `dropout-LR + mapper` AND `greedy_ig` by **`≥ +2.0 pp` macro-mean across all shifted regimes** with **all three shuffled controls (including `shuffled_posterior`) collapsing by ≥ 50% of gain**.
