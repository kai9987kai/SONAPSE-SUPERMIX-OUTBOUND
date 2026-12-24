# PREREGISTRATION v2 — Dropout-LR OUTBOUND on Fresh Real Shifted Datasets

**Status:** Frozen before any v2 data parsing, training, validation, or sealed opening.  
**Tag:** `v2-prereg-v1.0`  
**Parent campaign:** v1 sealed verdict `NEGATIVE_RESULT` (`phase6-verdict-v1.0`, commit `81dace4`; untouched and immutable).  
**Protocol config:** [`v2/configs/protocol_v2.json`](configs/protocol_v2.json)  
**Dataset manifest:** [`v2/configs/datasets_manifest_v2.json`](configs/datasets_manifest_v2.json)

---

## 1. Scientific Question (Exact Next Decisive Experiment from v1)

Does replacing the Naive Bayes core of `OUTBOUND` on real active feature acquisition with a **`≤ 1,024`-byte feature-dropout-calibrated L2 `LogisticRegression` + epistemic trust typing + script-posterior-weighted acquisition** beat **both** `dropout_lr_mapper` **and** `greedy_ig` by **`≥ +2.0 pp` macro-mean** across all shifted regimes on a fresh real temporal-shifted dataset, with **all three shuffled controls — including `shuffled_posterior` — losing `≥ 50%` of the gain**?

To prevent classifier-core confounding, **every** dropout-LR control (`dropout_lr_mapper`, `dropout_lr_mapper_recovery`, `dropout_lr_greedy_ig`, `dropout_lr_local`, `dropout_lr_conv_impact`, `dropout_lr_random`) shares the **exact same `int8`-quantized dropout-LR weights**, alongside v1's NB `greedy_ig` control.

## 2. Fresh Real Datasets (Zero Overlap with v1)

1. **Primary — UCI Bank Marketing (`bank-full.csv`, ID 222, DOI `10.24432/C5K306`, CC BY 4.0, SHA-256 `e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4`):**
   - `45,211` rows. Drops `duration` (outcome leakage), `month`, and `day`. `13` pre-call features discretized strictly on `train` (`≤ 4` bins per feature).
   - Chronological temporal split: `train = [0:27126]`, `val = [27126:36168]` (`9,042`), `sealed_test = [36168:45211]` (`9,043`).
2. **Secondary — UCI Wine Quality (ID 186, DOI `10.24432/C56S3T`, CC BY 4.0, SHA-256 `3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4`):**
   - Cross-cultivar domain shift: `train = 80%` stratified white (`3,918`), `val = 20%` stratified white (`980`), `sealed_test = 100%` red (`1,599`). Target: `quality >= 6`.

## 3. Regimes (`B = 3` Primary; `B ∈ {1, 2, 4, 6}` Curve on `bank_marketing`)

- `C_nominal`: uniform cost `1`, no extra missingness, no `DRAFT` tags.
- `C_cost_skewed` *(primary)*: top-3 train-MI features cost `2`, others `1`.
- `C_missing_high` *(primary)*: top-2 train-MI `60%` missing, next-2 `35%`, rest `15%`.
- `C_untrusted_noisy` *(primary)*: top-3 train-MI `75%` `DRAFT` (`85%` corrupted bin shift), rest `15%` `DRAFT`.
- `C_untrusted_reliable` *(primary)*: top-3 train-MI `75%` `DRAFT` (`0%` corrupted — tests whether `q_draft` posterior genuinely distinguishes reliable vs adversarial drafts instead of blindly discarding `DRAFT`).
- `C_compound_shift` *(primary)*: top-3 cost `2` + top-2 `50%` missing + top-4 `70%` `DRAFT` (`85%` corrupted).

## 4. Preregistered Hypotheses & Exact Pass/Fail Bars

Macro-mean paired bootstrap (`10,000` resamples, seed `20261225`, equal weight `1/5` per shifted regime) on `bank_marketing` sealed test (`N = 9,043`, `B = 3`, seeds `[4001..4003]` for stochastic regimes, `[4001]` for deterministic):

- **V2-H1 (Primary breakthrough bar):** `outbound_v2` beats **`dropout_lr_mapper`** by **`≥ +2.0 pp`** (95% CI low `> 0`) **AND** beats **`greedy_ig`** by **`≥ +2.0 pp`** (95% CI low `> 0`). *(We also report comparison against `dropout_lr_mapper_recovery` and per-regime best control, plus balanced accuracy and majority-class baseline.)*
- **V2-H2 (Strict shuffled collapse):** On `bank_marketing` primary macro-mean, each of `shuffled_posterior`, `shuffled_typing`, and `shuffled_labels` loses **`≥ 50%`** of `outbound_v2`'s gain over `max(dropout_lr_mapper, greedy_ig)`. If any shuffled control retains `> 50%` of the gain (or matches `outbound_v2`), **V2-H2 is falsified and V2-H1 cannot be claimed.**
- **V2-H3 (Byte, budget, and ceiling gates):** Every byte-capped arm `≤ 1,024` uncompressed bytes (including train-fitted `bin_meta_raw`, round-trip verified); `0` budget violations; `ceiling_full_info` (full-feature dropout-LR) and `ceiling_hindsight` (knapsack on dropout-LR weights) beat or tie all non-ceiling controls on every regime.
- **V2-H4 (Domain shift secondary — reported):** Full results on `wine_quality` (`white → red`, `N = 1,599`) reported with absolute accuracy, balanced accuracy, and majority-class baseline.
- **V2-H5 (Zero-dependency verification):** Stdlib-only `v2/verifier/verify_v2.py` checks SHA-256 manifest, recomputes counts/accuracies/costs/fallback/CIs from `v2/results/sealed/per_case_records.csv.gz`, and matches `v2/results/registry_v2.json` exactly.

**Overall v2 verdict rule:** `V2_BREAKTHROUGH_CANDIDATE` iff V2-H1 + V2-H2 + V2-H3 + V2-H5 all pass; otherwise `V2_NEGATIVE_RESULT` (publishing winning controls as headline).
