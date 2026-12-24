# PREREGISTRATION AMENDMENT v1.1 (Pre-Sealed, Phase 2)

**Status:** Committed and tagged **before** OUTBOUND implementation (Phase 3) and **before** any sealed data is generated or opened (Phase 4).  
**Amends:** `PREREGISTRATION.md` (`phase0-prereg-v1.0`, commit `978ec8251275391f9ea178b29ff61070ec2307fe`).  
**Tag:** `phase2-amendment-v1.1`

---

## Reason for Amendment (Triggered by Phase 2 Validation Gates)

Running Phase 1 controls and Phase 2 ceilings strictly on validation splits surfaced two methodological weaknesses before any candidate existed or any sealed split was touched:

1. **Weak `byte_matched_conv` control on Family C (`adult`).**  
   Standard full-feature `LogisticRegression` scored `70.60%` on `C_nominal` and `62.69%` on `C_untrusted_noisy` when evaluated with only 3 observed features (zero-imputing the remaining 9 features skewed the intercept).  
   **Fix:** Train `byte_matched_conv` strictly on `train` with feature-level dropout augmentation (`p_keep ∈ {0.20, 0.30, 0.45}` plus unmasked train) before `int8` quantization. Deployed byte footprint is unchanged (`175 B` on Adult, `155 B` on Heart Disease).

2. **Ceiling-validity violation of NB `ceiling_full_info` on `adult` `C_cost_skewed`.**  
   Naive Bayes `ceiling_full_info` scored `80.93%` on `adult` validation (double-counting correlated `marital_status` and `relationship`), which was beaten by `greedy_ig` (`82.91%`), `guarded` (`81.94%`), `mapper` (`81.94%`), and `mapper_recovery` (`81.94%`) under `C_cost_skewed` (where skewed cost blocked double-counting both features!).  
   **Fix:** Upgrade `ceiling_full_info` on `adult` to train-fitted full-feature L2 `LogisticRegression` (`85.24%` on val, dominating all non-ceiling controls across all 5 regimes). On `heart_disease`, retain Naive Bayes for `ceiling_full_info` (`69.00%` on VA Long Beach val > all controls, vs full-feature LR `44.00%` and HGB `28.00%` which collapse because `ca` is 99% missing and `thal` is 83% missing in VA!). Document `ceiling_native` (NB-planner reference) separately from `ceiling_hindsight` and `ceiling_full_info` whenever NB independence fails.

3. **Optimization only (math-equivalent).**  
   Added exact memoization to `SyntheticCeilingAgent._native_value` (with `pre_mask` so stale-retry semantics are exact) and commutative `s >= start_s` pruning to `SyntheticCeilingAgent.ceiling_hindsight`.

## Unchanged Protocol Elements

All hypotheses (H1–H6), bars (`≥ +2.0 pp`, `≥ −0.5 pp`, retention `≥ 0.80`, shuffled drop `≥ 0.50`), byte cap (`≤ 1,024 B`), planning caps, datasets, splits, budgets, seeds, and sealed test rules remain **100% unchanged**.
