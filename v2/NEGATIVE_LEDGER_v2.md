# Negative Results & Anomaly Ledger — v2

- **Gate #4 failure on `bank_marketing` chronological split (2026-12-24):** `bank-full.csv` first 60% (`train`) has `pos = 5.0%` and max train MI `0.0016` (`marital`). On `val` (`N=9,042`, `pos = 11.8%`), all 16 arms including `ceiling_full_info` and `ceiling_hindsight` predicted all zeros (`88.21%` accuracy, `50.0%` balanced accuracy, `0.00 pp` opportunity gap). Replaced with `online_shoppers` chronological monthly split (`Feb–Jul → Aug–Oct → Nov–Dec`) via `PREREGISTRATION_AMENDMENT_v2.1.md` before opening any v2 sealed test.
- **Validation bugs caught pre-sealed (2026-12-24):**
  - Myopic `/cost` division hurt `wine_quality` `C_cost_skewed` (`69.08%` vs `73.78%` `dropout_lr_mapper`); removing it raised val to `72.45%`.
  - Using `p_ev` alone on near-uniform `wine_quality` quartile bins yielded flat `q_draft` likelihoods (`p_rel ≈ p_noi ≈ p_cor ≈ 0.25`); updated to `0.5*p_ev + 0.5*p_marg`.
  - Hard `0.55` threshold on `w_draft_use` silently protected `shuffled_posterior` on `online_shoppers` `C_untrusted_noisy` (`82.17%` tie); replaced with smooth `0.85 * q_draft[0]`.
  - Dropout-LR `ceiling_full_info` (`84.41%`) was beaten by `outbound_v2` (`86.36%`) and `dropout_lr_local` (`86.57%`) on `online_shoppers` `C_cost_skewed` val; upgraded `ceiling_full_info` to unmasked full-feature L2 `LogisticRegression(C=0.5)` (`87.48%`).
