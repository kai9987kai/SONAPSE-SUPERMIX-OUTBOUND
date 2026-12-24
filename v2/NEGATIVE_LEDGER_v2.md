# Negative Results & Anomaly Ledger — v2

- **Gate #4 failure on `bank_marketing` chronological split (2026-12-24):** `bank-full.csv` first 60% (`train`) has `pos = 5.0%` and max train MI `0.0016` (`marital`). On `val` (`N=9,042`, `pos = 11.8%`), all 16 arms including `ceiling_full_info` and `ceiling_hindsight` predicted all zeros (`88.21%` accuracy, `50.0%` balanced accuracy, `0.00 pp` opportunity gap). Replaced with `online_shoppers` chronological monthly split (`Feb–Jul → Aug–Oct → Nov–Dec`) via `PREREGISTRATION_AMENDMENT_v2.1.md` before opening any v2 sealed test.
- **Validation bugs caught pre-sealed (2026-12-24):**
  - Myopic `/cost` division hurt `wine_quality` `C_cost_skewed` (`69.08%` vs `73.78%` `dropout_lr_mapper`); removing it raised val to `72.45%`.
  - Using `p_ev` alone on near-uniform `wine_quality` quartile bins yielded flat `q_draft` likelihoods (`p_rel ≈ p_noi ≈ p_cor ≈ 0.25`); updated to `0.5*p_ev + 0.5*p_marg`.
  - Hard `0.55` threshold on `w_draft_use` silently protected `shuffled_posterior` on `online_shoppers` `C_untrusted_noisy` (`82.17%` tie); replaced with smooth `0.85 * q_draft[0]`.
  - Dropout-LR `ceiling_full_info` (`84.41%`) was beaten by `outbound_v2` (`86.36%`) and `dropout_lr_local` (`86.57%`) on `online_shoppers` `C_cost_skewed` val; upgraded `ceiling_full_info` to unmasked full-feature L2 `LogisticRegression(C=0.5)` (`87.48%`).
- **v2 sealed run negative results (2026-12-24, commit `fbad5b7`, manifest SHA-256 `ccb913a37fa735df16284df833cb448be82cd440c41f60e247161e8f7befc4a7`):**
  - **Overall verdict: `V2_NEGATIVE_RESULT`**. Despite `outbound_v2` (`476 B`) clearing `+5.20 pp` vs `dropout_lr_mapper` and `+4.38 pp` vs `greedy_ig` on `online_shoppers` `Nov–Dec`, it lost `-0.91 pp` vs per-regime best control (`greedy_ig` won `C_missing_high` by `+1.79 pp` and `C_untrusted_reliable` by `+2.79 pp`).
  - **`V2-H2` falsified:** `shuffled_posterior` (`81.35%`, `bal=57.82%`) matched `outbound_v2` (`81.37%`, `bal=57.50%`, drop `-0.02 pp`), and `shuffled_labels` (`79.34%`, `bal=50.00%`) retained `53.7%` of the `+4.38 pp` gain above `greedy_ig` due to the `79.34%` majority baseline.
  - **`wine_quality` cross-cultivar shift (`white -> red`, `N=1,599`):** Static 217-byte `dropout_lr_conv_impact` (`61.86%`, `bal=61.03%`), `dropout_lr_mapper` (`61.12%`), `greedy_ig` (`60.48%`), and even `shuffled_posterior` (`58.30%`) all beat `outbound_v2` (`57.42%`, `bal=55.29%`).
  - **`V2-H3` ceiling-validity failed (`58` violations):** Unmasked source-trained `ceiling_full_info` (`84.30%` on `online_shoppers`, `59.29%` on `wine_quality`) was beaten by 3-feature controls under real distribution shift.
  - **Arm distinctness:** `dropout_lr_mapper` and `dropout_lr_greedy_ig` produced identical traces on the `online_shoppers` `B=3` probe slice.
