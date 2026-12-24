# PREREGISTRATION AMENDMENT v2.1 (Pre-Sealed)

**Status:** Committed and tagged **before** opening any v2 sealed split (`online_shoppers` `Nov–Dec`, `wine_quality` `red`).  
**Amends:** `v2/PREREGISTRATION_v2.md` (`v2-prereg-v1.0`, commit `d263a14ffcb17ed1d4195ff4284194ccdfca263c`).  
**Tag:** `v2-amendment-v2.1`

## Changes (All Triggered Strictly by Validation Gates)

1. **Primary dataset switched from `bank_marketing` to `online_shoppers` (Gate #4 opportunity-ceiling failure).**  
   On `bank_marketing` chronological `train = [0:27126]` (`pos = 5.0%`, top MI = `0.0016`) and `val = [27126:36168]` (`pos = 11.8%`), **every** arm including `ceiling_full_info` and `ceiling_hindsight` predicted all zeros (`88.21%` accuracy, `50.0%` balanced accuracy, **`0.00 pp` opportunity gap**). Per Gate #4, we did not open `bank_marketing`'s sealed split and substituted **UCI Online Shoppers Purchasing Intention** (ID 468, DOI `10.24432/C5F88Q`, CC BY 4.0, SHA-256 `2972e6184d3ad7beaaa831d9fc2b059dc3ee29df69d1ec593c466a5cd8485d14`) with a chronological monthly split (`train = Feb–Jul`, `N=6,175`, `pos=10.6%`; `val = Aug–Oct`, `N=1,430`, `pos=19.4%`; `sealed_test = Nov–Dec`, `N=4,725`; `Month` dropped as feature). `wine_quality` (`white → red`) remains the secondary cross-domain dataset.

2. **Algorithmic fixes in `outbound_v2` (strictly validation-only):**
   - Removed myopic `/cost` division in `outbound_v2`'s discrete-budget acquisition (`wine_quality` `C_cost_skewed` improved `69.08% → 72.45%` on val).
   - Combined verified-evidence predictive likelihood `p_ev` with empirical train marginal `p_marg` (`p_base = 0.5*p_ev + 0.5*p_marg`) inside `_update_draft_posterior` so `q_draft` separates clean vs bin-shifted drafts on skewed real features (on `online_shoppers` val, `C_untrusted_reliable` locked `qd=[215, 24, 16]` vs `C_untrusted_noisy` `qd=[23, 103, 129]`).
   - Replaced the hard `0.55` cliff on `w_draft_use` with smooth posterior-expected epistemic weight `w_draft_use = 0.85 * q_draft[0]` (strictly `< EVIDENCE = 1.0`, zero magic cliff, and ensures `shuffled_posterior` genuinely perturbs draft weighting).

3. **Full-information ceiling fix (Gate #3):**  
   Upgraded `ceiling_full_info` to unmasked full-feature L2 `LogisticRegression(C=0.5)` (`87.48%` on `online_shoppers` val vs `84.41%` dropout-LR, clearing all 3-feature controls).

## Unchanged

All hypotheses (`V2-H1`..`V2-H5`), bars (`≥ +2.0 pp` over both `dropout_lr_mapper` and `greedy_ig`, `≥ 50%` gain drop for all three shuffled controls including `shuffled_posterior`), byte cap (`≤ 1,024 B`), budgets, and seeds remain **unchanged**.
