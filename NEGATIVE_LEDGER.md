# Negative Results & Anomaly Ledger — SONAPSE-SUPERMIX-OUTBOUND

Every failed check, losing control comparison, protocol amendment, crash rerun, and negative result is preserved here without deletion or softening.

## Log

- **Phase 0 (2026-12-24):** Initialized ledger prior to any training, validation, or sealed runs.
- **Download note (2026-12-24):** Python `requests.get` timed out reading `adult.zip` chunked stream from `archive.ics.uci.edu`; resolved cleanly via `curl.exe -L --retry 3` downloading `adult.data`, `adult.test`, and `heart+disease.zip` with exact SHA-256 verification pinned in `configs/datasets_manifest.json`.
- **Phase 2 bug (2026-12-24):** Initial `RealAFACeilingAgent.run_stream` omitted `return outcomes` at end of method (fixed before re-running Family C validation).
- **Phase 2 ceiling-validity finding — Adult NB double-counting (2026-12-24):** On `adult` validation (`N=6,513`), Naive Bayes `ceiling_full_info` scored `80.93%` and `C_cost_skewed` `ceiling_native` scored `80.27%`, both beaten by `greedy_ig` (`82.91%`), `guarded` (`81.94%`), `mapper` (`81.94%`), and `mapper_recovery` (`81.94%`) because skewed cost prevented buying both redundant features `marital_status` and `relationship`. Fixed `ceiling_full_info` to full-feature L2 `LogisticRegression` (`85.24%` val) via `PREREGISTRATION_AMENDMENT_v1.1.md` prior to OUTBOUND/sealed runs.
- **Phase 2 site-shift finding — Heart Disease VA Long Beach (2026-12-24):** Train site (`Cleveland`, `N=303`) has `45.9%` positive and `<1.5%` missing `ca`/`thal`; val site (`VA Long Beach`, `N=200`) has `74.5%` positive, `99.0%` missing `ca`, and `83.0%` missing `thal`. Full-feature `LogisticRegression` (`44.0%`) and `HistGradientBoostingClassifier` (`28.0%`) collapse severely on VA relative to majority-class (`74.5%`) and Naive Bayes (`69.0%`), and non-adaptive controls score `25.5%` on `C_nominal` because they waste queries on missing `thal`/`ca` and default to Cleveland's negative prior!
- **Phase 2 weak-control fix (2026-12-24):** Unaugmented `byte_matched_conv` (`LogisticRegression`) scored `70.60%` on `adult` `C_nominal` and `62.69%` on `C_untrusted_noisy` due to zero-imputation shift; upgraded to feature-dropout-calibrated `LogisticRegression` in `PREREGISTRATION_AMENDMENT_v1.1.md` (strictly train-only, identical `175 B` footprint).
