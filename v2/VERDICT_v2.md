# VERDICT — SONAPSE-SUPERMIX-OUTBOUND v2

**Overall preregistered verdict:** **`V2_NEGATIVE_RESULT`** (Breakthrough bar **NOT met**.)

**Plain statement:** On the frozen v2 sealed temporal-shift test (**UCI Online Shoppers `Nov–Dec`**, `N = 4,725`, `pos = 20.66%`, majority = `79.34%`, tag `v2-amendment-v2.1`, commit `fbad5b77b6f670eb386c62f398f9c35e930c3857`, manifest SHA-256 `ccb913a37fa735df16284df833cb448be82cd440c41f60e247161e8f7befc4a7`), **`outbound_v2` (`476 B`)** cleared both named comparison bars by wide margins — **`+5.20 pp` vs `dropout_lr_mapper`** (95% CI `[+4.95, +5.45]`) and **`+4.38 pp` vs `greedy_ig`** (CI `[+4.13, +4.64]`), and edged `dropout_lr_mapper_recovery` (`80.85%`) by `+0.52 pp` (`bal = 57.50%` vs `56.17%`). **However, the campaign verdict is decisively `V2_NEGATIVE_RESULT`** because:

1. **`V2-H2` (`falsified`):** `shuffled_posterior` **did not collapse** (`81.35%` vs `81.37%`, drop `−0.02 pp`, retained `99.5%`, and higher balanced accuracy `57.82%` vs `57.50%`). `shuffled_labels` dropped to the majority-class floor (`79.34%`, `bal = 50.00%`, retaining `53.7%` of the `+4.38 pp` gain above `greedy_ig` due to the `79.34%` majority baseline). Only `shuffled_typing` collapsed (`78.43%`, drop `−2.94 pp`, retained `32.8%`).
2. **Simple controls won on regime-wise best and cross-domain shift:** On `online_shoppers` `B=3`, `outbound_v2` lost **`−0.91 pp`** (CI `[−1.05, −0.76]`) to per-regime best control (`greedy_ig` won `C_missing_high` by `+1.79 pp` and `C_untrusted_reliable` by `+2.79 pp`). On **cross-cultivar `wine_quality` (`white → red`, `N = 1,599`, `pos = 53.47%`)**, simple static controls **crushed `outbound_v2` (`409 B`, `57.42%`, `bal = 55.29%`)**: `dropout_lr_conv_impact` (`217 B`) **`61.86%`** (`bal = 61.03%`), `dropout_lr_mapper` (`217 B`) **`61.12%`**, `greedy_ig` **`60.48%`**, and even **`shuffled_posterior` (`58.30%`)** beat `outbound_v2`!
3. **`V2-H3` (`falsified` — ceiling-validity gate):** Unmasked full-feature LR `ceiling_full_info` was beaten by 3-feature controls under both real distribution shifts (`58` regime-arm violations: `online_shoppers` `84.30%` vs `greedy_ig` `85.16%`; `wine_quality` `59.29%` vs `dropout_lr_conv_impact` `70.04%` nominal). Byte (`≤ 1,024 B`) and budget caps had **`0` violations**.
4. **Arm distinctness:** `dropout_lr_mapper` and `dropout_lr_greedy_ig` produced identical traces on the `online_shoppers` `B=3` probe slice (top-3 features by static MI matched NB IG ordering).

---

## Provable v2 Freeze Chain

- `v2-prereg-v1.0` (`d263a14`): `v2/PREREGISTRATION_v2.md`, protocol, Bank Marketing + Wine Quality manifest (prior to data parsing).
- `v2-amendment-v2.1` (`fbad5b7`): pre-sealed amendment replacing degenerate `bank_marketing` chronological split (`0.00 pp` opportunity gap on val) with `online_shoppers` chronological split (`Feb–Jul → Aug–Oct → Nov–Dec`), removing myopic `/cost` distortion, adding `p_marg` into `q_draft` likelihood, smoothing `w_draft_use = 0.85 * qd[0]`, and upgrading `ceiling_full_info` to unmasked LR.
- **Zero-dependency verification:** `python v2/verifier/verify_v2.py` returned **`"status": "PASS"`** (`320` runs, **`2,021,376`** sealed per-case records, `8` manifest SHA-256 hashes, `0` byte/budget violations, `errors: []`).

---

## Key Sealed Tables (`B = 3` Macro-Mean Across 5 Shifted Regimes)

### Primary: UCI Online Shoppers (`Nov–Dec`, `N = 4,725`, `pos = 20.66%`, `maj = 79.34%`)

| Arm | Acc (%) | Bal. Acc (%) | FB Rate | Bytes | Note |
|---|---:|---:|---:|---:|---|
| `ceiling_full_info` | 84.30 | 67.41 | 0.000 | 163 | Unmasked full-feature LR (violated on `C_nominal`/`C_untrusted_reliable`) |
| `ceiling_hindsight` | 83.94 | 61.12 | 0.000 | 163 | Knapsack on dropout-LR weights (violated on `C_untrusted_reliable`) |
| `abl_no_fallback` | 81.39 | 57.56 | 0.000 | 476 | |
| **`outbound_v2`** | **81.37** | **57.50** | **0.333** | **476** | `+5.20 pp` vs `dropout_lr_mapper`, `+4.38 pp` vs `greedy_ig`, `−0.91 pp` vs best/regime |
| `shuffled_posterior` | 81.35 | 57.82 | 0.251 | 476 | **FAIL V2-H2** (`−0.02 pp`, higher bal. acc.) |
| `dropout_lr_mapper_recovery` | 80.85 | 56.17 | 0.000 | 289 | Best non-shuffled algorithmic control overall |
| `shuffled_labels` | 79.34 | 50.00 | 0.268 | 476 | Majority-class collapse (`53.7%` retained vs `greedy_ig`) |
| `dropout_lr_random` | 78.78 | 51.66 | 0.000 | 343 | |
| `shuffled_typing` | 78.43 | 55.81 | 0.342 | 476 | PASS V2-H2 (`−2.94 pp`, `32.8%` retained) |
| `abl_no_posterior` | 78.02 | 59.49 | 0.000 | 476 | Trusting corrupted drafts blindly |
| `abl_no_trust` | 77.37 | 58.13 | 0.598 | 476 | |
| `greedy_ig` | 76.99 | 61.06 | 0.000 | 335 | Won `C_missing_high` (`81.44%`) & `C_untrusted_reliable` (`85.16%`) |
| `dropout_lr_conv_impact` | 76.50 | 59.41 | 0.000 | 241 | |
| `dropout_lr_mapper` | 76.17 | 59.30 | 0.000 | 241 | Tied with `dropout_lr_greedy_ig` |
| `dropout_lr_local` | 75.46 | 59.36 | 0.000 | 335 | Won `C_cost_skewed` (`84.78%`) |

### Secondary: UCI Wine Quality (`white → red`, `N = 1,599`, `pos = 53.47%`, `maj = 53.47%`)

| Arm | Acc (%) | Bal. Acc (%) | FB Rate | Bytes |
|---|---:|---:|---:|---:|
| **`dropout_lr_conv_impact`** | **61.86** | **61.03** | 0.000 | **217** |
| `dropout_lr_mapper` | 61.12 | 60.01 | 0.000 | 217 |
| `greedy_ig` | 60.48 | 59.94 | 0.000 | 294 |
| `dropout_lr_local` | 60.45 | 59.35 | 0.000 | 294 |
| `abl_no_posterior` | 59.79 | 58.03 | 0.000 | 409 |
| `ceiling_full_info` | 59.29 | 61.58 | 0.000 | 155 |
| `shuffled_posterior` | 58.30 | 56.00 | 0.603 | 409 |
| `dropout_lr_mapper_recovery` | 57.92 | 55.97 | 0.000 | 250 |
| `outbound_v2` | 57.42 | 55.29 | 0.596 | 409 |
| `shuffled_typing` | 54.88 | 52.14 | 0.992 | 409 |
| `shuffled_labels` | 53.47 | 50.00 | 0.596 | 409 |

---

## Core Takeaway Across v1 + v2 Combined

Across **four real-world datasets** (`Adult`, `Heart Disease`, `Bank Marketing` gate-check, `Online Shoppers`, `Wine Quality`), **two classifier cores** (Naive Bayes in v1, dropout-calibrated L2 `LogisticRegression` in v2), and **`9.69 million` stdlib-verified sealed per-case records** (`7,666,668` v1 + `2,021,376` v2):

1. **Epistemic trust typing (`EVIDENCE` vs `DRAFT`) is the real, reproducible winner on non-synthetic data** — dropping it crashed accuracy in **every** adversarial-draft regime (`shuffled_typing`: `−3.67 pp` Adult, `−2.94 pp` Online Shoppers, `−2.54 pp` Wine Quality, `−26.46 pp` Family B).
2. **Script-hypothesis posterior + active acquisition wins massively on structured synthetic shifts** (`+8.15 pp` Family B, `−57.53 pp` `shuffled_posterior` collapse) **but did NOT beat strong simple controls or survive `shuffled_posterior` on real tabular data**, because real tabular datasets rarely expose clean algebraic structure (XOR/parity/echoes), and a **217-byte static dropout-LR** (`dropout_lr_conv_impact` / `dropout_lr_mapper`) or `greedy_ig` outperformed dynamic posterior acquisition under real temporal and cross-domain shift.
