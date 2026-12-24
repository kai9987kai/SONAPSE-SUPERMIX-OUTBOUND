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
