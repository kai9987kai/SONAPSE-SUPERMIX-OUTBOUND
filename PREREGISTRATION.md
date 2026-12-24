# PREREGISTRATION — SONAPSE-SUPERMIX-OUTBOUND (v1.0.0)

**Status:** Frozen before any training, validation tuning, or sealed data generation.  
**Preregistration tag:** `phase0-prereg-v1.0`  
**Date:** 2026-12-24  
**Protocol config:** [`configs/protocol.json`](configs/protocol.json)  
**Dataset manifest:** [`configs/datasets_manifest.json`](configs/datasets_manifest.json)

---

## 1. Mission and Breakthrough Claim Under Test

**Mission:** Test whether **active question selection** — choosing a small subset of questions/features under a tight cost budget — preserves its advantage when the **structure of the questioning process itself changes** and on **non-synthetic real-world data**.

**Breakthrough claim under test:**  
A structure-robust active question selector (**OUTBOUND**), with a **deployed full-system footprint ≤ 1,024 uncompressed bytes** and a declared question/cost budget, beats the strongest non-ceiling control on each regime (Guarded-style, Local-style, Mapper/algorithmic expert, Mapper+recovery, Greedy entropy/information gain, Byte-matched conventional baseline, Random) by **≥ 2.0 percentage points (pp)** mean absolute accuracy on changed-structure conditions it was never tuned on (**Family B**) **and** on a non-synthetic real-world dataset (**Family C**), with paired 95% confidence intervals (CIs) excluding zero, **no primary regime worse than −0.5 pp** vs the best control, all three shuffled controls collapsing, full-system byte/planning caps respected, and a zero-dependency CPU verifier reproducing the headline table exactly.

**Evidence-base context (source-reported from prior programme records, not re-verified here):**
- COUNTERPOINT V11: targeted replay passed 8/8 consistency checks on two-inspection jobs (mostly +0.05 to +0.44 pp; Blackout +2.25/+2.38 pp), zero-check Pooled 5/8 vs Guarded, but promotion failed on all schedules and transfer collapsed to Retry 0/8 and Parity 1/8 vs Guarded.
- TRANSFER: frozen-head retention 63–66% OOD; byte-matched GRU and mapper won OOD.
- PARALLAX: advice reversed under structured replacement (−2.28 pp), shuffled-label control above trained selector.
- REBOUND: opportunity ceiling capped gains below target (trigger reach bottleneck).
- ARBOR: simple three-slot latch and shuffled wiring matched 48/48.
- PRINCIPIA H6: epistemic typing separated evidence from draft (source-reported 0.82% vs 98.1% sycophancy).

---

## 2. Candidate Mechanism: OUTBOUND (Frozen Architecture)

OUTBOUND combines six declared components, strictly excluding neural bloat, LLM calls, or hand-coded test-script rules:

1. **Script-hypothesis posterior (`q(h)`):** Discrete, quantized log-posterior over a small declared set of generic structural hypotheses (parity polarity/availability, retry freshness/staleness, draft-answer reliability, cost/missingness regime, and generic slot-order symmetries). Updated strictly **unsupervised** (no labels `y` ever revealed during evaluation) from observable signals: erasures, trust tags, parity consistency, cost charged, and agreement between pre-inspected and re-queried answers. Cross-case posterior bytes are strictly counted inside the 1,024-byte cap.
2. **Robust question choice:** Chooses each legal remaining question `a` (`cost(a) ≤ remaining_budget`) maximizing posterior-expected accuracy gain per unit cost minus a minimax worst-plausible-script regret penalty `λ · max_{h ∈ plausible} [max_{a'} G(a', h) - G(a, h)]`, with optional information-gathering tie-break on script uncertainty when entropy `H(q)` is high.
3. **Coverage-first triggering:** Computes posterior label uncertainty (top-2 margin / entropy) and triggers active questioning across all uncertain cases, including cold-start (`insp_rate = 0%`) and `DRAFT`-only pre-inspections, preventing the narrow-trigger bottleneck identified by REBOUND.
4. **Trust typing:** Separates observations into `EVIDENCE` (`trust=1`) and `DRAFT` (`trust=0`). `EVIDENCE` updates latent belief `b(z)` and script posterior `q(h)` at full hypothesis likelihood weight. `DRAFT` observations never overwrite verified `EVIDENCE` state and only weakly inform beliefs under `h`'s draft-reliability model (including discounting inverted/adversarial drafts once posterior mass favors the `draft_inverted` hypothesis).
5. **Byte discipline:** Exact uncompressed deployed accounting via `outbound/byte_accounting.py`: `total_deployed_bytes = params + tables + mutable_state + per_case_scratch ≤ 1,024`. Round-trip `load_deployed_bytes(export_deployed_bytes())` verification guarantees zero hidden state. Offline planning caps: ≤ 30.0 s CPU time, ≤ 512 MB peak RSS, ≤ 250,000 search evaluations per arm per family.
6. **Fallback honesty:** When script posterior entropy exceeds `τ_fb` AND no robust action clears a minimum safety margin above the conservative fallback policy, OUTBOUND delegates the action to the fallback policy and records `fell_back = 1`. Fallback rate is reported for every regime.

**Explicit exclusions (falsified directions, never rebuilt as candidate):** Connectome-wiring superiority, oscillator/attractor mechanisms, recursive self-model calibration, learned planning/imagination as the headline, JEPA/invariance transfer as the candidate objective, and recurrence-as-advantage on mapping-style panels.

---

## 3. Task Families and Data Governance

### Family A — Synthetic device jobs (in-structure sanity)
- Latent state `Z = (z_0, z_1, z_2, z_3) ∈ {0, 1}^4`, with `P(z_0=1) = P(z_1=1) = P(z_2=1) = 0.50`, `P(z_3=1) = 0.35`.
- Uniform 4-class diagnosis label `y ∈ {0, 1, 2, 3}`:
  - If `z_3 = 0`: `leaf = z_1` if `z_0 = 0` else `z_2`.
  - If `z_3 = 1`: `leaf = z_1 ⊕ z_2`.
  - `y = 2·z_0 + leaf`.
- 8 observable probe slots `c_0..c_7`: direct `z_0..z_3`, parity `z_1 ⊕ z_2`, parity `z_0 ⊕ z_1`, `DRAFT` echo of `z_0`, `DRAFT` echo of `z_1 ⊕ z_2`.
- Nominal script `A_nominal`: `insp_rate = 0.98`, pre-inspects `c_0, c_3, c_6` (`c_0, c_3` clean `EVIDENCE` with `err = 0.03` on 75% of jobs and flagged `DRAFT` with `err = 0.40` on 25%; `c_6` always `DRAFT` with `err = 0.15`). Active probe noise `eps = 0.03`, fresh retries, all costs `1`.
- Regimes: `A_nominal_B2` (`budget = 2`, primary in-structure anchor) and `A_nominal_B1` (`budget = 1`, secondary tight budget).
- Train: seed `[1]`, `4,000` jobs (`A_nominal` only). Validation: seeds `[201..205]`, `800` jobs/seed (`4,000` total). Sealed: seeds `[1001..1008]`, `1,000` jobs/seed (`8,000` total).

### Family B — Changed inspection scripts (decisive synthetic test)
Same underlying jobs `(Z, y)` evaluated on **12 primary changed-script regimes** never used for training, tuning, or calibration (validation uses held-out distinct parameter perturbations; sealed uses frozen unseen parameters derived at Phase 4):
1. `B_retry_stale` (`B=2`): high ambiguous pre-inspection, re-asking returns cached reading.
2. `B_retry_fresh_noisy` (`B=2`): heavy ambiguous pre-inspection (`ambig_prob = 0.55`, `pre_err = 0.48`), fresh retries succeed.
3. `B_parity_removed` (`B=2`): parity probes `c_4, c_5` return erasure (`-1`) at full cost.
4. `B_parity_inverted` (`B=2`): parity probes `c_4, c_5` flipped (`1 ⊕ parity`).
5. `B_insp_50` (`B=2`): inspection rate dropped to `50%`.
6. `B_insp_25` (`B=2`): inspection rate dropped to `25%`.
7. `B_insp_0` (`B=2`): inspection rate dropped to `0%` (100% cold start).
8. `B_cost_skewed` (`B=3`): direct probes `c_0, c_1, c_2` cost `2`; `c_3..c_7` cost `1`.
9. `B_permuted_slots` (`B=2`): probe slot indices permuted by a held-out unseen permutation (validation and sealed use distinct permutations; sealed permutation excluded from identity and validation permutation).
10. `B_untrusted_high` (`B=2`): `DRAFT` echoes `c_6, c_7` adversarially inverted (`err = 0.85`) and 40% of pre-inspected `c_0/c_3` arrive tagged `DRAFT` (`err = 0.80`).
11. `B_compound_A` (`B=2`): `insp_rate = 0.25` + `parity_inverted` + `untrusted_high`.
12. `B_compound_B` (`B=3`): `insp_rate = 0.00` + `cost_skewed` + `retry_stale` + `untrusted_high`.

Evaluation is a **label-free fleet stream** of `1,000` jobs per seed × `8` sealed seeds (`8,000` cases/regime; `96,000` paired decisions across all 12 primary Family B regimes). No labels `y` are ever revealed during evaluation. Single-case stateless diagnostic (zero cross-case carryover) is additionally reported as secondary context.

### Family C — Non-synthetic active feature acquisition (external validity)
- **Primary dataset:** UCI Adult Census Income (ID 2, DOI `10.24432/C5XW20`, CC BY 4.0). `adult.data` (`32,561` rows, SHA-256 `5b00264637dbfec36bdeaab5676b0b309ff9eb788d63554ca0a249491c86603d`) split stratified 80/20 (seed `42`) into `train`/`val`; official `adult.test` (`16,281` rows, SHA-256 `a2a9044bc167a35b2361efbabec64e89d69ce82d9790d2980119aac5fd7e9c05`) sealed. Columns `fnlwgt` and redundant text `education` dropped; 12 features discretized strictly on train.
- **Secondary dataset (multi-site clinical shift):** UCI Heart Disease (ID 45, DOI `10.24432/C52P4X`, CC BY 4.0; archive SHA-256 `b17cd273da9ce1caa4710fce80227ea454d4dbf9fcbc8e6a9121672751563adc`). Disjoint hospital split: `train = Cleveland` (`303`), `val = VA Long Beach` (`200`), `sealed_test = Hungarian (294) + Switzerland (123) = 417`. Binary target `num > 0`.
- **Protocol:** Agent starts with `0` features revealed per case and buys feature values sequentially within cost budget `B ∈ {1, 2, 3, 4, 6}` (primary `B = 3`), then classifies. No relabelling ever occurs.
- **Questioning regimes:** `C_nominal` (in-structure, uniform cost `1`), `C_cost_skewed` (top train-MI features jump to cost `2`), `C_missing_high` (high erasure rate on top train-MI features), `C_untrusted_noisy` (~35% acquisitions tagged `DRAFT` and corrupted toward wrong class/random bin), and `C_compound_shift` (skewed costs + high missingness + untrusted `DRAFT` acquisitions). Primary Family C regimes: the 4 shifted regimes on `adult` at `B = 3`. Evaluation seeds for stochastic shift realization: `[3001, 3002, 3003]` at primary budget `B = 3` (deterministic regimes `C_nominal`, `C_cost_skewed` and secondary budgets `B ∈ {1, 2, 4, 6}` run seed `[3001]` over all `16,281` real rows; paired across arms within each seed).

---

## 4. Arms (18 Total — Mandatory, Distinctness-Gated)

1. `outbound` — candidate (≤ 1,024 B)
2. `guarded` — conservative training-script-protecting control
3. `local` — locally greedy 1-step VOI under assumed nominal script
4. `mapper` — strongest hand-written algorithmic expert policy
5. `mapper_recovery` — `mapper` + same coverage-first trigger and trust-filtered recovery rule as `outbound`
6. `greedy_ig` — greedy Shannon entropy / mutual-information gain per unit cost
7. `byte_matched_conv` — conventional L2-regularized linear/logistic selector + classifier quantized to ≤ 1,024 B
8. `random` — uniform random legal question selector (floor)
9. `shuffled_posterior` — `outbound` with deranged/permuted script posterior (≤ 1,024 B)
10. `shuffled_typing` — `outbound` with randomly permuted `EVIDENCE`/`DRAFT` trust tags (≤ 1,024 B)
11. `shuffled_labels` — `outbound`-architecture parameters fitted on permuted training labels `y` (≤ 1,024 B)
12. `ceiling_hindsight` — oracle knowing true script `σ*` and realization noise within the declared budget (opportunity ceiling)
13. `ceiling_native` — oracle Bayes-optimal planner knowing exact true script `σ*` (no noise peek) within the declared budget
14. `ceiling_full_info` — oracle Bayes classifier observing all uncorrupted features/probes (unlimited budget)
15. `abl_no_posterior` — `outbound` without script posterior updates / minimax regret (≤ 1,024 B)
16. `abl_no_trust` — `outbound` treating `DRAFT` answers as full `EVIDENCE` (≤ 1,024 B)
17. `abl_no_coverage` — `outbound` with narrow pre-inspection-only trigger (≤ 1,024 B)
18. `abl_no_fallback` — `outbound` with fallback disabled (≤ 1,024 B)

**Hard arm-distinctness gate:** On a validation probe set covering nominal and shifted regimes, SHA-256 hashes of `(action_trace, y_pred)` must be pairwise distinct across all 18 arms (unless an exact identity is explicitly logged as a finding).

---

## 5. Preregistered Hypotheses and Exact Falsification Rules

All CIs use **paired bootstrap with 10,000 resamples**, `α = 0.05` (two-sided 95% CI), RNG seed `20261224`. "Best control" on a regime means the highest-accuracy arm among `non_ceiling_controls` (`guarded`, `local`, `mapper`, `mapper_recovery`, `greedy_ig`, `byte_matched_conv`, `random`) on that regime. We also report comparison against the single overall best control.

- **H1 — Changed-structure transfer (Primary).**  
  *Metric:* Mean across the 12 primary Family B regimes of `(acc(outbound) − acc(best_control_regime))` in pp, pooled paired bootstrap across all `8` sealed seeds (`[1001..1008]`, `8,000` jobs/regime, `96,000` paired decisions total).  
  *Pass:* Mean gain `≥ +2.0 pp`, paired 95% CI low `> 0.0 pp`, AND minimum per-regime gain `≥ −0.5 pp`.  
  *Falsified if:* Mean gain `< +2.0 pp`, OR CI includes zero (`ci_low ≤ 0`), OR any primary Family B regime `< −0.5 pp` vs its best control, OR H4 is falsified.

- **H2 — Non-synthetic validity (Primary).**  
  *Metric:* On Family C primary dataset (`adult` sealed test, `16,281` rows), mean across the 4 primary shifted regimes (`C_cost_skewed`, `C_missing_high`, `C_untrusted_noisy`, `C_compound_shift`) at primary budget `B = 3` (paired across evaluation seeds; `[3001..3003]` on stochastic regimes, `[3001]` on deterministic `C_cost_skewed`), OR dominance on `C_compound_shift` across every declared budget `B ∈ {1, 2, 3, 4, 6}`.  
  *Pass:* (a) Mean gain at `B = 3` across the 4 shifted regimes `≥ +2.0 pp` with paired 95% CI low `> 0.0 pp` and no shifted regime `< −0.5 pp`, **OR** (b) beats best control at every budget `B ∈ {1, 2, 3, 4, 6}` on `C_compound_shift` with mean gain `≥ +2.0 pp` and CI low `> 0.0 pp`.  
  *Falsified if:* Neither (a) nor (b) holds, OR H4 is falsified. (`heart_disease` cross-site results are reported in full alongside as secondary external-validity evidence.)

- **H3 — Retention (Reported).**  
  *Metric:* Ratio `R = mean_gain_FamilyB / gain_A_nominal_B2`, reported strictly alongside absolute gains in pp. Only evaluated if the ceiling-validity gate passes and `gain_A_nominal_B2 > 0`. Target threshold: `R ≥ 0.80`.

- **H4 — Controls collapse where they should.**  
  *Metric:* On Family B primary mean and Family C primary mean, each of `shuffled_posterior`, `shuffled_typing`, `shuffled_labels`.  
  *Pass:* For each shuffled control `s`, on both Family B and Family C (wherever `outbound − best_control > 0`), `acc(outbound) − acc(s) ≥ 0.50 · (acc(outbound) − acc(best_control))` **OR** `acc(s)` falls within `[acc_random_or_greedy − ∞, max(acc(random), acc(greedy_ig)) + 0.5 pp]` (or its CI vs the better of random/greedy includes zero or is negative). If any shuffled control matches or beats `outbound`, H4 is **falsified** and neither H1 nor H2 can be claimed.

- **H5 — Byte and cost frontier.**  
  *Pass:* Every arm in `byte_capped_arms` satisfies `total_deployed_bytes ≤ 1,024` (round-trip serialized); every case respects `cost_paid ≤ budget` (except `ceiling_full_info`); every arm respects `planning_caps` (`≤ 30.0 s`, `≤ 512 MB`, `≤ 250,000` search evals per arm per family); fallback rate is reported per regime.

- **H6 — Replication.**  
  *Pass:* Single command `python scripts/replicate.py` reproduces the headline registry tables on CPU in `< 30 minutes` from verified manifests, AND zero-dependency stdlib verifier `python verifier/verify_verdict.py` recalculates counts, accuracies, paired bootstrap CIs, and H1–H6 verdicts directly from sealed per-case records and matches `results/registry.json` exactly.

**Overall campaign verdict rule:**
- **Breakthrough candidate:** H1 + H2 + H4 + H5 + H6 all **supported** (with H3 reported).
- **Strong result, not breakthrough:** Exactly one of H1 or H2 **supported** (with H4 + H5 + H6 supported).
- **Negative result:** Neither H1 nor H2 **supported** (publish winning control as headline).
- **Inconclusive / Protocol fail:** Any hard protocol gate violated or H5/H6 failed.

---

## 6. Hard Protocol Gates & Crash Rule

1. **Provable freeze:** This file and `configs/protocol.json` are committed and tagged `phase0-prereg-v1.0` before any training, validation, or sealed generation. Any pre-opening change requires a versioned amendment file (`PREREGISTRATION_AMENDMENT_v1.x.md`) committed and tagged **before** sealed data opens.
2. **Sealed test opened once:** Sealed synthetic seeds and real test splits are generated/unlocked only in Phase 4 after writing `results/sealed/SEALED_MANIFEST.json` with SHA-256 checksums. No post-opening retuning or cherry-picking is allowed.
3. **Ceiling-validity gate:** On validation and sealed runs, `ceiling_full_info` and `ceiling_hindsight` must beat or tie every non-ceiling control on each regime (within floating rounding). Any violation halts retention interpretation until investigated.
4. **Opportunity-ceiling gate:** On validation (Phase 2), compute `acc(ceiling_hindsight) − acc(best_control)` per regime. Verify the opportunity ceiling can reach ≥ 2.0 pp on primary regimes before spending a sealed run.
5. **Single registry:** All reported tables, README numbers, and verdict claims derive from `results/registry.json`, validated mechanically against sealed per-case records.
6. **Selection on validation only:** Sealed data never informs hyperparameters, thresholds, script hypotheses, or feature bins.
7. **Crash-rerun rule:** If a sealed worker crashes due to an OS/runtime error (not a metric outcome), log the traceback in `NEGATIVE_LEDGER.md` and rerun the exact identical frozen code and manifest for that interrupted batch only.
