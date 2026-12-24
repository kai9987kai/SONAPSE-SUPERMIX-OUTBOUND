# Replication Guide (`REPLICATE.md`)

Reproduce the complete sealed benchmark, registry, and zero-dependency verdict verification on CPU in one command (target runtime `< 30 minutes`; no GPU, paid API, or private credentials required).

## Prerequisites

- Python 3.12+ (uses `random.binomialvariate` in the zero-dependency stdlib verifier)
- Packages in `requirements.txt` (`numpy`, `scipy`, `scikit-learn`, `pandas`, `matplotlib`, `requests`) for running the benchmark itself; **zero external packages** for `verifier/verify_verdict.py`.
- `curl` (or `curl.exe` on Windows) for downloading UCI archives on a fresh checkout.

## One-Command Replication

From the repository root:

```bash
python scripts/replicate.py
```

This runs three steps in sequence:
1. `python scripts/download_datasets.py` — fetches UCI Adult (`adult.data`, `adult.test`) and Heart Disease (`heart+disease.zip`) if absent, verifying pinned SHA-256 checksums in `configs/datasets_manifest.json`.
2. `python scripts/phase4_seal_and_run.py --replicate` — executes all 18 arms across Family A, Family B (12 changed scripts, 8 sealed seeds × 1,000 jobs), Family C Adult (`adult.test`, 16,281 rows, budgets `{1, 2, 3, 4, 6}`), and Family C Heart Disease (`Hungarian + Switzerland`, 417 rows), writing `results/sealed/per_case_records.csv.gz`, `results/sealed/SEALED_MANIFEST.json`, and `results/registry.json`.
3. `python verifier/verify_verdict.py` — zero-dependency Python stdlib verifier that checks every SHA-256 hash in `SEALED_MANIFEST.json`, recalculates counts/accuracies/costs/fallback/trigger-reach from `per_case_records.csv.gz`, independently reruns paired bootstrap CIs (`10,000` resamples), and asserts exact agreement with `results/registry.json`.

## Standalone Verification Only (Zero External Dependencies)

If `results/sealed/per_case_records.csv.gz` and `results/registry.json` are already present:

```bash
python verifier/verify_verdict.py
```

Exit code `0` and `"status": "PASS"` confirm exact arithmetic and hash integrity.

## Regenerating Figures and Tables

```bash
python scripts/generate_reports.py
```
