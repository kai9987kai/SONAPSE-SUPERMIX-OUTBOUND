# Negative Results & Anomaly Ledger — SONAPSE-SUPERMIX-OUTBOUND

Every failed check, losing control comparison, protocol amendment, crash rerun, and negative result is preserved here without deletion or softening.

## Log

- **Phase 0 (2026-12-24):** Initialized ledger prior to any training, validation, or sealed runs.
- **Download note (2026-12-24):** Python `requests.get` timed out reading `adult.zip` chunked stream from `archive.ics.uci.edu`; resolved cleanly via `curl.exe -L --retry 3` downloading `adult.data`, `adult.test`, and `heart+disease.zip` with exact SHA-256 verification pinned in `configs/datasets_manifest.json`.
