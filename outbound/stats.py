"""Statistical inference: paired bootstrap CIs and hypothesis verdicts."""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np


def paired_bootstrap_ci(
    a_correct: Sequence[int] | np.ndarray,
    b_correct: Sequence[int] | np.ndarray,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261224,
) -> Dict[str, float]:
    """Compute paired bootstrap CI for mean(a_correct - b_correct) in percentage points.

    Uses chunked vectorized multinomial/index resampling for speed and determinism.
    """
    a = np.asarray(a_correct, dtype=np.float64)
    b = np.asarray(b_correct, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected 1D arrays of equal length, got {a.shape} vs {b.shape}")
    n = a.shape[0]
    if n == 0:
        raise ValueError("Cannot bootstrap empty arrays")

    diff = (a - b) * 100.0  # percentage points
    point = float(diff.mean())
    acc_a = float(a.mean() * 100.0)
    acc_b = float(b.mean() * 100.0)

    # Exact difference counts {-1, 0, +1}: sampling multinomial over 3 buckets
    # is mathematically identical to resampling n paired indices and O(n_resamples)!
    n_pos = int(np.sum((a == 1) & (b == 0)))
    n_neg = int(np.sum((a == 0) & (b == 1)))
    n_tie = n - n_pos - n_neg

    if n_pos == 0 and n_neg == 0:
        return {
            "n": float(n),
            "acc_a_pp": acc_a,
            "acc_b_pp": acc_b,
            "diff_pp": point,
            "ci_low_pp": point,
            "ci_high_pp": point,
            "se_pp": 0.0,
            "n_pos": 0.0,
            "n_neg": 0.0,
            "n_tie": float(n_tie),
            "n_resamples": float(n_resamples),
            "excludes_zero": False,
        }

    rng = np.random.default_rng(seed)
    probs = np.array([n_pos / n, n_neg / n, n_tie / n], dtype=np.float64)
    draws = rng.multinomial(n, probs, size=n_resamples)
    boot_diffs = (draws[:, 0] - draws[:, 1]) / n * 100.0
    lo = float(np.quantile(boot_diffs, alpha / 2.0))
    hi = float(np.quantile(boot_diffs, 1.0 - alpha / 2.0))
    se = float(np.std(boot_diffs, ddof=1))
    excludes_zero = bool((lo > 0.0) or (hi < 0.0))
    return {
        "n": float(n),
        "acc_a_pp": acc_a,
        "acc_b_pp": acc_b,
        "diff_pp": point,
        "ci_low_pp": lo,
        "ci_high_pp": hi,
        "se_pp": se,
        "n_pos": float(n_pos),
        "n_neg": float(n_neg),
        "n_tie": float(n_tie),
        "n_resamples": float(n_resamples),
        "excludes_zero": excludes_zero,
    }


def stratified_seed_paired_bootstrap(
    a_by_seed: Sequence[np.ndarray],
    b_by_seed: Sequence[np.ndarray],
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 20261224,
) -> Dict[str, float]:
    """Paired bootstrap across multiple seeds (pools per-case pairs while reporting
    per-seed mean min/max and seed-level consistency).
    """
    if len(a_by_seed) != len(b_by_seed) or len(a_by_seed) == 0:
        raise ValueError("Need non-empty matching seed lists")
    seed_diffs = [
        float((np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)).mean() * 100.0)
        for a, b in zip(a_by_seed, b_by_seed)
    ]
    a_all = np.concatenate([np.asarray(x, dtype=np.int8) for x in a_by_seed])
    b_all = np.concatenate([np.asarray(x, dtype=np.int8) for x in b_by_seed])
    res = paired_bootstrap_ci(a_all, b_all, n_resamples=n_resamples, alpha=alpha, seed=seed)
    res["n_seeds"] = float(len(a_by_seed))
    res["seed_diff_min_pp"] = float(min(seed_diffs))
    res["seed_diff_max_pp"] = float(max(seed_diffs))
    res["seed_wins"] = float(sum(1 for d in seed_diffs if d > 0.0))
    return res
