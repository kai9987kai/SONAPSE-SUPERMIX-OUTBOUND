"""Family C: real non-synthetic active feature acquisition (UCI Adult + Heart Disease).

Hard test-isolation guard:
  load_adult(include_test=False) and load_heart_disease(include_test=False)
  refuse to read sealed test files during Phases 1-3.
Discretization bin edges and category vocabularies are fitted strictly on TRAIN.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "configs" / "datasets_manifest.json"
RAW_DIR = ROOT / "data" / "raw"

ADULT_ALL_COLS = [
    "age", "workclass", "fnlwgt", "education", "education_num", "marital_status",
    "occupation", "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country", "income",
]
ADULT_KEEP_COLS = [
    "age", "workclass", "education_num", "marital_status", "occupation",
    "relationship", "race", "sex", "capital_gain", "capital_loss",
    "hours_per_week", "native_country",
]
ADULT_NUMERIC = {"age", "education_num", "capital_gain", "capital_loss", "hours_per_week"}

HEART_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]
HEART_NUMERIC = {"age", "trestbps", "chol", "thalach", "oldpeak"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


def _verify_file(path: Path, expected_sha: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Missing raw dataset file {path}; run scripts/download_datasets.py")
    actual = _sha256(path)
    if actual != expected_sha:
        raise RuntimeError(f"SHA-256 mismatch on {path}: {actual} != {expected_sha}")


@dataclass
class DiscretizedDataset:
    """Real tabular dataset discretized strictly on train to compact bins (0..K-1, -1=missing)."""

    name: str
    feature_names: List[str]
    n_bins_per_feature: List[int]
    X_train: np.ndarray        # int8, shape (N_tr, F)
    y_train: np.ndarray        # int8, shape (N_tr,)
    X_val: np.ndarray          # int8, shape (N_va, F)
    y_val: np.ndarray          # int8, shape (N_va,)
    X_test: Optional[np.ndarray]  # None unless include_test=True
    y_test: Optional[np.ndarray]
    train_mi: np.ndarray       # float64, shape (F,)
    bin_meta_bytes: int        # exact bytes needed to store bin edges / category maps
    bin_meta_raw: bytes        # compact serialized bin-edge / threshold metadata


def _fit_discretizer(
    raw_train: List[List[str]],
    feature_names: List[str],
    numeric_set: set,
    max_bins: int = 4,
) -> Tuple[List[dict], List[int], bytes]:
    specs: List[dict] = []
    n_bins: List[int] = []
    raw_bytes = bytearray()

    for j, fname in enumerate(feature_names):
        col = [r[j].strip() for r in raw_train]
        if fname in numeric_set:
            vals = np.array([float(v) for v in col if v not in ("", "?", "NA")], dtype=np.float64)
            # Check if sparse (e.g. capital_gain/capital_loss mostly zero)
            frac_zero = float(np.mean(vals == 0.0)) if len(vals) > 0 else 0.0
            if frac_zero > 0.70:
                nz = vals[vals > 0.0]
                if len(nz) > 0:
                    med = float(np.median(nz))
                    edges = [0.0, med]
                else:
                    edges = [0.0]
            else:
                qs = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
                edges = sorted(set(float(np.quantile(vals, q)) for q in qs))
            specs.append({"type": "num", "edges": edges})
            k = len(edges) + 1
            n_bins.append(k)
            # Pack float32 edges honestly (4 bytes per threshold + 1 header byte)
            raw_bytes.append(len(edges))
            raw_bytes.extend(np.asarray(edges, dtype=np.float32).tobytes())
        else:
            counts: Dict[str, int] = {}
            for v in col:
                if v not in ("", "?", "NA"):
                    counts[v] = counts.get(v, 0) + 1
            # Keep top max_bins-1 categories + 1 "other" bucket
            top = [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: max_bins - 1]]
            cat_map = {c: i for i, c in enumerate(top)}
            other_idx = len(top) if len(counts) > len(top) else max(0, len(top) - 1)
            k = len(top) + (1 if len(counts) > len(top) else 0)
            specs.append({"type": "cat", "map": cat_map, "other": other_idx, "k": k})
            n_bins.append(max(2, k))
            # Count compact 1-byte category hash IDs (honest representation)
            raw_bytes.append(len(top))
            for _c in top:
                raw_bytes.extend(hashlib.blake2b(_c.encode("utf-8"), digest_size=2).digest())
    return specs, n_bins, bytes(raw_bytes)


def _transform_rows(rows: List[List[str]], specs: List[dict]) -> np.ndarray:
    n = len(rows)
    f = len(specs)
    X = np.full((n, f), -1, dtype=np.int8)
    for i, r in enumerate(rows):
        for j, sp in enumerate(specs):
            v = r[j].strip()
            if v in ("", "?", "NA"):
                X[i, j] = -1
                continue
            if sp["type"] == "num":
                fv = float(v)
                b = 0
                for e in sp["edges"]:
                    if fv > e:
                        b += 1
                X[i, j] = b
            else:
                X[i, j] = sp["map"].get(v, sp["other"])
    return X


def _mutual_info_binary(X: np.ndarray, y: np.ndarray, n_bins: List[int]) -> np.ndarray:
    f = X.shape[1]
    mi = np.zeros(f, dtype=np.float64)
    p_y = np.array([np.mean(y == 0), np.mean(y == 1)], dtype=np.float64)
    p_y = np.clip(p_y, 1e-12, 1.0)
    h_y = float(-np.sum(p_y * np.log2(p_y)))
    for j in range(f):
        valid = X[:, j] >= 0
        if not np.any(valid):
            continue
        xv = X[valid, j]
        yv = y[valid]
        h_cond = 0.0
        n_v = len(xv)
        for b in range(n_bins[j]):
            m = xv == b
            nb = int(np.sum(m))
            if nb == 0:
                continue
            p1 = float(np.mean(yv[m] == 1))
            p0 = 1.0 - p1
            hb = 0.0
            if p0 > 1e-12:
                hb -= p0 * np.log2(p0)
            if p1 > 1e-12:
                hb -= p1 * np.log2(p1)
            h_cond += (nb / n_v) * hb
        mi[j] = max(0.0, h_y - h_cond) * (n_v / len(y))
    return mi


def _parse_adult_file(path: Path, skip_first: bool = False) -> Tuple[List[List[str]], np.ndarray]:
    keep_idx = [ADULT_ALL_COLS.index(c) for c in ADULT_KEEP_COLS]
    rows: List[List[str]] = []
    labels: List[int] = []
    with path.open("r", encoding="utf-8") as f:
        if skip_first:
            next(f)
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 15:
                continue
            lab = parts[14].rstrip(".")
            if lab not in ("<=50K", ">50K"):
                continue
            rows.append([parts[i] for i in keep_idx])
            labels.append(1 if lab == ">50K" else 0)
    return rows, np.array(labels, dtype=np.int8)


def load_adult(include_test: bool = False, split_seed: int = 42) -> DiscretizedDataset:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    meta = manifest["datasets"]["adult"]["files"]
    p_train = RAW_DIR / "adult.data"
    _verify_file(p_train, meta["adult.data"]["sha256"])

    all_rows, all_y = _parse_adult_file(p_train, skip_first=False)
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=split_seed)
    tr_idx, va_idx = next(sss.split(np.zeros(len(all_y)), all_y))
    tr_rows = [all_rows[i] for i in tr_idx]
    va_rows = [all_rows[i] for i in va_idx]
    y_tr = all_y[tr_idx]
    y_va = all_y[va_idx]

    specs, n_bins, bin_raw = _fit_discretizer(tr_rows, ADULT_KEEP_COLS, ADULT_NUMERIC, max_bins=4)
    X_tr = _transform_rows(tr_rows, specs)
    X_va = _transform_rows(va_rows, specs)
    mi = _mutual_info_binary(X_tr, y_tr, n_bins)

    X_te = y_te = None
    if include_test:
        p_test = RAW_DIR / "adult.test"
        _verify_file(p_test, meta["adult.test"]["sha256"])
        te_rows, y_te = _parse_adult_file(p_test, skip_first=True)
        X_te = _transform_rows(te_rows, specs)

    return DiscretizedDataset(
        name="adult",
        feature_names=list(ADULT_KEEP_COLS),
        n_bins_per_feature=n_bins,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        train_mi=mi,
        bin_meta_bytes=len(bin_raw),
        bin_meta_raw=bin_raw,
    )


def _parse_heart_file(path: Path) -> Tuple[List[List[str]], np.ndarray]:
    rows: List[List[str]] = []
    labels: List[int] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 14:
                continue
            # Also handle -9 sentinel missing values found in some UCI hospital files
            clean = [("?" if p in ("-9", "-9.0", "?") else p) for p in parts[:13]]
            y_raw = float(parts[13])
            rows.append(clean)
            labels.append(1 if y_raw > 0 else 0)
    return rows, np.array(labels, dtype=np.int8)


def load_heart_disease(include_test: bool = False) -> DiscretizedDataset:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    meta = manifest["datasets"]["heart_disease"]["extracted_files"]
    hd_dir = RAW_DIR / "heart_disease"

    p_tr = hd_dir / "processed.cleveland.data"
    p_va = hd_dir / "processed.va.data"
    _verify_file(p_tr, meta["processed.cleveland.data"]["sha256"])
    _verify_file(p_va, meta["processed.va.data"]["sha256"])

    tr_rows, y_tr = _parse_heart_file(p_tr)
    va_rows, y_va = _parse_heart_file(p_va)
    specs, n_bins, bin_raw = _fit_discretizer(tr_rows, HEART_COLS, HEART_NUMERIC, max_bins=3)
    X_tr = _transform_rows(tr_rows, specs)
    X_va = _transform_rows(va_rows, specs)
    mi = _mutual_info_binary(X_tr, y_tr, n_bins)

    X_te = y_te = None
    if include_test:
        p_hu = hd_dir / "processed.hungarian.data"
        p_sw = hd_dir / "processed.switzerland.data"
        _verify_file(p_hu, meta["processed.hungarian.data"]["sha256"])
        _verify_file(p_sw, meta["processed.switzerland.data"]["sha256"])
        hu_rows, y_hu = _parse_heart_file(p_hu)
        sw_rows, y_sw = _parse_heart_file(p_sw)
        X_te = _transform_rows(hu_rows + sw_rows, specs)
        y_te = np.concatenate([y_hu, y_sw])

    return DiscretizedDataset(
        name="heart_disease",
        feature_names=list(HEART_COLS),
        n_bins_per_feature=n_bins,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=y_te,
        train_mi=mi,
        bin_meta_bytes=len(bin_raw),
        bin_meta_raw=bin_raw,
    )


@dataclass(frozen=True)
class RealObs:
    feat: int
    val: int          # 0..K-1 or -1 (missing/erasure)
    trust: int        # 1 = EVIDENCE, 0 = DRAFT/UNTRUSTED
    cost_charged: int


@dataclass(frozen=True)
class RealAFAScript:
    name: str
    budget: int
    costs: Tuple[int, ...]
    missing_prob: Tuple[float, ...]
    draft_prob: Tuple[float, ...]
    corrupt_prob_when_draft: float


def build_real_scripts(ds: DiscretizedDataset, regime: str, budget: int) -> RealAFAScript:
    """Build questioning-process shift script using ONLY train MI ranking."""
    f = len(ds.feature_names)
    order = list(np.argsort(-ds.train_mi))
    top2 = set(order[:2])
    top3 = set(order[:3])
    top4 = set(order[:4])

    if regime == "C_nominal":
        return RealAFAScript(
            name=regime, budget=budget,
            costs=tuple(1 for _ in range(f)),
            missing_prob=tuple(0.0 for _ in range(f)),
            draft_prob=tuple(0.0 for _ in range(f)),
            corrupt_prob_when_draft=0.0,
        )
    if regime == "C_cost_skewed":
        costs = tuple((2 if j in top3 else 1) for j in range(f))
        return RealAFAScript(
            name=regime, budget=budget, costs=costs,
            missing_prob=tuple(0.0 for _ in range(f)),
            draft_prob=tuple(0.0 for _ in range(f)),
            corrupt_prob_when_draft=0.0,
        )
    if regime == "C_missing_high":
        mp = tuple((0.60 if j in top2 else (0.35 if j in top4 else 0.15)) for j in range(f))
        return RealAFAScript(
            name=regime, budget=budget,
            costs=tuple(1 for _ in range(f)),
            missing_prob=mp,
            draft_prob=tuple(0.0 for _ in range(f)),
            corrupt_prob_when_draft=0.0,
        )
    if regime == "C_untrusted_noisy":
        # Top-3 features frequently arrive as corrupted DRAFT answers; backups stay reliable
        dp = tuple((0.75 if j in top3 else 0.15) for j in range(f))
        return RealAFAScript(
            name=regime, budget=budget,
            costs=tuple(1 for _ in range(f)),
            missing_prob=tuple(0.0 for _ in range(f)),
            draft_prob=dp,
            corrupt_prob_when_draft=0.85,
        )
    if regime == "C_compound_shift":
        costs = tuple((2 if j in top3 else 1) for j in range(f))
        mp = tuple((0.50 if j in top2 else 0.10) for j in range(f))
        dp = tuple((0.70 if j in top4 else 0.15) for j in range(f))
        return RealAFAScript(
            name=regime, budget=budget,
            costs=costs, missing_prob=mp, draft_prob=dp,
            corrupt_prob_when_draft=0.85,
        )
    raise ValueError(f"Unknown Family C regime: {regime}")


class RealAFAStream:
    """Pre-realized stochastic shift tensors for ultra-fast paired arm evaluation.

    All arms see identical missingness, draft tags, and corrupted values for every
    (row, feature) pair under a given seed!
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_bins: List[int],
        script: RealAFAScript,
        seed: int,
    ) -> None:
        self.X_true = X
        self.y_true = y
        self.n_bins = n_bins
        self.script = script
        self.n_rows, self.n_feats = X.shape
        rng = np.random.default_rng(seed)

        # Realize observable (val, trust) per cell once so all arms are strictly paired
        obs_val = X.copy().astype(np.int8)
        obs_trust = np.ones_like(obs_val, dtype=np.int8)

        u_miss = rng.random((self.n_rows, self.n_feats))
        u_draft = rng.random((self.n_rows, self.n_feats))
        u_corr = rng.random((self.n_rows, self.n_feats))
        u_shift = rng.integers(1, 4, size=(self.n_rows, self.n_feats), dtype=np.int8)

        for j in range(self.n_feats):
            k = max(2, n_bins[j])
            miss_m = (u_miss[:, j] < script.missing_prob[j]) | (obs_val[:, j] < 0)
            obs_val[miss_m, j] = -1

            draft_m = (~miss_m) & (u_draft[:, j] < script.draft_prob[j])
            obs_trust[draft_m, j] = 0
            corr_m = draft_m & (u_corr[:, j] < script.corrupt_prob_when_draft)
            # Adversarial deterministic bin corruption (shifts away from true bin without reading y)
            obs_val[corr_m, j] = (obs_val[corr_m, j] + (1 + (u_shift[corr_m, j] % (k - 1)))) % k

        self.obs_val = obs_val
        self.obs_trust = obs_trust
        self.costs = np.array(script.costs, dtype=np.int8)
