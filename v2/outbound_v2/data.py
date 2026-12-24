"""v2 real-data loaders: UCI Bank Marketing (chronological) and Wine Quality (white -> red).

Hard test-isolation guard: include_test=False prevents reading sealed test rows
during validation. Discretizer bin edges and category maps are fitted strictly on TRAIN.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

V2_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = V2_ROOT / "configs" / "datasets_manifest_v2.json"
RAW_DIR = V2_ROOT / "data" / "raw"

BANK_KEEP = [
    "age", "job", "marital", "education", "default", "balance",
    "housing", "loan", "contact", "campaign", "pdays", "previous", "poutcome",
]
BANK_NUM = {"age", "balance", "campaign", "pdays", "previous"}

WINE_COLS = [
    "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
    "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
    "pH", "sulphates", "alcohol",
]

SHOP_COLS = [
    "Administrative", "Administrative_Duration", "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration", "BounceRates", "ExitRates",
    "PageValues", "SpecialDay", "OperatingSystems", "Browser", "Region",
    "TrafficType", "VisitorType", "Weekend",
]
SHOP_NUM = set(SHOP_COLS[:10])


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for ch in iter(lambda: f.read(65536), b""):
            h.update(ch)
    return h.hexdigest()


@dataclass
class DiscretizedDatasetV2:
    name: str
    feature_names: List[str]
    n_bins_per_feature: List[int]
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: Optional[np.ndarray]
    y_test: Optional[np.ndarray]
    train_mi: np.ndarray
    bin_meta_raw: bytes


def _fit_discretizer(raw_train: List[List[str]], feature_names: List[str], num_set: set, max_bins: int = 4) -> Tuple[List[dict], List[int], bytes]:
    specs: List[dict] = []
    n_bins: List[int] = []
    raw_bytes = bytearray()
    for j, fname in enumerate(feature_names):
        col = [r[j].strip() for r in raw_train]
        if fname in num_set:
            vals = np.array([float(v) for v in col if v not in ("", "?", "NA", "unknown")], dtype=np.float64)
            # Handle sparse / sentinel columns (e.g. pdays=-1, previous=0)
            if len(vals) == 0:
                edges = [0.0]
            else:
                mode_val = float(np.median(vals))
                if float(np.mean(vals == -1.0)) > 0.50:
                    pos = vals[vals > -1.0]
                    edges = [-0.5, float(np.median(pos))] if len(pos) > 0 else [-0.5]
                elif float(np.mean(vals == 0.0)) > 0.50:
                    pos = vals[vals > 0.0]
                    edges = [0.0, float(np.median(pos))] if len(pos) > 0 else [0.0]
                else:
                    qs = np.linspace(0.0, 1.0, max_bins + 1)[1:-1]
                    edges = sorted(set(float(np.quantile(vals, q)) for q in qs))
                    if not edges:
                        edges = [mode_val]
            specs.append({"type": "num", "edges": edges})
            n_bins.append(max(2, len(edges) + 1))
            raw_bytes.append(len(edges))
            raw_bytes.extend(np.asarray(edges, dtype=np.float32).tobytes())
        else:
            counts: Dict[str, int] = {}
            for v in col:
                if v not in ("", "?", "NA", "unknown"):
                    counts[v] = counts.get(v, 0) + 1
            top = [k for k, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[: max_bins - 1]]
            cmap = {c: i for i, c in enumerate(top)}
            has_other = len(counts) > len(top)
            other_idx = len(top) if has_other else max(0, len(top) - 1)
            k = len(top) + (1 if has_other else 0)
            specs.append({"type": "cat", "map": cmap, "other": other_idx})
            n_bins.append(max(2, k))
            raw_bytes.append(len(top))
            for c in top:
                raw_bytes.extend(hashlib.blake2b(c.encode("utf-8"), digest_size=2).digest())
    return specs, n_bins, bytes(raw_bytes)


def _transform(rows: List[List[str]], specs: List[dict]) -> np.ndarray:
    X = np.full((len(rows), len(specs)), -1, dtype=np.int8)
    for i, r in enumerate(rows):
        for j, sp in enumerate(specs):
            v = r[j].strip()
            if v in ("", "?", "NA", "unknown"):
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


def _mutual_info(X: np.ndarray, y: np.ndarray, n_bins: List[int]) -> np.ndarray:
    mi = np.zeros(X.shape[1], dtype=np.float64)
    p1 = float(np.clip(np.mean(y == 1), 1e-12, 1.0 - 1e-12))
    h_y = -(p1 * np.log2(p1) + (1.0 - p1) * np.log2(1.0 - p1))
    for j in range(X.shape[1]):
        v = X[:, j] >= 0
        if not np.any(v):
            continue
        xv, yv = X[v, j], y[v]
        nv = len(xv)
        hc = 0.0
        for b in range(n_bins[j]):
            m = xv == b
            nb = int(np.sum(m))
            if nb == 0:
                continue
            pb1 = float(np.clip(np.mean(yv[m] == 1), 1e-12, 1.0 - 1e-12))
            hc += (nb / nv) * (-(pb1 * np.log2(pb1) + (1.0 - pb1) * np.log2(1.0 - pb1)))
        mi[j] = max(0.0, h_y - hc) * (nv / len(y))
    return mi


def load_bank_marketing(include_test: bool = False) -> DiscretizedDatasetV2:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    arch = manifest["datasets"]["bank_marketing"]["archive"]
    zp = RAW_DIR / arch["filename"]
    if _sha256(zp) != arch["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch on {zp}")
    with zipfile.ZipFile(zp) as z:
        inner = z.read("bank.zip")
    with zipfile.ZipFile(io.BytesIO(inner)) as z2:
        with z2.open("bank-full.csv") as f:
            txt = io.TextIOWrapper(f, encoding="utf-8")
            reader = csv.DictReader(txt, delimiter=";")
            rows: List[List[str]] = []
            labels: List[int] = []
            for r in reader:
                rows.append([r[c].strip() for c in BANK_KEEP])
                labels.append(1 if r["y"].strip() == "yes" else 0)
    y_all = np.array(labels, dtype=np.int8)
    n = len(rows)
    i1 = int(0.60 * n)
    i2 = int(0.80 * n)
    tr_rows, va_rows, te_rows = rows[:i1], rows[i1:i2], rows[i2:]
    y_tr, y_va, y_te = y_all[:i1], y_all[i1:i2], y_all[i2:]
    specs, n_bins, bin_raw = _fit_discretizer(tr_rows, BANK_KEEP, BANK_NUM, max_bins=4)
    X_tr = _transform(tr_rows, specs)
    X_va = _transform(va_rows, specs)
    mi = _mutual_info(X_tr, y_tr, n_bins)
    X_te = _transform(te_rows, specs) if include_test else None
    y_te_out = y_te if include_test else None
    return DiscretizedDatasetV2(
        name="bank_marketing", feature_names=list(BANK_KEEP), n_bins_per_feature=n_bins,
        X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va, X_test=X_te, y_test=y_te_out,
        train_mi=mi, bin_meta_raw=bin_raw,
    )


def load_wine_quality(include_test: bool = False, split_seed: int = 42) -> DiscretizedDatasetV2:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    arch = manifest["datasets"]["wine_quality"]["archive"]
    zp = RAW_DIR / arch["filename"]
    if _sha256(zp) != arch["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch on {zp}")

    def read_csv_in_zip(z: zipfile.ZipFile, name: str) -> Tuple[List[List[str]], np.ndarray]:
        with z.open(name) as f:
            txt = io.TextIOWrapper(f, encoding="utf-8")
            reader = csv.DictReader(txt, delimiter=";")
            rows, ys = [], []
            for r in reader:
                rows.append([r[c].strip() for c in WINE_COLS])
                ys.append(1 if float(r["quality"]) >= 6.0 else 0)
            return rows, np.array(ys, dtype=np.int8)

    with zipfile.ZipFile(zp) as z:
        w_rows, w_y = read_csv_in_zip(z, "winequality-white.csv")
        r_rows, r_y = read_csv_in_zip(z, "winequality-red.csv") if include_test else ([], None)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=split_seed)
    tr_idx, va_idx = next(sss.split(np.zeros(len(w_y)), w_y))
    tr_rows = [w_rows[i] for i in tr_idx]
    va_rows = [w_rows[i] for i in va_idx]
    y_tr, y_va = w_y[tr_idx], w_y[va_idx]
    specs, n_bins, bin_raw = _fit_discretizer(tr_rows, WINE_COLS, set(WINE_COLS), max_bins=4)
    X_tr = _transform(tr_rows, specs)
    X_va = _transform(va_rows, specs)
    mi = _mutual_info(X_tr, y_tr, n_bins)
    X_te = _transform(r_rows, specs) if include_test else None
    y_te_out = r_y if include_test else None
    return DiscretizedDatasetV2(
        name="wine_quality", feature_names=list(WINE_COLS), n_bins_per_feature=n_bins,
        X_train=X_tr, y_train=y_tr, X_val=X_va, y_val=y_va, X_test=X_te, y_test=y_te_out,
        train_mi=mi, bin_meta_raw=bin_raw,
    )


def load_online_shoppers(include_test: bool = False) -> DiscretizedDatasetV2:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    arch = manifest["datasets"]["online_shoppers"]["archive"]
    zp = RAW_DIR / arch["filename"]
    if _sha256(zp) != arch["sha256"]:
        raise RuntimeError(f"SHA-256 mismatch on {zp}")
    with zipfile.ZipFile(zp) as z:
        with z.open("online_shoppers_intention.csv") as f:
            rows = list(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")))
    tr = [r for r in rows if r["Month"] in ("Feb", "Mar", "May", "June", "Jul")]
    va = [r for r in rows if r["Month"] in ("Aug", "Sep", "Oct")]
    te = [r for r in rows if r["Month"] in ("Nov", "Dec")] if include_test else []

    tr_x = [[r[c].strip() for c in SHOP_COLS] for r in tr]
    tr_y = np.array([1 if r["Revenue"].strip() == "TRUE" else 0 for r in tr], dtype=np.int8)
    va_x = [[r[c].strip() for c in SHOP_COLS] for r in va]
    va_y = np.array([1 if r["Revenue"].strip() == "TRUE" else 0 for r in va], dtype=np.int8)

    specs, n_bins, bin_raw = _fit_discretizer(tr_x, SHOP_COLS, SHOP_NUM, max_bins=4)
    X_tr = _transform(tr_x, specs)
    X_va = _transform(va_x, specs)
    mi = _mutual_info(X_tr, tr_y, n_bins)

    if include_test:
        te_x = [[r[c].strip() for c in SHOP_COLS] for r in te]
        X_te = _transform(te_x, specs)
        y_te = np.array([1 if r["Revenue"].strip() == "TRUE" else 0 for r in te], dtype=np.int8)
    else:
        X_te = y_te = None

    return DiscretizedDatasetV2(
        name="online_shoppers", feature_names=list(SHOP_COLS), n_bins_per_feature=n_bins,
        X_train=X_tr, y_train=tr_y, X_val=X_va, y_val=va_y, X_test=X_te, y_test=y_te,
        train_mi=mi, bin_meta_raw=bin_raw,
    )


@dataclass(frozen=True)
class V2Script:
    name: str
    budget: int
    costs: Tuple[int, ...]
    missing_prob: Tuple[float, ...]
    draft_prob: Tuple[float, ...]
    corrupt_prob_when_draft: float


def build_v2_script(ds: DiscretizedDatasetV2, regime: str, budget: int) -> V2Script:
    f = len(ds.feature_names)
    order = list(np.argsort(-ds.train_mi))
    top2, top3, top4 = set(order[:2]), set(order[:3]), set(order[:4])
    if regime == "C_nominal":
        return V2Script(regime, budget, tuple(1 for _ in range(f)), tuple(0.0 for _ in range(f)), tuple(0.0 for _ in range(f)), 0.0)
    if regime == "C_cost_skewed":
        return V2Script(regime, budget, tuple(2 if j in top3 else 1 for j in range(f)), tuple(0.0 for _ in range(f)), tuple(0.0 for _ in range(f)), 0.0)
    if regime == "C_missing_high":
        return V2Script(regime, budget, tuple(1 for _ in range(f)), tuple(0.60 if j in top2 else (0.35 if j in top4 else 0.15) for j in range(f)), tuple(0.0 for _ in range(f)), 0.0)
    if regime == "C_untrusted_noisy":
        return V2Script(regime, budget, tuple(1 for _ in range(f)), tuple(0.0 for _ in range(f)), tuple(0.75 if j in top3 else 0.15 for j in range(f)), 0.85)
    if regime == "C_untrusted_reliable":
        return V2Script(regime, budget, tuple(1 for _ in range(f)), tuple(0.0 for _ in range(f)), tuple(0.75 if j in top3 else 0.15 for j in range(f)), 0.0)
    if regime == "C_compound_shift":
        return V2Script(regime, budget, tuple(2 if j in top3 else 1 for j in range(f)), tuple(0.50 if j in top2 else 0.10 for j in range(f)), tuple(0.70 if j in top4 else 0.15 for j in range(f)), 0.85)
    raise ValueError(f"Unknown v2 regime: {regime}")


class V2Stream:
    """Pre-realized paired shift tensors so every arm sees identical observations."""

    def __init__(self, X: np.ndarray, y: np.ndarray, n_bins: List[int], script: V2Script, seed: int) -> None:
        self.X_true = X
        self.y_true = y
        self.n_bins = n_bins
        self.script = script
        self.n_rows, self.n_feats = X.shape
        rng = np.random.default_rng(seed)

        obs_val = X.copy().astype(np.int8)
        obs_trust = np.ones_like(obs_val, dtype=np.int8)
        u_miss = rng.random((self.n_rows, self.n_feats))
        u_draft = rng.random((self.n_rows, self.n_feats))
        u_corr = rng.random((self.n_rows, self.n_feats))
        u_shift = rng.integers(1, 4, size=(self.n_rows, self.n_feats), dtype=np.int8)

        for j in range(self.n_feats):
            k = max(2, n_bins[j])
            mm = (u_miss[:, j] < script.missing_prob[j]) | (obs_val[:, j] < 0)
            obs_val[mm, j] = -1
            dm = (~mm) & (u_draft[:, j] < script.draft_prob[j])
            obs_trust[dm, j] = 0
            cm = dm & (u_corr[:, j] < script.corrupt_prob_when_draft)
            obs_val[cm, j] = (obs_val[cm, j] + (1 + (u_shift[cm, j] % (k - 1)))) % k

        self.obs_val = obs_val
        self.obs_trust = obs_trust
        self.costs = np.array(script.costs, dtype=np.int8)
