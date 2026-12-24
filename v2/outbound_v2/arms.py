"""v2 Arms: Dropout-LR core shared across fair controls + OUTBOUND v2 + shuffled + ablations + ceilings.

All byte-capped arms include bin_meta_raw + quantized weights + tables + mutable state <= 1,024 B.
"""

from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression

from outbound.arms.base import EpisodeOutcome, PlanningMetrics
from v2.outbound_v2.data import DiscretizedDatasetV2, V2Stream


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _bin_h(p: float) -> float:
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


def _entropy(v: np.ndarray) -> float:
    p = np.clip(v, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))


def _norm(v: np.ndarray) -> np.ndarray:
    s = float(np.sum(v))
    return (v / s) if s > 1e-30 else np.full_like(v, 1.0 / len(v))


def _derange(rng: np.random.Generator, n: int) -> List[int]:
    if n <= 1:
        return list(range(n))
    for _ in range(100):
        p = [int(x) for x in rng.permutation(n)]
        if all(p[i] != i for i in range(n)):
            return p
    return [(i + 1) % n for i in range(n)]


@dataclass
class CoreModelsV2:
    """Shared train-fitted quantized dropout-LR + NB conditionals."""

    offsets: List[int]
    tot_bins: int
    w_q: np.ndarray            # int8 quantized dropout-LR weights
    lr_b: float
    lr_sc: float
    lr_full_coef: np.ndarray   # unquantized full-info dropout-LR (ceiling_full_info only)
    lr_full_b: float
    llr_q: np.ndarray          # int8 NB LLR (for v1 greedy_ig baseline only)
    nb_prior: float
    nb_sc: float
    pb1_q: np.ndarray          # uint8 P(x_j=b|y=1)
    pb0_q: np.ndarray          # uint8 P(x_j=b|y=0)
    pmarg_q: np.ndarray        # uint8 P(x_j=b)
    feat_impact: np.ndarray    # expected |w - mean(w)| per feature (byte_matched_conv)
    fit_time_s: float


def fit_core_models(ds: DiscretizedDatasetV2, shuffled_labels: bool = False, seed: int = 42) -> CoreModelsV2:
    t0 = time.perf_counter()
    y_tr = np.random.default_rng(seed + 999).permutation(ds.y_train) if shuffled_labels else ds.y_train
    n, f = ds.X_train.shape
    offsets: List[int] = []
    tot = 0
    for k in ds.n_bins_per_feature:
        offsets.append(tot)
        tot += k

    X_oh = np.zeros((n, tot), dtype=np.float64)
    for j, k in enumerate(ds.n_bins_per_feature):
        v = ds.X_train[:, j] >= 0
        X_oh[np.where(v)[0], offsets[j] + ds.X_train[v, j]] = 1.0

    rng = np.random.default_rng(seed)
    aug_X = [X_oh]
    aug_y = [y_tr]
    for p_keep in (0.20, 0.30, 0.45):
        mask = rng.random((n, f)) < p_keep
        M = np.zeros_like(X_oh)
        for j, k in enumerate(ds.n_bins_per_feature):
            M[:, offsets[j]:offsets[j] + k] = X_oh[:, offsets[j]:offsets[j] + k] * mask[:, j:j + 1]
        aug_X.append(M)
        aug_y.append(y_tr)

    clf_full = LogisticRegression(C=0.5, max_iter=500).fit(X_oh, y_tr)
    clf = LogisticRegression(C=0.5, max_iter=500).fit(np.vstack(aug_X), np.concatenate(aug_y))
    w = clf.coef_[0]
    b = float(clf.intercept_[0])
    mx = float(np.max(np.abs(w)))
    sc = mx / 127.0 if mx > 1e-12 else 1.0
    w_q = np.clip(np.round(w / sc), -127, 127).astype(np.int8)

    # NB conditionals & LLR strictly on train (for VOI marginals and v1 greedy_ig baseline)
    p1 = float(np.clip(np.mean(y_tr == 1), 1e-6, 1.0 - 1e-6))
    nb_prior = math.log(p1 / (1.0 - p1))
    pb1 = np.zeros(tot, dtype=np.float64)
    pb0 = np.zeros(tot, dtype=np.float64)
    pmarg = np.zeros(tot, dtype=np.float64)
    llr = np.zeros(tot, dtype=np.float64)
    for j, k in enumerate(ds.n_bins_per_feature):
        off = offsets[j]
        v1 = ds.X_train[y_tr == 1, j]; v1 = v1[v1 >= 0]
        v0 = ds.X_train[y_tr == 0, j]; v0 = v0[v0 >= 0]
        for bi in range(k):
            c1 = int(np.sum(v1 == bi))
            c0 = int(np.sum(v0 == bi))
            q1 = (c1 + 1.0) / (len(v1) + k)
            q0 = (c0 + 1.0) / (len(v0) + k)
            pb1[off + bi] = q1
            pb0[off + bi] = q0
            pmarg[off + bi] = (c1 + c0 + 1.0) / (len(v1) + len(v0) + k)
            llr[off + bi] = math.log(q1 / q0)
    lmx = float(np.max(np.abs(llr)))
    nb_sc = lmx / 127.0 if lmx > 1e-12 else 1.0
    llr_q = np.clip(np.round(llr / nb_sc), -127, 127).astype(np.int8)
    pb1_q = np.clip(np.round(pb1 * 255.0), 1, 254).astype(np.uint8)
    pb0_q = np.clip(np.round(pb0 * 255.0), 1, 254).astype(np.uint8)
    pmarg_q = np.clip(np.round(pmarg * 255.0), 1, 254).astype(np.uint8)

    # Expected |w - mean(w)| per feature for byte_matched_conv impact ordering
    w_dec = w_q.astype(np.float64) * sc
    impact = np.zeros(f, dtype=np.float64)
    for j, k in enumerate(ds.n_bins_per_feature):
        off = offsets[j]
        wj = w_dec[off:off + k]
        pj = pmarg[off:off + k]
        mu = float(np.dot(pj, wj))
        impact[j] = float(np.dot(pj, np.abs(wj - mu)))

    return CoreModelsV2(
        offsets=offsets, tot_bins=tot, w_q=w_q, lr_b=b, lr_sc=sc,
        lr_full_coef=clf_full.coef_[0].copy(), lr_full_b=float(clf_full.intercept_[0]),
        llr_q=llr_q, nb_prior=nb_prior, nb_sc=nb_sc,
        pb1_q=pb1_q, pb0_q=pb0_q, pmarg_q=pmarg_q,
        feat_impact=impact, fit_time_s=time.perf_counter() - t0,
    )


class V2Agent:
    """Unified runner for all 16 v2 arms."""

    def __init__(
        self,
        arm_name: str,
        ds: DiscretizedDatasetV2,
        core: CoreModelsV2,
        lambda_regret: float = 0.25,
        tau_fb: float = 1.25,
        shuffle_seed: int = 999,
    ) -> None:
        self.arm_name = arm_name
        self.ds = ds
        self.core = core
        self.n_feats = len(ds.feature_names)
        self.lambda_regret = float(lambda_regret)
        self.tau_fb = float(tau_fb)
        self.shuffle_seed = int(shuffle_seed)
        self.mi_order = [int(i) for i in np.argsort(-ds.train_mi)]
        self.rng = np.random.default_rng(1)
        self.shuf_rng = np.random.default_rng(shuffle_seed)
        self.plan_metrics = PlanningMetrics(offline_plan_time_s=core.fit_time_s, offline_search_evals=core.tot_bins * 4)

        # Mutable cross-case state (ONLY used by outbound_v2, mapper_recovery, shuffled/ablations)
        self.seen_cnt = np.zeros(self.n_feats, dtype=np.uint8)
        self.miss_cnt = np.zeros(self.n_feats, dtype=np.uint8)
        self.draft_cnt = np.zeros(self.n_feats, dtype=np.uint8)
        self.cost_obs = np.ones(self.n_feats, dtype=np.uint8)
        self.q_draft = np.array([85, 85, 85], dtype=np.uint8)  # reliable, noisy, corrupt
        self.last_fb = 0
        self.stream_steps = 0

        # Active model copies for byte round-trip fidelity
        self.w_q = core.w_q.copy()
        self.lr_b = float(core.lr_b)
        self.lr_sc = float(core.lr_sc)
        self.llr_q = core.llr_q.copy()
        self.nb_prior = float(core.nb_prior)
        self.nb_sc = float(core.nb_sc)
        self.pb1_q = core.pb1_q.copy()
        self.pb0_q = core.pb0_q.copy()
        self.pmarg_q = core.pmarg_q.copy()
        self.feat_impact = core.feat_impact.copy()

    def reset_stream(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.shuf_rng = np.random.default_rng(self.shuffle_seed + seed)
        self.seen_cnt[:] = 0
        self.miss_cnt[:] = 0
        self.draft_cnt[:] = 0
        self.cost_obs[:] = 1
        self.q_draft[:] = [85, 85, 85]
        self.last_fb = 0
        self.stream_steps = 0

    def export_deployed_bytes(self) -> Dict[str, bytes]:
        if self.arm_name in ("ceiling_full_info", "ceiling_hindsight"):
            return {"params": b"\xff", "tables": self.ds.bin_meta_raw, "mutable_state": b"", "per_case_scratch": bytes(self.n_feats)}
        if self.arm_name == "greedy_ig":
            return {
                "params": self.llr_q.tobytes() + struct.pack("<ff", self.nb_prior, self.nb_sc),
                "tables": self.ds.bin_meta_raw + self.pb1_q.tobytes() + self.pb0_q.tobytes(),
                "mutable_state": b"",
                "per_case_scratch": bytes(self.n_feats),
            }
        if self.arm_name == "dropout_lr_conv_impact":
            imp_q = np.clip(np.round(self.feat_impact * 100.0), 0, 255).astype(np.uint8).tobytes()
            return {
                "params": self.w_q.tobytes() + struct.pack("<ff", self.lr_b, self.lr_sc) + imp_q,
                "tables": self.ds.bin_meta_raw,
                "mutable_state": b"",
                "per_case_scratch": bytes(self.n_feats),
            }
        if self.arm_name == "dropout_lr_mapper":
            mi_q = np.clip(np.round(self.ds.train_mi * 1000.0), 0, 255).astype(np.uint8).tobytes()
            return {
                "params": self.w_q.tobytes() + struct.pack("<ff", self.lr_b, self.lr_sc) + mi_q,
                "tables": self.ds.bin_meta_raw,
                "mutable_state": b"",
                "per_case_scratch": bytes(self.n_feats),
            }
        if self.arm_name == "dropout_lr_mapper_recovery":
            mi_q = np.clip(np.round(self.ds.train_mi * 1000.0), 0, 255).astype(np.uint8).tobytes()
            return {
                "params": self.w_q.tobytes() + struct.pack("<ff", self.lr_b, self.lr_sc) + mi_q,
                "tables": self.ds.bin_meta_raw,
                "mutable_state": self.miss_cnt.tobytes() + self.seen_cnt.tobytes() + self.cost_obs.tobytes(),
                "per_case_scratch": bytes(self.n_feats),
            }
        if self.arm_name in ("dropout_lr_local", "dropout_lr_greedy_ig", "dropout_lr_random"):
            return {
                "params": self.w_q.tobytes() + struct.pack("<ff", self.lr_b, self.lr_sc),
                "tables": self.ds.bin_meta_raw + self.pb1_q.tobytes() + self.pb0_q.tobytes(),
                "mutable_state": bytes(8) if self.arm_name == "dropout_lr_random" else b"",
                "per_case_scratch": bytes(self.n_feats),
            }
        # outbound_v2, shuffled_*, abl_*
        return {
            "params": self.w_q.tobytes() + struct.pack("<ffff", self.lr_b, self.lr_sc, self.lambda_regret, self.tau_fb),
            "tables": self.ds.bin_meta_raw + self.pb1_q.tobytes() + self.pb0_q.tobytes() + self.pmarg_q.tobytes(),
            "mutable_state": (
                self.seen_cnt.tobytes() + self.miss_cnt.tobytes() + self.draft_cnt.tobytes()
                + self.cost_obs.tobytes() + self.q_draft.tobytes() + struct.pack("<BH", self.last_fb, min(65535, self.stream_steps))
            ),
            "per_case_scratch": bytes(24),
        }

    def load_deployed_bytes(self, blob: Dict[str, bytes]) -> None:
        if self.arm_name not in ("outbound_v2", "shuffled_posterior", "shuffled_typing", "shuffled_labels", "abl_no_posterior", "abl_no_trust", "abl_no_fallback"):
            return
        tot = self.core.tot_bins
        p = blob["params"]
        self.w_q = np.frombuffer(p[:tot], dtype=np.int8).copy()
        self.lr_b, self.lr_sc, self.lambda_regret, self.tau_fb = struct.unpack("<ffff", p[tot:tot + 16])
        tb = blob["tables"]
        off = len(self.ds.bin_meta_raw)
        self.pb1_q = np.frombuffer(tb[off:off + tot], dtype=np.uint8).copy(); off += tot
        self.pb0_q = np.frombuffer(tb[off:off + tot], dtype=np.uint8).copy(); off += tot
        self.pmarg_q = np.frombuffer(tb[off:off + tot], dtype=np.uint8).copy()
        ms = blob["mutable_state"]
        f = self.n_feats
        self.seen_cnt = np.frombuffer(ms[0:f], dtype=np.uint8).copy()
        self.miss_cnt = np.frombuffer(ms[f:2 * f], dtype=np.uint8).copy()
        self.draft_cnt = np.frombuffer(ms[2 * f:3 * f], dtype=np.uint8).copy()
        self.cost_obs = np.frombuffer(ms[3 * f:4 * f], dtype=np.uint8).copy()
        self.q_draft = np.frombuffer(ms[4 * f:4 * f + 3], dtype=np.uint8).copy()
        self.last_fb, self.stream_steps = struct.unpack("<BH", ms[4 * f + 3:4 * f + 6])

    def _lr_smooth_voi(self, logit: float, j: int, w_vec: np.ndarray, pb1: np.ndarray, pb0: np.ndarray) -> float:
        """Expected accuracy gain + smooth Brier reduction under dropout-LR weights."""
        p1 = _sigmoid(logit)
        p0 = 1.0 - p1
        cur_max = p1 if p1 >= 0.5 else p0
        cur_var = p1 * p0
        off = self.core.offsets[j]
        k = self.ds.n_bins_per_feature[j]
        exp_max = 0.0
        exp_var = 0.0
        for b in range(k):
            pb = p1 * pb1[off + b] + p0 * pb0[off + b]
            if pb <= 1e-12:
                continue
            pn = _sigmoid(logit + float(w_vec[off + b]))
            exp_max += pb * (pn if pn >= 0.5 else 1.0 - pn)
            exp_var += pb * (pn * (1.0 - pn))
        return max(0.0, exp_max - cur_max) + 0.25 * max(0.0, cur_var - exp_var)

    def _nb_ig(self, logit: float, j: int, pb1: np.ndarray, pb0: np.ndarray) -> float:
        p1 = _sigmoid(logit)
        p0 = 1.0 - p1
        cur_h = _bin_h(p1)
        off = self.core.offsets[j]
        k = self.ds.n_bins_per_feature[j]
        exp_h = 0.0
        for b in range(k):
            pb = p1 * pb1[off + b] + p0 * pb0[off + b]
            if pb <= 1e-12:
                continue
            p1_post = (p1 * pb1[off + b]) / pb
            exp_h += pb * _bin_h(p1_post)
        return max(0.0, cur_h - exp_h)

    def _update_draft_posterior(self, j: int, v: int, ev_p1: float, pb1: np.ndarray, pb0: np.ndarray, pmarg: np.ndarray) -> None:
        if self.arm_name in ("abl_no_posterior", "abl_no_trust") or v < 0:
            return
        off = self.core.offsets[j]
        k = self.ds.n_bins_per_feature[j]
        p_ev = ev_p1 * pb1[off + v] + (1.0 - ev_p1) * pb0[off + v]
        p_m = pmarg[off + v]
        # Combine verified-evidence predictive likelihood with empirical marginal skewness:
        # reliable drafts follow train/ev distribution; bin-shifted drafts avoid it!
        p_base = 0.5 * p_ev + 0.5 * p_m
        p_rel = max(0.02, p_base)
        p_noi = 1.0 / k
        p_cor = max(0.02, (1.0 - p_base) / max(1.0, k - 1.0))
        qd = _norm(self.q_draft.astype(np.float64))
        post = _norm(qd * np.array([p_rel, p_noi, p_cor]) * 0.98 + 0.02 / 3.0)
        self.q_draft = np.clip(np.round(post * 255.0), 1, 253).astype(np.uint8)

    def run_stream(self, stream: V2Stream, seed: int) -> List[EpisodeOutcome]:
        self.reset_stream(seed)
        outcomes: List[EpisodeOutcome] = []
        f = self.n_feats
        budget = stream.script.budget
        costs = stream.costs
        obs_val = stream.obs_val
        obs_trust = stream.obs_trust
        X_true = stream.X_true
        y_true_arr = stream.y_true

        w_vec = self.w_q.astype(np.float64) * self.lr_sc
        llr_vec = self.llr_q.astype(np.float64) * self.nb_sc
        pb1 = self.pb1_q.astype(np.float64) / 255.0
        pb0 = self.pb0_q.astype(np.float64) / 255.0
        pmarg = self.pmarg_q.astype(np.float64) / 255.0

        is_ob_family = self.arm_name in ("outbound_v2", "shuffled_posterior", "shuffled_typing", "shuffled_labels", "abl_no_posterior", "abl_no_trust", "abl_no_fallback")

        for i in range(stream.n_rows):
            yt = int(y_true_arr[i])
            if self.arm_name == "ceiling_full_info":
                logit = self.core.lr_full_b
                trace = []
                for j in range(f):
                    v = int(X_true[i, j])
                    if v >= 0:
                        logit += float(self.core.lr_full_coef[self.core.offsets[j] + v])
                        trace.append(j)
                y_pred = 1 if logit >= 0.0 else 0
                outcomes.append(EpisodeOutcome(i, seed, yt, y_pred, int(y_pred == yt), len(trace), int(sum(costs[j] for j in trace)), 1, 0, tuple(trace)))
                continue

            if self.arm_name == "ceiling_hindsight":
                avail = []
                for j in range(f):
                    v = int(obs_val[i, j]); t = int(obs_trust[i, j]); c = int(costs[j])
                    if v >= 0 and t == 1 and c <= budget:
                        wv = float(w_vec[self.core.offsets[j] + v])
                        gain = wv if yt == 1 else -wv
                        if gain > 0:
                            avail.append((gain, c, j, wv))
                dp = [(0.0, 0.0, ()) for _ in range(budget + 1)]
                for gain, c, j, wv in avail:
                    ndp = list(dp)
                    for b in range(c, budget + 1):
                        pg, pw, pt = dp[b - c]
                        if pg + gain > ndp[b][0]:
                            ndp[b] = (pg + gain, pw + wv, pt + (j,))
                    dp = ndp
                _, bw, bt = max(dp, key=lambda x: x[0])
                y_pred = 1 if (self.lr_b + bw) >= 0.0 else 0
                outcomes.append(EpisodeOutcome(i, seed, yt, y_pred, int(y_pred == yt), len(bt), int(sum(costs[j] for j in bt)), 1, 0, bt))
                continue

            self.stream_steps += 1
            rem = budget
            asked = [False] * f
            trace = []
            logit_ev = self.nb_prior if self.arm_name == "greedy_ig" else self.lr_b
            draft_obs_ep: List[Tuple[int, int]] = []
            fell_back = 0

            if is_ob_family:
                if self.arm_name == "abl_no_posterior":
                    p_avail = np.ones(f, dtype=np.float64)
                    p_draft = np.zeros(f, dtype=np.float64)
                    c_vec = np.ones(f, dtype=np.float64)
                    qd = np.array([1.0, 0.0, 0.0])
                else:
                    p_avail = 1.0 - (self.miss_cnt.astype(np.float64) + 0.5) / (self.seen_cnt.astype(np.float64) + 2.0)
                    p_draft = (self.draft_cnt.astype(np.float64) + 0.25) / (self.seen_cnt.astype(np.float64) + 2.0)
                    c_vec = np.maximum(1.0, self.cost_obs.astype(np.float64))
                    qd = _norm(self.q_draft.astype(np.float64))
                if self.arm_name == "shuffled_posterior":
                    pf = _derange(self.shuf_rng, f)
                    p_avail = p_avail[pf]
                    p_draft = p_draft[pf]
                    c_vec = c_vec[pf]
                    qd = qd[_derange(self.shuf_rng, 3)]
                # Bounded epistemic trust typing:
                # uses reliable DRAFT weakly-moderately (<= 0.65 * q_draft[0]) when q_draft confirms reliable;
                # drops to 0.0 when corrupt/uncertain!
                if self.arm_name == "abl_no_trust":
                    w_draft_use = 1.0
                else:
                    # Smooth posterior-expected epistemic weight (strictly <= 0.85 < EVIDENCE=1.0, zero hard cliff)
                    w_draft_use = 0.85 * float(qd[0])
                has_draft_ev = int(np.sum(self.draft_cnt)) >= 3
                use_fb = (self.arm_name not in ("abl_no_fallback", "abl_no_posterior")) and (
                    self.stream_steps <= 12 or (has_draft_ev and _entropy(qd) > self.tau_fb)
                )

            while rem > 0:
                if is_ob_family and self.arm_name not in ("abl_no_posterior", "shuffled_posterior"):
                    for j in range(f):
                        self.cost_obs[j] = min(255, max(1, int(costs[j])))
                        c_vec[j] = float(costs[j])
                legal = [j for j in range(f) if (not asked[j]) and int(costs[j]) <= rem]
                if not legal:
                    break

                if self.arm_name == "dropout_lr_mapper":
                    j = next((m for m in self.mi_order if m in legal), legal[0])
                elif self.arm_name == "dropout_lr_mapper_recovery":
                    def mr_sc(feat: int) -> float:
                        pa = 1.0 - (float(self.miss_cnt[feat]) + 0.5) / (float(self.seen_cnt[feat]) + 2.0)
                        ce = max(1.0, float(self.cost_obs[feat]))
                        return float(self.ds.train_mi[feat]) * pa / ce
                    j = max(legal, key=mr_sc)
                elif self.arm_name in ("greedy_ig", "dropout_lr_greedy_ig"):
                    j = max(legal, key=lambda feat: self._nb_ig(logit_ev, feat, pb1, pb0))
                elif self.arm_name == "dropout_lr_local":
                    j = max(legal, key=lambda feat: self._lr_smooth_voi(logit_ev, feat, w_vec, pb1, pb0))
                elif self.arm_name == "dropout_lr_conv_impact":
                    j = max(legal, key=lambda feat: float(self.feat_impact[feat]))
                elif self.arm_name == "dropout_lr_random":
                    j = int(self.rng.choice(legal))
                else:
                    # OUTBOUND v2 family
                    if self.arm_name not in ("abl_no_posterior", "shuffled_posterior") and self.stream_steps <= 40 and int(np.min(self.seen_cnt)) < 3:
                        j = min(legal, key=lambda feat: (int(self.seen_cnt[feat]), feat))
                    elif use_fb:
                        fell_back = 1
                        j = max(legal, key=lambda feat: self._lr_smooth_voi(logit_ev, feat, w_vec, pb1, pb0) * p_avail[feat] / max(1.0, c_vec[feat]))
                    else:
                        # Robust minimax-regret dropout-LR VOI (no myopic /cost division for small discrete budgets)
                        g0, g1 = [], []
                        for feat in legal:
                            voi = self._lr_smooth_voi(logit_ev, feat, w_vec, pb1, pb0)
                            g0.append(voi * p_avail[feat])
                            g1.append(voi * p_avail[feat] * (1.0 - p_draft[feat]))
                        mx0, mx1 = max(g0), max(g1)
                        pr = float(qd[0])
                        pb = 1.0 - pr
                        scores = [
                            (pr * g0[idx] + pb * g1[idx]) - self.lambda_regret * max(mx0 - g0[idx], mx1 - g1[idx])
                            for idx in range(len(legal))
                        ]
                        j = legal[int(np.argmax(scores))]

                asked[j] = True
                c = int(costs[j])
                rem -= c
                trace.append(j)
                v = int(obs_val[i, j])
                t = int(obs_trust[i, j])
                if self.arm_name == "shuffled_typing":
                    t = int(self.shuf_rng.random() < 0.50)

                if self.arm_name == "dropout_lr_mapper_recovery":
                    if self.seen_cnt[j] < 250: self.seen_cnt[j] += 1
                    if v == -1 and self.miss_cnt[j] < 250: self.miss_cnt[j] += 1
                    self.cost_obs[j] = min(255, max(1, c))
                    if v >= 0 and t == 1:
                        logit_ev += float(w_vec[self.core.offsets[j] + v])
                elif is_ob_family:
                    if self.arm_name != "abl_no_posterior":
                        if self.seen_cnt[j] < 250: self.seen_cnt[j] += 1
                        if v == -1 and self.miss_cnt[j] < 250: self.miss_cnt[j] += 1
                        elif t == 0 and self.draft_cnt[j] < 250: self.draft_cnt[j] += 1
                        self.cost_obs[j] = min(255, max(1, c))
                    if v >= 0:
                        if t == 1 or self.arm_name == "abl_no_trust":
                            logit_ev += float(w_vec[self.core.offsets[j] + v])
                        else:
                            draft_obs_ep.append((j, v))
                elif self.arm_name == "greedy_ig":
                    if v >= 0:
                        logit_ev += float(llr_vec[self.core.offsets[j] + v])
                else:
                    if v >= 0:
                        logit_ev += float(w_vec[self.core.offsets[j] + v])

            final_logit = logit_ev
            if is_ob_family and draft_obs_ep:
                ev_p1 = _sigmoid(logit_ev)
                for j, v in draft_obs_ep:
                    self._update_draft_posterior(j, v, ev_p1, pb1, pb0, pmarg)
                    final_logit += w_draft_use * float(w_vec[self.core.offsets[j] + v])

            self.last_fb = fell_back
            y_pred = 1 if final_logit >= 0.0 else 0
            outcomes.append(EpisodeOutcome(i, seed, yt, y_pred, int(y_pred == yt), len(trace), budget - rem, 1, fell_back, tuple(trace)))
        return outcomes
