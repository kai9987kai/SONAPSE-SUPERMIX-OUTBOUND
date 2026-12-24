"""Oracle and Ceiling Arms (Phase 2).

Three ceilings required by PREREGISTRATION.md:
  1. ceiling_native: Bayes-optimal planner knowing the exact TRUE script sigma*
     (no peeking at realization noise or y), within the declared budget.
  2. ceiling_hindsight: Oracle knowing true script sigma* AND pre-realized
     question outcomes within the declared budget (opportunity ceiling!).
  3. ceiling_full_info: Oracle Bayes classifier observing ALL uncorrupted
     features/probes simultaneously (unlimited budget).
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple
import numpy as np

from outbound.arms.base import EpisodeOutcome, PlanningMetrics
from outbound.arms.controls import _binary_entropy, _expected_gain_and_ig, _predict_from_belief, _sigmoid, _syn_likelihood_table
from outbound.families.synthetic import (
    N_SLOTS,
    PRIOR_Z,
    STATE_CLASS_MAT,
    ScriptSpec,
    SyntheticEpisode,
    exact_bayes_update,
)
from outbound.families.real_afa import DiscretizedDataset, RealAFAStream


class SyntheticCeilingAgent:
    """Oracle/ceiling arms for Families A and B."""

    def __init__(self, arm_name: str) -> None:
        self.arm_name = arm_name
        self.plan_metrics = PlanningMetrics(notes=f"Oracle ceiling ({arm_name})")
        self._p1_cache: Dict[str, np.ndarray] = {}
        self._nat_cache: Dict[Tuple[str, int, bytes], Tuple[float, int]] = {}

    def _p1_for(self, sc: ScriptSpec) -> np.ndarray:
        if sc.name not in self._p1_cache:
            self._p1_cache[sc.name] = _syn_likelihood_table(sc)
        return self._p1_cache[sc.name]

    def export_deployed_bytes(self) -> Dict[str, bytes]:
        return {"params": b"\xff", "tables": b"", "mutable_state": b"", "per_case_scratch": bytes(32)}

    def load_deployed_bytes(self, blob: Dict[str, bytes]) -> None:
        pass

    def _native_value(self, belief: np.ndarray, rem: int, sc: ScriptSpec, p1_tab: np.ndarray, pre_mask: int = 0) -> Tuple[float, int]:
        """Exact small-budget DP/lookahead Bayes value under true script sigma* (memoized)."""
        key = (sc.name, rem, pre_mask, np.round(belief, 7).tobytes())
        hit = self._nat_cache.get(key)
        if hit is not None:
            return hit
        best_val = float((STATE_CLASS_MAT @ belief).max())
        best_s = -1
        if rem <= 0:
            self._nat_cache[key] = (best_val, best_s)
            return best_val, best_s
        legal = [s for s in range(N_SLOTS) if sc.costs[sc.slot_perm[s]] <= rem]
        if not legal:
            self._nat_cache[key] = (best_val, best_s)
            return best_val, best_s

        # Exclude parity channels when absent and stale pre-inspected slots
        for s in legal:
            ch = sc.slot_perm[s]
            if ch in (4, 5) and sc.parity_mode == "absent":
                continue
            if sc.retry_mode == "stale" and ch < 4 and ((pre_mask >> s) & 1):
                continue
            cost = sc.costs[ch]
            p1s = p1_tab[s, 0, 1] if ch < 6 else p1_tab[s, 0, 0]
            p_obs1 = float(np.dot(belief, p1s))
            p_obs0 = 1.0 - p_obs1
            if rem - cost <= 0:
                val = 0.0
                if p_obs1 > 1e-12:
                    val += p_obs1 * float((STATE_CLASS_MAT @ ((belief * p1s) / p_obs1)).max())
                if p_obs0 > 1e-12:
                    val += p_obs0 * float((STATE_CLASS_MAT @ ((belief * (1.0 - p1s)) / p_obs0)).max())
            else:
                val = 0.0
                if p_obs1 > 1e-12:
                    b1 = (belief * p1s) / p_obs1
                    v1, _ = self._native_value(b1, rem - cost, sc, p1_tab, pre_mask)
                    val += p_obs1 * v1
                if p_obs0 > 1e-12:
                    b0 = (belief * (1.0 - p1s)) / p_obs0
                    v0, _ = self._native_value(b0, rem - cost, sc, p1_tab, pre_mask)
                    val += p_obs0 * v0
            if val > best_val + 1e-9:
                best_val = val
                best_s = s
        self._nat_cache[key] = (best_val, best_s)
        return best_val, best_s

    def run_episode(self, ep: SyntheticEpisode, case_id: int, seed: int) -> EpisodeOutcome:
        sc = ep._oracle_peek_script()
        y_true = ep._oracle_true_label()

        if self.arm_name == "ceiling_full_info":
            belief = PRIOR_Z.copy()
            obs_all = ep._oracle_all_clean_obs()
            for o in obs_all:
                belief = exact_bayes_update(belief, o, sc)
            y_pred = _predict_from_belief(belief)
            return EpisodeOutcome(
                case_id=case_id, seed=seed, y_true=y_true, y_pred=y_pred,
                correct=int(y_pred == y_true), questions_asked=len(obs_all),
                cost_paid=sum(ep.slot_costs[o.slot] for o in obs_all),
                triggered=1, fell_back=0, action_trace=tuple(o.slot for o in obs_all),
            )

        belief = PRIOR_Z.copy()
        for o in ep.pre_observations:
            belief = exact_bayes_update(belief, o, sc)

        if self.arm_name == "ceiling_native":
            p1_tab = self._p1_for(sc)
            pre_mask = 0
            for o in ep.pre_observations:
                pre_mask |= (1 << o.slot)
            trace: List[int] = []
            while ep.remaining_budget > 0:
                _, best_s = self._native_value(belief, ep.remaining_budget, sc, p1_tab, pre_mask)
                if best_s < 0:
                    break
                o = ep.query(best_s)
                trace.append(best_s)
                belief = exact_bayes_update(belief, o, sc)
            y_pred = _predict_from_belief(belief)
            return EpisodeOutcome(
                case_id=case_id, seed=seed, y_true=y_true, y_pred=y_pred,
                correct=int(y_pred == y_true), questions_asked=ep.questions_asked,
                cost_paid=ep.cost_paid, triggered=1, fell_back=0, action_trace=tuple(trace),
            )

        if self.arm_name == "ceiling_hindsight":
            # Search all feasible question sequences of cost <= budget using pre-realized outcomes
            # maximizing posterior correctness (and P(y_true | obs) as tie-break).
            best_score = (-1, -1.0)
            best_seq: Tuple[int, ...] = ()
            best_pred = _predict_from_belief(belief)

            # Exploit commutativity of Bayes updates: iterate s >= start_s!
            # Also exclude redundant draft-only repeats when core evidence exists.
            costs = ep.slot_costs
            def dfs(cur_b: np.ndarray, rem: int, seq: List[int], occ: List[int], start_s: int) -> None:
                nonlocal best_score, best_seq, best_pred
                cp = STATE_CLASS_MAT @ cur_b
                pred = int(np.argmax(cp))
                score = (int(pred == y_true), float(cp[y_true]))
                if score > best_score:
                    best_score = score
                    best_seq = tuple(seq)
                    best_pred = pred
                if rem <= 0:
                    return
                for s in range(start_s, N_SLOTS):
                    c = costs[s]
                    if c > rem:
                        continue
                    if occ[s] >= 2:
                        continue
                    ch = sc.slot_perm[s]
                    if ch in (4, 5) and sc.parity_mode == "absent":
                        continue
                    o = ep._oracle_peek_sample(s, occ[s])
                    if o.val == -1:
                        continue
                    nb = exact_bayes_update(cur_b, o, sc)
                    occ[s] += 1
                    seq.append(s)
                    dfs(nb, rem - c, seq, occ, s)
                    seq.pop()
                    occ[s] -= 1

            dfs(belief, ep.budget, [], [0] * N_SLOTS, 0)
            for s in best_seq:
                ep.query(s)
            return EpisodeOutcome(
                case_id=case_id, seed=seed, y_true=y_true, y_pred=best_pred,
                correct=int(best_pred == y_true), questions_asked=ep.questions_asked,
                cost_paid=ep.cost_paid, triggered=1, fell_back=0, action_trace=best_seq,
            )

        raise ValueError(f"Unknown synthetic ceiling arm: {self.arm_name}")


class RealAFACeilingAgent:
    """Oracle/ceiling arms for Family C real active feature acquisition.

    Uses true script awareness (knows exact feature costs, missingness, and which
    observations are corrupted vs clean — NO relabelling!).
    """

    def __init__(self, arm_name: str, ds: DiscretizedDataset, nb_bundle) -> None:
        self.arm_name = arm_name
        self.ds = ds
        self.n_feats = len(ds.feature_names)
        self.llr_flat, self.prior_llr, self.offsets, _ = nb_bundle
        self.plan_metrics = PlanningMetrics(notes=f"Oracle ceiling ({arm_name})")
        # Optional full-feature LR for ceiling_full_info on datasets without massive site-missingness collapse
        self._full_lr = None
        if arm_name == "ceiling_full_info" and ds.name == "adult":
            from sklearn.linear_model import LogisticRegression
            tot = sum(ds.n_bins_per_feature)
            X_oh = np.zeros((len(ds.X_train), tot), dtype=np.float64)
            for j, k in enumerate(ds.n_bins_per_feature):
                v = ds.X_train[:, j] >= 0
                X_oh[np.where(v)[0], self.offsets[j] + ds.X_train[v, j]] = 1.0
            self._full_lr = LogisticRegression(C=0.5, max_iter=500).fit(X_oh, ds.y_train)
            self.plan_metrics = PlanningMetrics(notes="Oracle full-info train-fitted L2 LogisticRegression on all uncorrupted features")
        # True conditional P(x_j=b|y) from train for native Bayes VOI
        self.pb1 = np.zeros_like(self.llr_flat)
        self.pb0 = np.zeros_like(self.llr_flat)
        y = ds.y_train
        for j, k in enumerate(ds.n_bins_per_feature):
            off = self.offsets[j]
            v1 = ds.X_train[y == 1, j]; v1 = v1[v1 >= 0]
            v0 = ds.X_train[y == 0, j]; v0 = v0[v0 >= 0]
            for b in range(k):
                self.pb1[off + b] = (int(np.sum(v1 == b)) + 1.0) / (len(v1) + k)
                self.pb0[off + b] = (int(np.sum(v0 == b)) + 1.0) / (len(v0) + k)

    def export_deployed_bytes(self) -> Dict[str, bytes]:
        return {"params": b"\xff", "tables": self.ds.bin_meta_raw, "mutable_state": b"", "per_case_scratch": bytes(self.n_feats)}

    def load_deployed_bytes(self, blob: Dict[str, bytes]) -> None:
        pass

    def _script_aware_voi(self, logit: float, j: int, p_miss: float, p_draft: float, p_corr: float, cost: int) -> float:
        p1 = _sigmoid(logit)
        p0 = 1.0 - p1
        cur_max = p1 if p1 >= 0.5 else p0
        p_clean = (1.0 - p_miss) * (1.0 - p_draft)
        if p_clean <= 1e-6:
            return 0.0
        off = self.offsets[j]
        k = self.ds.n_bins_per_feature[j]
        exp_max = 0.0
        for b in range(k):
            pb = p1 * self.pb1[off + b] + p0 * self.pb0[off + b]
            if pb <= 1e-12:
                continue
            p1_post = (p1 * self.pb1[off + b]) / pb
            exp_max += pb * (p1_post if p1_post >= 0.5 else 1.0 - p1_post)
        return p_clean * (exp_max - cur_max) / max(cost, 1)

    def run_stream(self, stream: RealAFAStream, seed: int) -> List[EpisodeOutcome]:
        outcomes: List[EpisodeOutcome] = []
        f = self.n_feats
        sc = stream.script
        budget = sc.budget
        costs = stream.costs
        obs_val = stream.obs_val
        obs_trust = stream.obs_trust
        X_true = stream.X_true
        y_true_arr = stream.y_true

        for i in range(stream.n_rows):
            yt = int(y_true_arr[i])
            if self.arm_name == "ceiling_full_info":
                # All uncorrupted features observed simultaneously (ignoring budget)
                if self._full_lr is not None:
                    tot = len(self.llr_flat)
                    vec = np.zeros(tot, dtype=np.float64)
                    trace = []
                    for j in range(f):
                        v = int(X_true[i, j])
                        if v >= 0:
                            vec[self.offsets[j] + v] = 1.0
                            trace.append(j)
                    logit = float(np.dot(self._full_lr.coef_[0], vec) + self._full_lr.intercept_[0])
                else:
                    logit = self.prior_llr
                    trace = []
                    for j in range(f):
                        v = int(X_true[i, j])
                        if v >= 0:
                            logit += float(self.llr_flat[self.offsets[j] + v])
                            trace.append(j)
                y_pred = 1 if logit >= 0.0 else 0
                outcomes.append(
                    EpisodeOutcome(
                        case_id=i, seed=seed, y_true=yt, y_pred=y_pred,
                        correct=int(y_pred == yt), questions_asked=len(trace),
                        cost_paid=int(sum(costs[j] for j in trace)),
                        triggered=1, fell_back=0, action_trace=tuple(trace),
                    )
                )
                continue

            if self.arm_name == "ceiling_native":
                # Knows exact true script (costs, missing probs, draft probs), ignores DRAFT values
                rem = budget
                asked = [False] * f
                logit = self.prior_llr
                trace = []
                while rem > 0:
                    legal = [j for j in range(f) if (not asked[j]) and int(costs[j]) <= rem]
                    if not legal:
                        break
                    best_j = max(
                        legal,
                        key=lambda j: self._script_aware_voi(
                            logit, j, sc.missing_prob[j], sc.draft_prob[j], sc.corrupt_prob_when_draft, int(costs[j])
                        ),
                    )
                    asked[best_j] = True
                    rem -= int(costs[best_j])
                    trace.append(best_j)
                    v = int(obs_val[i, best_j])
                    t = int(obs_trust[i, best_j])
                    if v >= 0 and t == 1:
                        logit += float(self.llr_flat[self.offsets[best_j] + v])
                y_pred = 1 if logit >= 0.0 else 0
                outcomes.append(
                    EpisodeOutcome(
                        case_id=i, seed=seed, y_true=yt, y_pred=y_pred,
                        correct=int(y_pred == yt), questions_asked=len(trace),
                        cost_paid=budget - rem, triggered=1, fell_back=0, action_trace=tuple(trace),
                    )
                )
                continue

            if self.arm_name == "ceiling_hindsight":
                # Opportunity ceiling: picks up to budget cost the available clean features
                # with highest true-class log-likelihood support (knapsack greedy exact for small budget).
                rem = budget
                avail = []
                for j in range(f):
                    v = int(obs_val[i, j])
                    t = int(obs_trust[i, j])
                    c = int(costs[j])
                    if v >= 0 and t == 1 and c <= budget:
                        llr = float(self.llr_flat[self.offsets[j] + v])
                        # Gain aligned with true label yt
                        gain = llr if yt == 1 else -llr
                        if gain > 0:
                            avail.append((gain, c, j, llr))
                # Exact 0/1 knapsack over remaining budget (rem <= 6, tiny!)
                dp = [(0.0, 0.0, ()) for _ in range(budget + 1)]
                for gain, c, j, llr in avail:
                    new_dp = list(dp)
                    for b in range(c, budget + 1):
                        prev_g, prev_l, prev_t = dp[b - c]
                        cand_g = prev_g + gain
                        if cand_g > new_dp[b][0]:
                            new_dp[b] = (cand_g, prev_l + llr, prev_t + (j,))
                    dp = new_dp
                best_g, best_llr, best_trace = max(dp, key=lambda x: x[0])
                logit = self.prior_llr + best_llr
                y_pred = 1 if logit >= 0.0 else 0
                cost_paid = int(sum(costs[j] for j in best_trace))
                outcomes.append(
                    EpisodeOutcome(
                        case_id=i, seed=seed, y_true=yt, y_pred=y_pred,
                        correct=int(y_pred == yt), questions_asked=len(best_trace),
                        cost_paid=cost_paid, triggered=1, fell_back=0, action_trace=best_trace,
                    )
                )
                continue

            raise ValueError(f"Unknown real AFA ceiling: {self.arm_name}")
        return outcomes
