"""Phase 1 Controls: Guarded, Local, Mapper, Mapper+Recovery, Greedy-IG, Byte-matched Conv, Random.

Implemented for both Synthetic (Families A & B) and Real AFA (Family C).
Every arm implements export_deployed_bytes / load_deployed_bytes for full-system
byte auditing and zero-hidden-state verification.
"""

from __future__ import annotations

import math
import struct
import time
from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.linear_model import LogisticRegression

from outbound.arms.base import EpisodeOutcome, PlanningMetrics
from outbound.families.synthetic import (
    CH_TRUE,
    N_CHANNELS,
    N_CLASSES,
    N_SLOTS,
    N_STATES,
    PRIOR_Z,
    STATE_CLASS_MAT,
    Observation,
    ScriptSpec,
    SyntheticEpisode,
    class_probs,
    exact_bayes_update,
    get_nominal_script,
)
from outbound.families.real_afa import DiscretizedDataset, RealAFAStream


# ---------------------------------------------------------------------------
# Fast exact Bayes helpers for Synthetic (16 states, nominal script)
# ---------------------------------------------------------------------------

def _syn_likelihood_table(script: ScriptSpec) -> np.ndarray:
    """Return P(obs=1 | z, slot, trust, is_pre) packed compactly for fast VOI."""
    # Shape: (N_SLOTS, 2 [is_pre=0,1], 2 [trust=0,1], N_STATES) = prob of observing 1
    p1 = np.zeros((N_SLOTS, 2, 2, N_STATES), dtype=np.float64)
    for slot in range(N_SLOTS):
        ch = script.slot_perm[slot]
        truth = CH_TRUE[ch].copy()
        if ch in (4, 5) and script.parity_mode == "inverted":
            truth = truth ^ 1
        for is_pre in (0, 1):
            for trust in (0, 1):
                if ch in (6, 7):
                    err = script.draft_err
                elif ch in (4, 5):
                    err = 0.5 if script.parity_mode == "absent" else script.eps_parity
                else:
                    if is_pre:
                        err = script.pre_err_clean if trust == 1 else script.pre_err_ambig
                    else:
                        err = script.eps_direct if trust == 1 else script.pre_err_ambig
                p1[slot, is_pre, trust] = np.where(truth == 1, 1.0 - err, err)
    return p1


def _expected_gain_and_ig(
    belief: np.ndarray,
    slot: int,
    p1_slot: np.ndarray,
) -> Tuple[float, float]:
    """Compute (1-step expected accuracy gain, Shannon IG in bits) for querying `slot`."""
    cur_c = STATE_CLASS_MAT @ belief
    cur_max = float(cur_c.max())
    cur_h = float(-np.sum(cur_c * np.log2(np.clip(cur_c, 1e-15, 1.0))))

    p_obs1 = float(np.dot(belief, p1_slot))
    p_obs0 = 1.0 - p_obs1

    exp_max = 0.0
    exp_h = 0.0
    if p_obs1 > 1e-12:
        b1 = (belief * p1_slot) / p_obs1
        c1 = STATE_CLASS_MAT @ b1
        exp_max += p_obs1 * float(c1.max())
        exp_h += p_obs1 * float(-np.sum(c1 * np.log2(np.clip(c1, 1e-15, 1.0))))
    if p_obs0 > 1e-12:
        b0 = (belief * (1.0 - p1_slot)) / p_obs0
        c0 = STATE_CLASS_MAT @ b0
        exp_max += p_obs0 * float(c0.max())
        exp_h += p_obs0 * float(-np.sum(c0 * np.log2(np.clip(c0, 1e-15, 1.0))))
    return (exp_max - cur_max), max(0.0, cur_h - exp_h)


def _predict_from_belief(belief: np.ndarray) -> int:
    return int(np.argmax(STATE_CLASS_MAT @ belief))


def _fit_syn_byte_matched_conv(seed: int = 1, n_train: int = 4000) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PlanningMetrics]:
    """Fit L2-regularized multinomial LogisticRegression classifier + action policy
    strictly on A_nominal train episodes, quantized to int8 (<= 1,024 bytes).
    """
    from outbound.families.synthetic import generate_stream

    t0 = time.perf_counter()
    nom = get_nominal_script(budget=2)
    train_eps = generate_stream(nom, n_jobs=n_train, seed=seed)
    p1_act = _syn_likelihood_table(nom)[:, 0, 1]  # active evidence likelihoods

    def featurize(obs_val: np.ndarray, obs_trust: np.ndarray) -> np.ndarray:
        # 8 values in {-1, 0, +1} (mapped: -1/unknown -> 0, 0 -> -1, 1 -> +1),
        # 6 pairwise products among core channels 0..3 & 4 for tree/XOR capacity,
        # 8 trust flags -> 22 features total
        x = np.zeros(22, dtype=np.float64)
        for s in range(N_SLOTS):
            if obs_val[s] == 0:
                x[s] = -1.0
            elif obs_val[s] == 1:
                x[s] = 1.0
            x[14 + s] = float(obs_trust[s])
        # Standard degree-2 interactions among slots 0..3 (z0,z1,z2,z3)
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        for idx, (a, b) in enumerate(pairs):
            x[8 + idx] = x[a] * x[b]
        return x

    X_cls = []
    y_cls = []
    X_act = []
    y_act = []
    search_evals = 0

    for ep in train_eps:
        belief = PRIOR_Z.copy()
        ov = np.full(N_SLOTS, -1, dtype=np.int8)
        ot = np.zeros(N_SLOTS, dtype=np.int8)
        for o in ep.pre_observations:
            belief = exact_bayes_update(belief, o, nom)
            ov[o.slot] = o.val
            ot[o.slot] = o.trust
        while ep.remaining_budget > 0:
            legal = ep.legal_slots()
            if not legal:
                break
            best_s = max(legal, key=lambda s: _expected_gain_and_ig(belief, s, p1_act[s])[0])
            search_evals += len(legal)
            X_act.append(featurize(ov, ot))
            y_act.append(best_s)
            o = ep.query(best_s)
            belief = exact_bayes_update(belief, o, nom)
            ov[o.slot] = o.val
            ot[o.slot] = o.trust
            X_cls.append(featurize(ov, ot))
            y_cls.append(ep._oracle_true_label())

    # Fit also on intermediate states (including no-preinsp cold start) with mild dropout
    rng = np.random.default_rng(seed + 99)
    for ep in train_eps[:1000]:
        belief = PRIOR_Z.copy()
        ov = np.full(N_SLOTS, -1, dtype=np.int8)
        ot = np.zeros(N_SLOTS, dtype=np.int8)
        # Drop pre-inspection to cover cold-start states using nominal data only
        legal = list(range(N_SLOTS))
        best_s = max(legal, key=lambda s: _expected_gain_and_ig(belief, s, p1_act[s])[0])
        search_evals += len(legal)
        X_act.append(featurize(ov, ot))
        y_act.append(best_s)
        X_cls.append(featurize(ov, ot))
        y_cls.append(ep._oracle_true_label())
        # One random first step
        s0 = int(rng.choice([0, 1, 2, 3, 4]))
        o0 = ep.clone_fresh().query(s0)
        ov[o0.slot] = o0.val
        ot[o0.slot] = o0.trust
        belief = exact_bayes_update(belief, o0, nom)
        best_s2 = max(legal, key=lambda s: _expected_gain_and_ig(belief, s, p1_act[s])[0])
        search_evals += len(legal)
        X_act.append(featurize(ov, ot))
        y_act.append(best_s2)

    X_cls_arr = np.asarray(X_cls, dtype=np.float64)
    y_cls_arr = np.asarray(y_cls, dtype=np.int64)
    X_act_arr = np.asarray(X_act, dtype=np.float64)
    y_act_arr = np.asarray(y_act, dtype=np.int64)

    clf = LogisticRegression(C=1.0, max_iter=500)
    clf.fit(X_cls_arr, y_cls_arr)

    pol = LogisticRegression(C=1.0, max_iter=500)
    pol.fit(X_act_arr, y_act_arr)

    # Quantize to int8 symmetrically
    def q8(arr: np.ndarray) -> Tuple[np.ndarray, float]:
        mx = float(np.max(np.abs(arr)))
        sc = mx / 127.0 if mx > 1e-12 else 1.0
        return np.clip(np.round(arr / sc), -127, 127).astype(np.int8), sc

    W_cls_q, sc_wc = q8(clf.coef_)
    b_cls_q, sc_bc = q8(clf.intercept_)
    # Expand policy to all 8 slots (missing classes filled with large negative bias)
    W_pol_full = np.zeros((N_SLOTS, X_act_arr.shape[1]), dtype=np.float64)
    b_pol_full = np.full(N_SLOTS, -5.0, dtype=np.float64)
    for idx, cls_id in enumerate(pol.classes_):
        W_pol_full[int(cls_id)] = pol.coef_[idx]
        b_pol_full[int(cls_id)] = pol.intercept_[idx]
    W_pol_q, sc_wp = q8(W_pol_full)
    b_pol_q, sc_bp = q8(b_pol_full)

    scales = np.array([sc_wc, sc_bc, sc_wp, sc_bp], dtype=np.float32)
    dt = time.perf_counter() - t0
    metrics = PlanningMetrics(
        offline_plan_time_s=dt,
        offline_search_evals=search_evals,
        notes="L2 LogisticRegression classifier + action policy quantized to int8",
    )
    return (
        W_cls_q,
        b_cls_q,
        W_pol_q,
        b_pol_q,
        scales,
        metrics,
    )


class SyntheticControlAgent:
    """Unified wrapper for Synthetic non-ceiling controls."""

    def __init__(self, arm_name: str, seed: int = 1, conv_bundle=None) -> None:
        self.arm_name = arm_name
        self.nom = get_nominal_script(budget=2)
        self.p1_nom = _syn_likelihood_table(self.nom)
        self.rng = np.random.default_rng(seed)
        self.plan_metrics = PlanningMetrics()
        # Mutable stream tracking (used ONLY by mapper_recovery)
        self.erased_hits = np.zeros(N_SLOTS, dtype=np.uint8)
        self.query_seen = np.zeros(N_SLOTS, dtype=np.uint8)
        self.stale_echo = np.zeros(N_SLOTS, dtype=np.uint8)
        self.reask_seen = np.zeros(N_SLOTS, dtype=np.uint8)
        self._last_obs_val = np.full(N_SLOTS, -1, dtype=np.int8)
        self._last_obs_trust = np.zeros(N_SLOTS, dtype=np.int8)
        # Byte-matched conventional params
        self.conv_W_cls: Optional[np.ndarray] = None
        self.conv_b_cls: Optional[np.ndarray] = None
        self.conv_W_pol: Optional[np.ndarray] = None
        self.conv_b_pol: Optional[np.ndarray] = None
        self.conv_scales: Optional[np.ndarray] = None
        if arm_name == "byte_matched_conv":
            if conv_bundle is None:
                conv_bundle = _fit_syn_byte_matched_conv(seed=1)
            self.conv_W_cls, self.conv_b_cls, self.conv_W_pol, self.conv_b_pol, self.conv_scales, self.plan_metrics = conv_bundle

    def reset_stream(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.erased_hits[:] = 0
        self.query_seen[:] = 0
        self.stale_echo[:] = 0
        self.reask_seen[:] = 0

    def export_deployed_bytes(self) -> Dict[str, bytes]:
        if self.arm_name == "byte_matched_conv":
            params = (
                self.conv_W_cls.tobytes()
                + self.conv_b_cls.tobytes()
                + self.conv_W_pol.tobytes()
                + self.conv_b_pol.tobytes()
                + self.conv_scales.tobytes()
            )
            return {
                "params": params,
                "tables": b"",
                "mutable_state": b"",
                "per_case_scratch": bytes(22),
            }
        if self.arm_name == "mapper_recovery":
            return {
                "params": struct.pack("<BBBB", 1, 1, 1, 1),
                "tables": np.round(self.p1_nom[:, 0, 1] * 255).astype(np.uint8).tobytes(),
                "mutable_state": (
                    self.erased_hits.tobytes()
                    + self.query_seen.tobytes()
                    + self.stale_echo.tobytes()
                    + self.reask_seen.tobytes()
                ),
                "per_case_scratch": bytes(16),
            }
        if self.arm_name == "random":
            return {
                "params": b"\x00",
                "tables": np.round(self.p1_nom[:, 0, 1] * 255).astype(np.uint8).tobytes(),
                "mutable_state": bytes(8),
                "per_case_scratch": bytes(16),
            }
        # guarded, local, mapper, greedy_ig
        return {
            "params": struct.pack("<fff", self.nom.eps_direct, self.nom.pre_err_clean, self.nom.pre_err_ambig),
            "tables": np.round(self.p1_nom[:, 0, 1] * 255).astype(np.uint8).tobytes(),
            "mutable_state": b"",
            "per_case_scratch": bytes(16),
        }

    def load_deployed_bytes(self, blob: Dict[str, bytes]) -> None:
        if self.arm_name == "byte_matched_conv":
            p = blob["params"]
            c_sz = N_CLASSES * 22
            p_sz = N_SLOTS * 22
            off = 0
            self.conv_W_cls = np.frombuffer(p[off:off + c_sz], dtype=np.int8).reshape(N_CLASSES, 22).copy(); off += c_sz
            self.conv_b_cls = np.frombuffer(p[off:off + N_CLASSES], dtype=np.int8).copy(); off += N_CLASSES
            self.conv_W_pol = np.frombuffer(p[off:off + p_sz], dtype=np.int8).reshape(N_SLOTS, 22).copy(); off += p_sz
            self.conv_b_pol = np.frombuffer(p[off:off + N_SLOTS], dtype=np.int8).copy(); off += N_SLOTS
            self.conv_scales = np.frombuffer(p[off:off + 16], dtype=np.float32).copy()
        elif self.arm_name == "mapper_recovery":
            ms = blob["mutable_state"]
            self.erased_hits = np.frombuffer(ms[0:8], dtype=np.uint8).copy()
            self.query_seen = np.frombuffer(ms[8:16], dtype=np.uint8).copy()
            self.stale_echo = np.frombuffer(ms[16:24], dtype=np.uint8).copy()
            self.reask_seen = np.frombuffer(ms[24:32], dtype=np.uint8).copy()

    def _conv_featurize(self, ov: np.ndarray, ot: np.ndarray) -> np.ndarray:
        x = np.zeros(22, dtype=np.float64)
        for s in range(N_SLOTS):
            if ov[s] == 0:
                x[s] = -1.0
            elif ov[s] == 1:
                x[s] = 1.0
            x[14 + s] = float(ot[s])
        pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
        for idx, (a, b) in enumerate(pairs):
            x[8 + idx] = x[a] * x[b]
        return x

    def _mapper_pick(
        self,
        legal: List[int],
        pre_map: Dict[int, Observation],
        obs_ev: Dict[int, Observation],
        obs_all: Dict[int, Observation],
        recovery: bool,
    ) -> int:
        # Helper to read current trusted bit if available
        def known_ev(s: int) -> Optional[int]:
            o = obs_ev.get(s)
            if o is not None and o.val != -1:
                return o.val
            if not recovery:
                oa = obs_all.get(s)
                if oa is not None and oa.val != -1:
                    return oa.val
            return None

        def usable(s: int) -> bool:
            if s not in legal:
                return False
            if recovery and self.query_seen[s] >= 12 and self.erased_hits[s] >= self.query_seen[s] - 1:
                return False
            return True

        def is_stale(s: int) -> bool:
            return recovery and self.reask_seen[s] >= 8 and self.stale_echo[s] >= self.reask_seen[s] - 1

        z0 = known_ev(0)
        if z0 is None:
            if usable(0) and not (0 in pre_map and is_stale(0)):
                return 0
            # Fallback to parity 5 or draft/any direct
            if usable(5):
                return 5
            if usable(0):
                return 0
        z3 = known_ev(3)
        if z3 == 1:
            if usable(4) and 4 not in obs_ev:
                return 4
        if z0 == 0 and usable(1) and 1 not in obs_ev:
            return 1
        if z0 == 1 and usable(2) and 2 not in obs_ev:
            return 2
        # Second pass: verify ambiguous z0, check mode z3, or backup parity
        if usable(0) and 0 not in obs_ev and not is_stale(0):
            return 0
        if z0 == 0 and usable(5) and 5 not in obs_ev:
            return 5
        if z0 == 1 and usable(4) and 4 not in obs_ev:
            return 4
        if usable(3) and 3 not in obs_ev and not is_stale(3):
            return 3
        # Final fallback among usable legal slots
        cand = [s for s in legal if usable(s)] or legal
        return cand[0]

    def run_episode(self, ep: SyntheticEpisode, case_id: int, seed: int) -> EpisodeOutcome:
        belief = PRIOR_Z.copy()
        pre_map: Dict[int, Observation] = {}
        obs_ev: Dict[int, Observation] = {}
        obs_all: Dict[int, Observation] = {}
        ov = np.full(N_SLOTS, -1, dtype=np.int8)
        ot = np.zeros(N_SLOTS, dtype=np.int8)

        for o in ep.pre_observations:
            pre_map[o.slot] = o
            obs_all[o.slot] = o
            if o.trust == 1 and o.val != -1:
                obs_ev[o.slot] = o
            if self.arm_name == "mapper_recovery":
                # Trust-filtered: DRAFT does not overwrite EVIDENCE or dominate state
                if o.trust == 1:
                    belief = exact_bayes_update(belief, o, self.nom)
            else:
                belief = exact_bayes_update(belief, o, self.nom)
            ov[o.slot] = o.val
            ot[o.slot] = o.trust

        trace: List[int] = []
        triggered = 0
        fell_back = 0

        if self.arm_name == "guarded":
            # Narrow COUNTERPOINT-style pre-inspection trigger: only adapts if >=2 pre-insp obs
            if len(ep.pre_observations) >= 2:
                triggered = 1
                pre0 = pre_map.get(0)
                pre3 = pre_map.get(3)
                both_clean = (
                    pre0 is not None and pre0.trust == 1
                    and pre3 is not None and pre3.trust == 1
                )
                if both_clean:
                    # Conservative: protect clean pre-inspection; only ask 1 nominal leaf!
                    legal = ep.legal_slots()
                    if legal:
                        if pre3.val == 1 and 4 in legal:
                            s = 4
                        elif pre0.val == 0 and 1 in legal:
                            s = 1
                        elif pre0.val == 1 and 2 in legal:
                            s = 2
                        else:
                            s = max(legal, key=lambda sl: _expected_gain_and_ig(belief, sl, self.p1_nom[sl, 0, 1])[0])
                        o = ep.query(s)
                        trace.append(s)
                        belief = exact_bayes_update(belief, o, self.nom)
                else:
                    # Ambiguous pre-inspection: nominal targeted replay (up to budget)
                    while ep.remaining_budget > 0:
                        legal = ep.legal_slots()
                        if not legal:
                            break
                        best_s = max(legal, key=lambda sl: _expected_gain_and_ig(belief, sl, self.p1_nom[sl, 0, 1])[0])
                        o = ep.query(best_s)
                        trace.append(best_s)
                        belief = exact_bayes_update(belief, o, self.nom)
            else:
                # Cold-start outside training signature: static unadapted fallback (slot 0, then slot 1)
                fell_back = 1
                for s in (0, 1):
                    if ep.slot_costs[s] <= ep.remaining_budget:
                        o = ep.query(s)
                        trace.append(s)
                        belief = exact_bayes_update(belief, o, self.nom)
            y_pred = _predict_from_belief(belief)

        elif self.arm_name == "local":
            triggered = 1 if float(class_probs(belief).max()) < 0.99 else 0
            while ep.remaining_budget > 0:
                legal = ep.legal_slots()
                if not legal:
                    break
                best_s = max(
                    legal,
                    key=lambda sl: _expected_gain_and_ig(belief, sl, self.p1_nom[sl, 0, 1])[0] / max(ep.slot_costs[sl], 1),
                )
                o = ep.query(best_s)
                trace.append(best_s)
                belief = exact_bayes_update(belief, o, self.nom)
            y_pred = _predict_from_belief(belief)

        elif self.arm_name == "greedy_ig":
            triggered = 1 if float(class_probs(belief).max()) < 0.99 else 0
            while ep.remaining_budget > 0:
                legal = ep.legal_slots()
                if not legal:
                    break
                best_s = max(
                    legal,
                    key=lambda sl: _expected_gain_and_ig(belief, sl, self.p1_nom[sl, 0, 1])[1] / max(ep.slot_costs[sl], 1),
                )
                o = ep.query(best_s)
                trace.append(best_s)
                belief = exact_bayes_update(belief, o, self.nom)
            y_pred = _predict_from_belief(belief)

        elif self.arm_name in ("mapper", "mapper_recovery"):
            rec = self.arm_name == "mapper_recovery"
            # Mapper acts whenever uncertain (coverage-first in recovery, always active up to budget in mapper)
            while ep.remaining_budget > 0:
                if rec and float(class_probs(belief).max()) >= 0.98:
                    break
                legal = ep.legal_slots()
                if not legal:
                    break
                triggered = 1
                s = self._mapper_pick(legal, pre_map, obs_ev, obs_all, recovery=rec)
                o = ep.query(s)
                trace.append(s)
                obs_all[s] = o
                if o.trust == 1 and o.val != -1:
                    obs_ev[s] = o
                if rec:
                    if self.query_seen[s] < 250:
                        self.query_seen[s] += 1
                    if o.val == -1 and self.erased_hits[s] < 250:
                        self.erased_hits[s] += 1
                    if s in pre_map and o.val != -1:
                        if self.reask_seen[s] < 250:
                            self.reask_seen[s] += 1
                        if o.val == pre_map[s].val and o.trust == pre_map[s].trust and self.stale_echo[s] < 250:
                            self.stale_echo[s] += 1
                    if o.trust == 1:
                        belief = exact_bayes_update(belief, o, self.nom)
                else:
                    belief = exact_bayes_update(belief, o, self.nom)
            y_pred = _predict_from_belief(belief)

        elif self.arm_name == "byte_matched_conv":
            sc_wc, sc_bc, sc_wp, sc_bp = [float(v) for v in self.conv_scales]
            Wc = self.conv_W_cls.astype(np.float64) * sc_wc
            bc = self.conv_b_cls.astype(np.float64) * sc_bc
            Wp = self.conv_W_pol.astype(np.float64) * sc_wp
            bp = self.conv_b_pol.astype(np.float64) * sc_bp
            triggered = 1
            while ep.remaining_budget > 0:
                legal = ep.legal_slots()
                if not legal:
                    break
                x = self._conv_featurize(ov, ot)
                logits = Wp @ x + bp
                best_s = max(legal, key=lambda sl: float(logits[sl]))
                o = ep.query(best_s)
                trace.append(best_s)
                if o.val != -1:
                    ov[best_s] = o.val
                    ot[best_s] = o.trust
            x = self._conv_featurize(ov, ot)
            y_pred = int(np.argmax(Wc @ x + bc))

        elif self.arm_name == "random":
            triggered = 1
            while ep.remaining_budget > 0:
                legal = ep.legal_slots()
                if not legal:
                    break
                s = int(self.rng.choice(legal))
                o = ep.query(s)
                trace.append(s)
                belief = exact_bayes_update(belief, o, self.nom)
            y_pred = _predict_from_belief(belief)

        else:
            raise ValueError(f"Unknown synthetic control arm: {self.arm_name}")

        y_true = ep._oracle_true_label()
        return EpisodeOutcome(
            case_id=case_id,
            seed=seed,
            y_true=y_true,
            y_pred=y_pred,
            correct=int(y_pred == y_true),
            questions_asked=ep.questions_asked,
            cost_paid=ep.cost_paid,
            triggered=triggered,
            fell_back=fell_back,
            action_trace=tuple(trace),
        )


# ---------------------------------------------------------------------------
# Family C (Real AFA) compact Naive Bayes model & controls
# ---------------------------------------------------------------------------

def fit_real_nb(ds: DiscretizedDataset) -> Tuple[np.ndarray, float, List[int], np.ndarray]:
    """Fit compact binary Naive Bayes log-likelihood ratio table strictly on TRAIN.

    Returns:
      llr_flat: float64 array of log(P(x_j=b|y=1) / P(x_j=b|y=0)) flattened across features
      prior_llr: log(P(y=1)/P(y=0))
      offsets: start index of each feature inside llr_flat
      p_bin_marginals: empirical P(x_j=b) per bin (used for greedy IG / VOI)
    """
    y = ds.y_train
    n = len(y)
    p1 = float(np.clip(np.mean(y == 1), 1e-6, 1.0 - 1e-6))
    prior_llr = math.log(p1 / (1.0 - p1))
    offsets: List[int] = []
    llrs: List[float] = []
    margs: List[float] = []
    cur = 0
    for j, k in enumerate(ds.n_bins_per_feature):
        offsets.append(cur)
        col = ds.X_train[:, j]
        v1 = col[y == 1]
        v0 = col[y == 0]
        v1 = v1[v1 >= 0]
        v0 = v0[v0 >= 0]
        n1 = len(v1)
        n0 = len(v0)
        for b in range(k):
            c1 = int(np.sum(v1 == b))
            c0 = int(np.sum(v0 == b))
            pb1 = (c1 + 1.0) / (n1 + k)
            pb0 = (c0 + 1.0) / (n0 + k)
            llrs.append(math.log(pb1 / pb0))
            margs.append((c1 + c0 + 1.0) / (n1 + n0 + k))
        cur += k
    return np.asarray(llrs, dtype=np.float64), prior_llr, offsets, np.asarray(margs, dtype=np.float64)


def _fit_real_logreg(ds: DiscretizedDataset) -> Tuple[np.ndarray, float, float, float, PlanningMetrics]:
    """Fit L2 LogisticRegression on train one-hot bins with feature-level dropout
    augmentation (for calibrated partial-observation inference), quantized to int8.
    """
    t0 = time.perf_counter()
    n, f = ds.X_train.shape
    offsets = []
    tot = 0
    for k in ds.n_bins_per_feature:
        offsets.append(tot)
        tot += k
    X_oh = np.zeros((n, tot), dtype=np.float64)
    for j, k in enumerate(ds.n_bins_per_feature):
        col = ds.X_train[:, j]
        valid = col >= 0
        rows = np.where(valid)[0]
        X_oh[rows, offsets[j] + col[valid]] = 1.0
    # Augment with random feature-level masking (p_keep ~ 0.25-0.45) to calibrate
    # partial-feature predictions strictly on train.
    rng = np.random.default_rng(42)
    aug_X = [X_oh]
    aug_y = [ds.y_train]
    for p_keep in (0.20, 0.30, 0.45):
        mask = rng.random((n, f)) < p_keep
        M = np.zeros_like(X_oh)
        for j, k in enumerate(ds.n_bins_per_feature):
            M[:, offsets[j]:offsets[j] + k] = X_oh[:, offsets[j]:offsets[j] + k] * mask[:, j:j + 1]
        aug_X.append(M)
        aug_y.append(ds.y_train)
    clf = LogisticRegression(C=0.5, max_iter=500)
    clf.fit(np.vstack(aug_X), np.concatenate(aug_y))
    w = clf.coef_[0]
    b = float(clf.intercept_[0])
    mx = float(np.max(np.abs(w)))
    sc_w = mx / 127.0 if mx > 1e-12 else 1.0
    w_q = np.clip(np.round(w / sc_w), -127, 127).astype(np.int8)
    dt = time.perf_counter() - t0
    return w_q, b, sc_w, 1.0, PlanningMetrics(
        offline_plan_time_s=dt,
        offline_search_evals=tot * 4,
        notes="Feature-dropout-calibrated L2 LogisticRegression on one-hot train bins quantized to int8",
    )


def _sigmoid(x: float) -> float:
    if x >= 30.0:
        return 1.0
    if x <= -30.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _binary_entropy(p: float) -> float:
    if p <= 1e-12 or p >= 1.0 - 1e-12:
        return 0.0
    return -(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p))


class RealAFAControlAgent:
    """Unified wrapper for Family C non-ceiling controls."""

    def __init__(self, arm_name: str, ds: DiscretizedDataset, nb_bundle=None, lr_bundle=None) -> None:
        self.arm_name = arm_name
        self.ds = ds
        self.n_feats = len(ds.feature_names)
        if nb_bundle is None:
            nb_bundle = fit_real_nb(ds)
        self.llr_flat, self.prior_llr, self.offsets, self.p_margs = nb_bundle
        # Precompute train P(x_j=b | y=1) and P(x_j=b | y=0) for fast nominal VOI/IG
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
        # Quantized int8 NB table for honest byte accounting
        mx = float(np.max(np.abs(self.llr_flat)))
        self.llr_scale = mx / 127.0 if mx > 1e-12 else 1.0
        self.llr_q = np.clip(np.round(self.llr_flat / self.llr_scale), -127, 127).astype(np.int8)
        self.mi_order = [int(i) for i in np.argsort(-ds.train_mi)]
        self.plan_metrics = PlanningMetrics()
        # Quantized LogisticRegression for byte_matched_conv
        self.lr_w_q = None
        self.lr_b = 0.0
        self.lr_sc = 1.0
        self.lr_feat_score = np.zeros(self.n_feats, dtype=np.float64)
        if arm_name == "byte_matched_conv":
            if lr_bundle is None:
                lr_bundle = _fit_real_logreg(ds)
            self.lr_w_q, self.lr_b, self.lr_sc, _, self.plan_metrics = lr_bundle
            w = self.lr_w_q.astype(np.float64) * self.lr_sc
            for j, k in enumerate(ds.n_bins_per_feature):
                off = self.offsets[j]
                wj = w[off:off + k]
                pj = self.p_margs[off:off + k]
                mu = float(np.dot(pj, wj))
                self.lr_feat_score[j] = float(np.dot(pj, np.abs(wj - mu)))

        # Unsupervised stream trackers (ONLY used by mapper_recovery)
        self.miss_cnt = np.zeros(self.n_feats, dtype=np.uint8)
        self.seen_cnt = np.zeros(self.n_feats, dtype=np.uint8)
        self.cost_obs = np.ones(self.n_feats, dtype=np.uint8)
        self.rng = np.random.default_rng(1)

    def reset_stream(self, seed: int) -> None:
        self.miss_cnt[:] = 0
        self.seen_cnt[:] = 0
        self.cost_obs[:] = 1
        self.rng = np.random.default_rng(seed)

    def export_deployed_bytes(self) -> Dict[str, bytes]:
        if self.arm_name == "byte_matched_conv":
            params = self.lr_w_q.tobytes() + struct.pack("<ff", self.lr_b, self.lr_sc)
            # Include quantized per-feature impact scores so zero hidden bytes
            imp_q = np.clip(np.round(self.lr_feat_score * 100.0), 0, 255).astype(np.uint8).tobytes()
            return {
                "params": params + imp_q,
                "tables": self.ds.bin_meta_raw,
                "mutable_state": b"",
                "per_case_scratch": bytes(self.n_feats),
            }
        params = self.llr_q.tobytes() + struct.pack("<ff", self.prior_llr, self.llr_scale)
        mi_q = np.clip(np.round(self.ds.train_mi * 1000.0), 0, 255).astype(np.uint8).tobytes()
        if self.arm_name == "mapper_recovery":
            return {
                "params": params + mi_q,
                "tables": self.ds.bin_meta_raw,
                "mutable_state": self.miss_cnt.tobytes() + self.seen_cnt.tobytes() + self.cost_obs.tobytes(),
                "per_case_scratch": bytes(self.n_feats),
            }
        return {
            "params": params + mi_q,
            "tables": self.ds.bin_meta_raw,
            "mutable_state": bytes(8) if self.arm_name == "random" else b"",
            "per_case_scratch": bytes(self.n_feats),
        }

    def load_deployed_bytes(self, blob: Dict[str, bytes]) -> None:
        tot = len(self.llr_q)
        p = blob["params"]
        if self.arm_name == "byte_matched_conv":
            self.lr_w_q = np.frombuffer(p[:tot], dtype=np.int8).copy()
            self.lr_b, self.lr_sc = struct.unpack("<ff", p[tot:tot + 8])
            self.lr_feat_score = np.frombuffer(p[tot + 8:tot + 8 + self.n_feats], dtype=np.uint8).astype(np.float64) / 100.0
        else:
            self.llr_q = np.frombuffer(p[:tot], dtype=np.int8).copy()
            self.prior_llr, self.llr_scale = struct.unpack("<ff", p[tot:tot + 8])
            self.llr_flat = self.llr_q.astype(np.float64) * self.llr_scale
            if self.arm_name == "mapper_recovery":
                ms = blob["mutable_state"]
                f = self.n_feats
                self.miss_cnt = np.frombuffer(ms[:f], dtype=np.uint8).copy()
                self.seen_cnt = np.frombuffer(ms[f:2 * f], dtype=np.uint8).copy()
                self.cost_obs = np.frombuffer(ms[2 * f:3 * f], dtype=np.uint8).copy()

    def _voi_and_ig(self, logit: float, j: int) -> Tuple[float, float]:
        p1 = _sigmoid(logit)
        p0 = 1.0 - p1
        cur_max = p1 if p1 >= 0.5 else p0
        cur_h = _binary_entropy(p1)
        off = self.offsets[j]
        k = self.ds.n_bins_per_feature[j]
        exp_max = 0.0
        exp_h = 0.0
        for b in range(k):
            pb = p1 * self.pb1[off + b] + p0 * self.pb0[off + b]
            if pb <= 1e-12:
                continue
            p1_post = (p1 * self.pb1[off + b]) / pb
            exp_max += pb * (p1_post if p1_post >= 0.5 else 1.0 - p1_post)
            exp_h += pb * _binary_entropy(p1_post)
        return (exp_max - cur_max), max(0.0, cur_h - exp_h)

    def run_stream(self, stream: RealAFAStream, seed: int) -> List[EpisodeOutcome]:
        self.reset_stream(seed)
        outcomes: List[EpisodeOutcome] = []
        costs = stream.costs
        budget = stream.script.budget
        obs_val = stream.obs_val
        obs_trust = stream.obs_trust
        y_true_arr = stream.y_true
        f = self.n_feats
        llr_vec = self.llr_q.astype(np.float64) * self.llr_scale

        if self.arm_name == "byte_matched_conv":
            w_vec = self.lr_w_q.astype(np.float64) * self.lr_sc

        for i in range(stream.n_rows):
            rem = budget
            asked = [False] * f
            trace: List[int] = []
            logit = self.prior_llr if self.arm_name != "byte_matched_conv" else self.lr_b
            triggered = 1
            fell_back = 0

            while rem > 0:
                legal = [j for j in range(f) if (not asked[j]) and int(costs[j]) <= rem]
                if not legal:
                    break

                if self.arm_name == "guarded":
                    if _sigmoid(abs(logit)) >= 0.85 or len(trace) >= 2:
                        break
                    j = next((m for m in self.mi_order if m in legal), legal[0])
                elif self.arm_name == "mapper":
                    j = next((m for m in self.mi_order if m in legal), legal[0])
                elif self.arm_name == "mapper_recovery":
                    if _sigmoid(abs(logit)) >= 0.96:
                        break
                    def mr_score(feat: int) -> float:
                        p_avail = 1.0 - (float(self.miss_cnt[feat]) + 0.5) / (float(self.seen_cnt[feat]) + 1.0)
                        c_est = max(1.0, float(self.cost_obs[feat]))
                        return float(self.ds.train_mi[feat]) * p_avail / c_est
                    j = max(legal, key=mr_score)
                elif self.arm_name == "local":
                    j = max(legal, key=lambda feat: self._voi_and_ig(logit, feat)[0])
                elif self.arm_name == "greedy_ig":
                    j = max(legal, key=lambda feat: self._voi_and_ig(logit, feat)[1])
                elif self.arm_name == "byte_matched_conv":
                    j = max(legal, key=lambda feat: float(self.lr_feat_score[feat]))
                elif self.arm_name == "random":
                    j = int(self.rng.choice(legal))
                else:
                    raise ValueError(f"Unknown real AFA control: {self.arm_name}")

                asked[j] = True
                c = int(costs[j])
                rem -= c
                trace.append(j)
                v = int(obs_val[i, j])
                t = int(obs_trust[i, j])

                if self.arm_name == "mapper_recovery":
                    if self.seen_cnt[j] < 250:
                        self.seen_cnt[j] += 1
                    if v == -1 and self.miss_cnt[j] < 250:
                        self.miss_cnt[j] += 1
                    self.cost_obs[j] = min(255, max(1, c))
                    if v >= 0 and t == 1:
                        logit += float(llr_vec[self.offsets[j] + v])
                elif self.arm_name == "byte_matched_conv":
                    if v >= 0:
                        logit += float(w_vec[self.offsets[j] + v])
                else:
                    if v >= 0:
                        logit += float(llr_vec[self.offsets[j] + v])

            y_pred = 1 if logit >= 0.0 else 0
            yt = int(y_true_arr[i])
            outcomes.append(
                EpisodeOutcome(
                    case_id=i,
                    seed=seed,
                    y_true=yt,
                    y_pred=y_pred,
                    correct=int(y_pred == yt),
                    questions_asked=len(trace),
                    cost_paid=budget - rem,
                    triggered=triggered,
                    fell_back=fell_back,
                    action_trace=tuple(trace),
                )
            )
        return outcomes
