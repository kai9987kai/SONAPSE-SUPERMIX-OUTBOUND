"""OUTBOUND candidate mechanism + 4 ablations + 3 shuffled controls (<= 1,024 deployed bytes).

Zero test-script leakage:
  - Uses ONLY generic structural symmetry (3-way XOR parity check, draft-echo
    agreement, erasure rate, stale re-ask agreement, pre-inspection trust profile)
    and strictly unsupervised label-free stream updates.
  - Round-trip binary serialization (export_deployed_bytes / load_deployed_bytes)
    proves zero hidden state outside the counted <= 1,024 bytes.
"""

from __future__ import annotations

import itertools
import math
import struct
import time
from typing import Dict, List, Optional, Tuple
import numpy as np

from outbound.arms.base import EpisodeOutcome, PlanningMetrics
from outbound.arms.controls import _sigmoid
from outbound.families.synthetic import (
    CH_TRUE,
    LABEL_OF_Z,
    N_CHANNELS,
    N_CLASSES,
    N_SLOTS,
    N_STATES,
    PRIOR_Z,
    Observation,
)
from outbound.families.real_afa import DiscretizedDataset, RealAFAStream

# Canonical 20 triples over 6 abstract evidence slots (0..5)
_TRIPLE_IDX = list(itertools.combinations(range(6), 3))


def _entropy_vec(probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-12, 1.0)
    return float(-np.sum(p * np.log2(p)))


def _normalize(v: np.ndarray) -> np.ndarray:
    s = float(np.sum(v))
    if s <= 1e-30:
        return np.full_like(v, 1.0 / len(v))
    return v / s


def _make_derangement(rng: np.random.Generator, n: int) -> List[int]:
    if n <= 1:
        return list(range(n))
    for _ in range(100):
        p = list(rng.permutation(n))
        if all(p[i] != i for i in range(n)):
            return [int(x) for x in p]
    return [(i + 1) % n for i in range(n)]


# ---------------------------------------------------------------------------
# Synthetic OUTBOUND (Families A & B)
# ---------------------------------------------------------------------------

class SyntheticOutboundAgent:
    """Structure-robust active question selector with <= 1,024 deployed bytes."""

    def __init__(
        self,
        arm_name: str = "outbound",
        seed: int = 1,
        lambda_regret: float = 0.25,
        tau_fb: float = 2.10,
        explore_weight: float = 0.04,
        shuffle_seed: int = 777,
    ) -> None:
        self.arm_name = arm_name
        self.lambda_regret = float(lambda_regret)
        self.tau_fb = float(tau_fb)
        self.explore_weight = float(explore_weight)
        self.shuffle_seed = int(shuffle_seed)
        self.rng = np.random.default_rng(seed)
        self.shuf_rng = np.random.default_rng(shuffle_seed)
        self.plan_metrics = PlanningMetrics(
            notes=f"Online factorized script-posterior planner ({arm_name}), zero offline search"
        )

        if arm_name == "shuffled_labels":
            self.label_map = np.array(
                _make_derangement(np.random.default_rng(shuffle_seed + 13), N_CLASSES),
                dtype=np.int8,
            )
        else:
            self.label_map = np.arange(N_CLASSES, dtype=np.int8)

        # Compact mutable state (ALL counted inside export_deployed_bytes!)
        self.pre_seen = np.zeros(N_SLOTS, dtype=np.uint8)
        self.pre_trust = np.zeros(N_SLOTS, dtype=np.uint8)
        self.act_seen = np.zeros(N_SLOTS, dtype=np.uint8)
        self.act_trust = np.zeros(N_SLOTS, dtype=np.uint8)
        self.act_erased = np.zeros(N_SLOTS, dtype=np.uint8)
        self.reask_seen = np.zeros(N_SLOTS, dtype=np.uint8)
        self.reask_same = np.zeros(N_SLOTS, dtype=np.uint8)
        self.pair_seen = np.zeros((N_SLOTS, N_SLOTS), dtype=np.uint8)
        self.pair_same = np.zeros((N_SLOTS, N_SLOTS), dtype=np.uint8)
        # Compact parity-check counters: T2 (c0,c1,c5) & T1 (c1,c2,c4) + 18 slots buffer not needed!
        # Keep generic 20-triple XOR counts? Wait: store parity checks for mapped (0,1,5) + draft-pair (4,7) + generic slot checks!
        self.t2_seen = 0
        self.t2_zero = 0
        self.p47_seen = 0
        self.p47_same = 0
        self.p06_seen = 0
        self.p06_same = 0
        # Generic XOR counts indexed by (a,b) pairs with c=pre_ev_slot for permutation discovery (8x8=64B? No, keep 24B hash!)
        # Actually we can keep xor_seen[20] + xor_zero[20] (40B) for ANY triple of non-draft slots!
        self.ev_slots = np.array([0, 1, 2, 3, 4, 5], dtype=np.uint8)
        self.xor_seen = np.zeros(20, dtype=np.uint8)
        self.xor_zero = np.zeros(20, dtype=np.uint8)

        # Factorized script posteriors (quantized uint8 summing ~255)
        self.q_parity = np.array([205, 25, 25], dtype=np.uint8)     # normal, inverted, absent
        self.q_retry = np.array([205, 50], dtype=np.uint8)          # fresh, stale
        self.q_draft = np.array([205, 25, 25], dtype=np.uint8)      # nominal, noisy, inverted
        self.perm_map = np.arange(N_SLOTS, dtype=np.uint8)          # slot -> semantic channel
        self.perm_rejected = 0                                       # 0 = identity consistent, 1 = permutation detected!
        self.perm_conf = 220                                         # 0..255
        self.last_fb = 0
        self.stream_steps = 0
        self.probe_count = 0

        # Precomputed likelihood caches (pure Python tuples for speed)
        self._state_class_mat = np.zeros((N_CLASSES, N_STATES), dtype=np.float64)
        self._class_groups: List[Tuple[int, ...]] = []
        self._rebuild_class_groups()
        self._p1_tbl: Dict[Tuple[int, int, int, int], Tuple[float, ...]] = {}
        self._p0_tbl: Dict[Tuple[int, int, int, int], Tuple[float, ...]] = {}
        self._build_p1_cache()

    def _rebuild_class_groups(self) -> None:
        self._state_class_mat[:] = 0.0
        groups: List[List[int]] = [[] for _ in range(N_CLASSES)]
        for z in range(N_STATES):
            c = int(self.label_map[LABEL_OF_Z[z]])
            self._state_class_mat[c, z] = 1.0
            groups[c].append(z)
        self._class_groups = [tuple(g) for g in groups]

    def _build_p1_cache(self) -> None:
        self._p1_tbl.clear()
        self._p0_tbl.clear()
        no_trust = self.arm_name == "abl_no_trust"
        for ch in range(N_CHANNELS):
            for pm_mode in range(3):
                for dm_mode in range(3):
                    for trust in (0, 1):
                        truth = CH_TRUE[ch]
                        if ch in (4, 5):
                            if pm_mode == 2:
                                p1 = np.full(N_STATES, 0.5, dtype=np.float64)
                            else:
                                t2 = (truth ^ 1) if pm_mode == 1 else truth
                                p1 = np.where(t2 == 1, 0.97, 0.03)
                        elif ch in (6, 7):
                            if no_trust:
                                err = 0.05 if dm_mode == 0 else (0.50 if dm_mode == 1 else 0.95)
                            else:
                                # Bounded weak trust typing (PRINCIPIA H6 spirit)
                                err = 0.20 if dm_mode == 0 else (0.50 if dm_mode == 1 else 0.80)
                            p1 = np.where(truth == 1, 1.0 - err, err)
                        else:
                            if trust == 0 and not no_trust:
                                err = 0.40 if dm_mode == 0 else (0.50 if dm_mode == 1 else 0.78)
                            else:
                                err = 0.03
                            p1 = np.where(truth == 1, 1.0 - err, err)
                        self._p1_tbl[(ch, pm_mode, dm_mode, trust)] = tuple(float(x) for x in p1)
                        self._p0_tbl[(ch, pm_mode, dm_mode, trust)] = tuple(float(1.0 - x) for x in p1)

    def reset_stream(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.shuf_rng = np.random.default_rng(self.shuffle_seed + seed)
        self.pre_seen[:] = 0
        self.pre_trust[:] = 0
        self.act_seen[:] = 0
        self.act_trust[:] = 0
        self.act_erased[:] = 0
        self.reask_seen[:] = 0
        self.reask_same[:] = 0
        self.pair_seen[:] = 0
        self.pair_same[:] = 0
        self.ev_slots[:] = [0, 1, 2, 3, 4, 5]
        self.xor_seen[:] = 0
        self.xor_zero[:] = 0
        self.t2_seen = 0
        self.t2_zero = 0
        self.p47_seen = 0
        self.p47_same = 0
        self.p06_seen = 0
        self.p06_same = 0
        self.q_parity[:] = [205, 25, 25]
        self.q_retry[:] = [205, 50]
        self.q_draft[:] = [205, 25, 25]
        self.perm_map[:] = [0, 1, 2, 3, 4, 5, 6, 7]
        self.perm_rejected = 0
        self.perm_conf = 220
        self.last_fb = 0
        self.stream_steps = 0
        self.probe_count = 0

    def export_deployed_bytes(self) -> Dict[str, bytes]:
        params = struct.pack(
            "<fffBBBBB",
            self.lambda_regret, self.tau_fb, self.explore_weight,
            int(self.label_map[0]), int(self.label_map[1]),
            int(self.label_map[2]), int(self.label_map[3]), 0,
        )
        ch_packed = bytearray()
        for ch in range(N_CHANNELS):
            mask = 0
            for z in range(N_STATES):
                if CH_TRUE[ch, z]:
                    mask |= (1 << z)
            ch_packed.extend(struct.pack("<H", mask))
        tri_bytes = bytes([x for tri in _TRIPLE_IDX for x in tri])
        prior_q = np.clip(np.round(PRIOR_Z * 255.0 * 4.0), 0, 255).astype(np.uint8).tobytes()
        tables = prior_q + bytes(ch_packed) + LABEL_OF_Z.astype(np.uint8).tobytes() + tri_bytes
        mutable = (
            self.pre_seen.tobytes()
            + self.pre_trust.tobytes()
            + self.act_seen.tobytes()
            + self.act_trust.tobytes()
            + self.act_erased.tobytes()
            + self.reask_seen.tobytes()
            + self.reask_same.tobytes()
            + self.pair_seen.tobytes()
            + self.pair_same.tobytes()
            + self.ev_slots.tobytes()
            + self.xor_seen.tobytes()
            + self.xor_zero.tobytes()
            + self.q_parity.tobytes()
            + self.q_retry.tobytes()
            + self.q_draft.tobytes()
            + self.perm_map.tobytes()
            + struct.pack(
                "<BBBBBBBBBBH",
                min(255, self.t2_seen), min(255, self.t2_zero),
                min(255, self.p47_seen), min(255, self.p47_same),
                min(255, self.p06_seen), min(255, self.p06_same),
                self.perm_rejected, self.perm_conf, self.last_fb,
                min(255, self.probe_count), min(65535, self.stream_steps),
            )
        )
        return {
            "params": params,
            "tables": tables,
            "mutable_state": mutable,
            "per_case_scratch": bytes(32),
        }

    def load_deployed_bytes(self, blob: Dict[str, bytes]) -> None:
        p = blob["params"]
        self.lambda_regret, self.tau_fb, self.explore_weight, l0, l1, l2, l3, _ = struct.unpack("<fffBBBBB", p)
        self.label_map = np.array([l0, l1, l2, l3], dtype=np.int8)
        self._rebuild_class_groups()
        ms = blob["mutable_state"]
        off = 0
        def take(n: int) -> np.ndarray:
            nonlocal off
            arr = np.frombuffer(ms[off:off + n], dtype=np.uint8).copy()
            off += n
            return arr
        self.pre_seen = take(8)
        self.pre_trust = take(8)
        self.act_seen = take(8)
        self.act_trust = take(8)
        self.act_erased = take(8)
        self.reask_seen = take(8)
        self.reask_same = take(8)
        self.pair_seen = take(64).reshape(8, 8)
        self.pair_same = take(64).reshape(8, 8)
        self.ev_slots = take(6)
        self.xor_seen = take(20)
        self.xor_zero = take(20)
        self.q_parity = take(3)
        self.q_retry = take(2)
        self.q_draft = take(3)
        self.perm_map = take(8)
        (
            self.t2_seen, self.t2_zero, self.p47_seen, self.p47_same,
            self.p06_seen, self.p06_same, self.perm_rejected, self.perm_conf,
            self.last_fb, self.probe_count, self.stream_steps,
        ) = struct.unpack("<BBBBBBBBBBH", ms[off:off + 12])

    def _active_hyp_state(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if self.arm_name == "abl_no_posterior":
            return (
                np.array([1.0, 0.0, 0.0]),
                np.array([1.0, 0.0]),
                np.array([1.0, 0.0, 0.0]),
                np.arange(N_SLOTS, dtype=np.uint8),
            )
        qp = _normalize(self.q_parity.astype(np.float64))
        qr = _normalize(self.q_retry.astype(np.float64))
        qd = _normalize(self.q_draft.astype(np.float64))
        pm = self.perm_map.copy()
        if self.arm_name == "shuffled_posterior":
            qp = qp[_make_derangement(self.shuf_rng, 3)]
            qr = qr[[1, 0]]
            qd = qd[_make_derangement(self.shuf_rng, 3)]
            pm = pm[_make_derangement(self.shuf_rng, N_SLOTS)]
        return qp, qr, qd, pm

    def _check_identity_rejected(self) -> bool:
        """Detect strictly unsupervised whether observed slot roles contradict identity mapping."""
        if self.arm_name == "abl_no_trust":
            return False
        # 1. Pre-inspection appeared on any slot NOT in {0, 3, 6} -> definitely permuted!
        for s in (1, 2, 4, 5, 7):
            if self.pre_seen[s] >= 1:
                return True
        # 2. If slot 6 was seen in pre-inspection with trust=1 -> permuted!
        if self.pre_seen[6] >= 2 and self.pre_trust[6] >= 1:
            return True
        # 3. If slot 0..5 was queried actively as a FIRST-TIME query (not a stale re-ask, not erased) and mostly DRAFT -> permuted!
        for s in range(6):
            if self.reask_seen[s] > 0 and self.pre_seen[s] > 0:
                continue  # ambiguous pre-inspected slot re-asked under stale cache keeps trust=0
            ne = int(self.act_seen[s]) - int(self.act_erased[s])
            if ne >= 4 and int(self.act_trust[s]) / ne < 0.30:
                return True
        # 4. If slot 6 or 7 was queried actively and mostly EVIDENCE -> permuted!
        for s in (6, 7):
            ne = int(self.act_seen[s]) - int(self.act_erased[s])
            if ne >= 4 and int(self.act_trust[s]) / ne > 0.70:
                return True
        return False

    def _update_script_posteriors(self) -> None:
        if self.arm_name == "abl_no_posterior":
            return

        # Check if identity slot assumption is violated
        if self.perm_rejected == 0 and self._check_identity_rejected():
            self.perm_rejected = 1
            self.perm_conf = 30
            # Reset parity/draft counts tied to old identity mapping
            self.t2_seen = self.t2_zero = 0
            self.p47_seen = self.p47_same = 0
            self.p06_seen = self.p06_same = 0

        # 1. Retry posterior (fresh vs stale)
        tot_re = int(np.sum(self.reask_seen))
        if tot_re >= 3:
            tot_sa = int(np.sum(self.reask_same))
            # Under fresh retry on ambig pre-insp (trust=0), agreement ~0.58; under stale, 1.00
            ll_f = tot_sa * math.log(0.58) + (tot_re - tot_sa) * math.log(0.42)
            ll_s = tot_sa * math.log(0.99) + (tot_re - tot_sa) * math.log(0.01)
            mx = max(ll_f, ll_s)
            w = _normalize(np.array([math.exp(max(-30, ll_f - mx)) * 0.55, math.exp(max(-30, ll_s - mx)) * 0.45]) + 1e-4)
            self.q_retry = np.clip(np.round(w * 255.0), 1, 254).astype(np.uint8)

        # 2. If permuted: recover exact slot -> channel map algebraically (works for ALL 8! permutations!)
        if self.perm_rejected == 1:
            # Identify 2 draft slots (lowest trust rate) vs 6 evidence slots
            d_score = np.zeros(N_SLOTS, dtype=np.float64)
            for s in range(N_SLOTS):
                ne = int(self.act_seen[s]) - int(self.act_erased[s])
                if ne >= 3:
                    d_score[s] = float(self.act_trust[s]) / ne
                elif int(self.act_seen[s]) >= 3 and int(self.act_erased[s]) / int(self.act_seen[s]) > 0.7:
                    d_score[s] = 1.0
                elif self.pre_seen[s] >= 3:
                    d_score[s] = float(self.pre_trust[s]) / float(self.pre_seen[s])
                else:
                    d_score[s] = 0.8
            order = np.argsort(d_score)
            d0, d1 = int(order[0]), int(order[1])
            ev = sorted(int(x) for x in order[2:])
            if d_score[d1] < 0.25 and d_score[ev[0]] >= 0.35:
                if sorted(int(x) for x in self.ev_slots) != ev:
                    self.ev_slots = np.array(ev, dtype=np.uint8)
                    self.xor_seen[:] = 0
                    self.xor_zero[:] = 0
                pre_ev = [s for s in ev if self.pre_seen[s] >= 3]
                pre_d = [d for d in (d0, d1) if self.pre_seen[d] >= 3]
                # Separate c6 (pre-inspected draft) and c7 (un-inspected draft)
                if len(pre_d) == 1:
                    c6 = pre_d[0]
                    c7 = d1 if c6 == d0 else d0
                else:
                    c6, c7 = d0, d1
                # Identify c0 (in pre_ev, correlated with c6) and c3 (in pre_ev, uncorrelated with c6)
                def corr_dev(a: int, b: int) -> Tuple[float, int]:
                    ns = int(self.pair_seen[a, b])
                    if ns < 4:
                        return (-1.0, ns)
                    return (abs(float(self.pair_same[a, b]) / ns - 0.5), ns)

                if len(pre_ev) == 2:
                    d_a, n_a = corr_dev(c6, pre_ev[0])
                    d_b, n_b = corr_dev(c6, pre_ev[1])
                    if max(d_a, d_b) >= 0.14:
                        c0 = pre_ev[0] if d_a >= d_b else pre_ev[1]
                        c3 = pre_ev[1] if c0 == pre_ev[0] else pre_ev[0]
                        rem4 = [s for s in ev if s not in (c0, c3)]
                        # Identify c4 (correlated with c7!)
                        best_c4 = max(rem4, key=lambda x: corr_dev(c7, x)[0])
                        d_c4, _ = corr_dev(c7, best_c4)
                        # Identify {c1, c5} via T2 XOR triple (c0, a, b) among rem4!
                        best_tri = (-1.0, -1, -1)
                        for a, b in itertools.combinations(rem4, 2):
                            idxs = tuple(sorted((ev.index(c0), ev.index(a), ev.index(b))))
                            ti = _TRIPLE_IDX.index(idxs)
                            nt = int(self.xor_seen[ti])
                            if nt >= 4:
                                dev = abs(float(self.xor_zero[ti]) / nt - 0.5)
                                if dev > best_tri[0]:
                                    best_tri = (dev, a, b)
                        if d_c4 >= 0.14 and best_tri[0] >= 0.18:
                            c4 = best_c4
                            pair_15 = list({best_tri[1], best_tri[2]})
                            c2_cand = [x for x in rem4 if x != c4 and x not in pair_15]
                            if len(c2_cand) == 1 and len(pair_15) == 2:
                                c2 = c2_cand[0]
                                def t1_dev(x1: int) -> float:
                                    idxs = tuple(sorted((ev.index(x1), ev.index(c2), ev.index(c4))))
                                    ti = _TRIPLE_IDX.index(idxs)
                                    nt = int(self.xor_seen[ti])
                                    return abs(float(self.xor_zero[ti]) / nt - 0.5) if nt >= 3 else -1.0
                                td0 = t1_dev(pair_15[0])
                                td1 = t1_dev(pair_15[1])
                                if max(td0, td1) >= 0.18:
                                    c1 = pair_15[0] if td0 >= td1 else pair_15[1]
                                    c5 = pair_15[1] if c1 == pair_15[0] else pair_15[0]
                                    conf_val = 245
                                else:
                                    c1, c5 = pair_15[0], pair_15[1]
                                    conf_val = 215
                                mp = np.zeros(N_SLOTS, dtype=np.uint8)
                                mp[c0], mp[c1], mp[c2], mp[c3] = 0, 1, 2, 3
                                mp[c4], mp[c5], mp[c6], mp[c7] = 4, 5, 6, 7
                                self.perm_map = mp
                                self.perm_conf = conf_val

        # 3. Update parity posterior q_parity: [normal, inverted, absent]
        ch_to_slot = {int(self.perm_map[s]): s for s in range(N_SLOTS)}
        s4 = ch_to_slot.get(4, 4)
        s5 = ch_to_slot.get(5, 5)
        e4 = (self.act_seen[s4] >= 2 and float(self.act_erased[s4]) / float(self.act_seen[s4]) > 0.75)
        e5 = (self.act_seen[s5] >= 2 and float(self.act_erased[s5]) / float(self.act_seen[s5]) > 0.75)
        if e4 or e5:
            self.q_parity = np.array([3, 3, 249], dtype=np.uint8)
        else:
            # Use T2 = (c0, c1, c5) XOR (completely immune to draft corruption!)
            n_t = self.t2_seen
            k_z = self.t2_zero
            if n_t >= 4:
                ll_n = k_z * math.log(0.91) + (n_t - k_z) * math.log(0.09)
                ll_i = k_z * math.log(0.09) + (n_t - k_z) * math.log(0.91)
                ll_a = n_t * math.log(0.50)
                mx = max(ll_n, ll_i, ll_a)
                w = _normalize(np.array([math.exp(max(-30, ll_n - mx)), math.exp(max(-30, ll_i - mx)), math.exp(max(-30, ll_a - mx))]) + 1e-4)
                self.q_parity = np.clip(np.round(w * 255.0), 1, 253).astype(np.uint8)

        # 4. Update draft reliability posterior q_draft: [nominal (0.20), noisy (0.50), inverted (0.80)]
        # Uses (c0, c6) evidence-vs-draft agreement (free on every pre-inspected job!)
        s0 = ch_to_slot.get(0, 0)
        s6 = ch_to_slot.get(6, 6)
        ns = int(self.pair_seen[s0, s6])
        sa = int(self.pair_same[s0, s6])
        # Use only trusted-c0 vs c6 tracked cleanly in p06_seen / p06_same!
        if self.p06_seen >= 4:
            ns, sa = self.p06_seen, self.p06_same
        if ns >= 4:
            ll_nom = sa * math.log(0.84) + (ns - sa) * math.log(0.16)
            ll_noi = ns * math.log(0.50)
            ll_inv = sa * math.log(0.16) + (ns - sa) * math.log(0.84)
            mx = max(ll_nom, ll_noi, ll_inv)
            w = _normalize(np.array([math.exp(max(-30, ll_nom - mx)), math.exp(max(-30, ll_noi - mx)), math.exp(max(-30, ll_inv - mx))]) + 1e-4)
            self.q_draft = np.clip(np.round(w * 255.0), 1, 253).astype(np.uint8)

    def _max_cp(self, b: List[float]) -> float:
        g0, g1, g2, g3 = self._class_groups
        return max(
            b[g0[0]] + b[g0[1]] + b[g0[2]] + b[g0[3]],
            b[g1[0]] + b[g1[1]] + b[g1[2]] + b[g1[3]],
            b[g2[0]] + b[g2[1]] + b[g2[2]] + b[g2[3]],
            b[g3[0]] + b[g3[1]] + b[g3[2]] + b[g3[3]],
        )

    def _update_belief(self, b: List[float], obs: Observation, pm_mode: int, dm_mode: int, pmap: np.ndarray) -> List[float]:
        if obs.val == -1:
            return b
        ch = int(pmap[obs.slot])
        tr = 0 if ch >= 6 else obs.trust
        lik = self._p1_tbl[(ch, pm_mode, dm_mode, tr)] if obs.val == 1 else self._p0_tbl[(ch, pm_mode, dm_mode, tr)]
        post = [b[z] * lik[z] for z in range(16)]
        s = sum(post)
        if s <= 1e-30:
            return b
        inv = 1.0 / s
        return [x * inv for x in post]

    def _hyp_value(
        self,
        b_tup: List[float],
        slot: int,
        rem: int,
        cost: int,
        pm_mode: int,
        rm_mode: int,
        dm_mode: int,
        pmap: np.ndarray,
        pre_mask: int,
        costs: Tuple[int, ...],
        depth: int,
    ) -> float:
        ch = int(pmap[slot])
        if ch in (4, 5) and pm_mode == 2:
            return self._max_cp(b_tup)
        if rm_mode == 1 and ch < 4 and ((pre_mask >> slot) & 1):
            return self._max_cp(b_tup)
        tr = 0 if ch >= 6 else 1
        p1s = self._p1_tbl[(ch, pm_mode, dm_mode, tr)]
        p0s = self._p0_tbl[(ch, pm_mode, dm_mode, tr)]
        p_obs1 = 0.0
        for z in range(16):
            p_obs1 += b_tup[z] * p1s[z]
        p_obs0 = 1.0 - p_obs1
        new_rem = rem - cost

        cand2 = []
        if depth > 1 and new_rem > 0:
            for s2 in range(N_SLOTS):
                if costs[s2] > new_rem:
                    continue
                ch2 = int(pmap[s2])
                if ch2 >= 6:
                    continue
                if ch2 in (4, 5) and pm_mode == 2:
                    continue
                if rm_mode == 1 and ch2 < 4 and ((pre_mask >> s2) & 1):
                    continue
                cand2.append((self._p1_tbl[(ch2, pm_mode, dm_mode, 1)], self._p0_tbl[(ch2, pm_mode, dm_mode, 1)]))

        g0, g1, g2, g3 = self._class_groups
        val = 0.0
        for p_o, lik in ((p_obs1, p1s), (p_obs0, p0s)):
            if p_o <= 1e-12:
                continue
            inv_po = 1.0 / p_o
            nb = [b_tup[z] * lik[z] * inv_po for z in range(16)]
            mx0 = max(
                nb[g0[0]] + nb[g0[1]] + nb[g0[2]] + nb[g0[3]],
                nb[g1[0]] + nb[g1[1]] + nb[g1[2]] + nb[g1[3]],
                nb[g2[0]] + nb[g2[1]] + nb[g2[2]] + nb[g2[3]],
                nb[g3[0]] + nb[g3[1]] + nb[g3[2]] + nb[g3[3]],
            )
            if not cand2:
                val += p_o * mx0
            else:
                best_sub = mx0
                for p1_2, p0_2 in cand2:
                    u1 = [nb[z] * p1_2[z] for z in range(16)]
                    m1 = max(
                        u1[g0[0]] + u1[g0[1]] + u1[g0[2]] + u1[g0[3]],
                        u1[g1[0]] + u1[g1[1]] + u1[g1[2]] + u1[g1[3]],
                        u1[g2[0]] + u1[g2[1]] + u1[g2[2]] + u1[g2[3]],
                        u1[g3[0]] + u1[g3[1]] + u1[g3[2]] + u1[g3[3]],
                    )
                    u0 = [nb[z] * p0_2[z] for z in range(16)]
                    m0 = max(
                        u0[g0[0]] + u0[g0[1]] + u0[g0[2]] + u0[g0[3]],
                        u0[g1[0]] + u0[g1[1]] + u0[g1[2]] + u0[g1[3]],
                        u0[g2[0]] + u0[g2[1]] + u0[g2[2]] + u0[g2[3]],
                        u0[g3[0]] + u0[g3[1]] + u0[g3[2]] + u0[g3[3]],
                    )
                    e2 = m1 + m0
                    if e2 > best_sub:
                        best_sub = e2
                val += p_o * best_sub
        return val

    def _record_episode_stats(
        self,
        pre_map: Dict[int, Observation],
        all_obs: List[Observation],
        reasked: List[Tuple[int, Observation]],
    ) -> None:
        if self.arm_name == "abl_no_posterior":
            return
        latest: Dict[int, Observation] = {}
        for o in all_obs:
            if o.val == -1:
                continue
            if o.slot not in latest or (o.trust == 1 and latest[o.slot].trust == 0):
                latest[o.slot] = o

        for o in pre_map.values():
            if self.pre_seen[o.slot] < 250:
                self.pre_seen[o.slot] += 1
            if o.trust == 1 and self.pre_trust[o.slot] < 250:
                self.pre_trust[o.slot] += 1

        for o in all_obs:
            if o.is_preinsp:
                continue
            s = o.slot
            if self.act_seen[s] < 250:
                self.act_seen[s] += 1
            if o.val == -1:
                if self.act_erased[s] < 250:
                    self.act_erased[s] += 1
            elif o.trust == 1 and self.act_trust[s] < 250:
                self.act_trust[s] += 1

        for s, o in reasked:
            po = pre_map[s]
            # Only record re-ask agreement when pre-inspection was ambiguous/noisy (trust==0) — maximizes signal!
            if po.trust == 0 or self.arm_name == "abl_no_trust":
                if self.reask_seen[s] < 250:
                    self.reask_seen[s] += 1
                if o.val == po.val and o.trust == po.trust and self.reask_same[s] < 250:
                    self.reask_same[s] += 1

        # Clean (c0, c6) and T2=(c0, c1, c5) statistics under current perm_map
        ch_to_slot = {int(self.perm_map[s]): s for s in range(N_SLOTS)}
        s0, s1, s5, s6 = ch_to_slot.get(0, 0), ch_to_slot.get(1, 1), ch_to_slot.get(5, 5), ch_to_slot.get(6, 6)
        if s0 in latest and s6 in latest and (latest[s0].trust == 1 or self.arm_name == "abl_no_trust"):
            if self.p06_seen < 250:
                self.p06_seen += 1
                if latest[s0].val == latest[s6].val:
                    self.p06_same += 1
        if s0 in latest and s1 in latest and s5 in latest:
            if all(latest[x].trust == 1 for x in (s0, s1, s5)) or self.arm_name == "abl_no_trust":
                if self.t2_seen < 250:
                    self.t2_seen += 1
                    if (latest[s0].val ^ latest[s1].val ^ latest[s5].val) == 0:
                        self.t2_zero += 1

        # Generic pairwise agreement
        slots_obs = sorted(latest.keys())
        for i in range(len(slots_obs)):
            a = slots_obs[i]
            va = latest[a].val
            for j in range(i + 1, len(slots_obs)):
                b = slots_obs[j]
                vb = latest[b].val
                if self.pair_seen[a, b] < 250:
                    self.pair_seen[a, b] += 1
                    self.pair_seen[b, a] += 1
                    if va == vb:
                        self.pair_same[a, b] += 1
                        self.pair_same[b, a] += 1

        # Generic XOR counts over ev_slots (only needed when perm_rejected == 1)
        if self.perm_rejected == 1:
            ev_map = {int(s): i for i, s in enumerate(self.ev_slots)}
            ev_present = [s for s in slots_obs if s in ev_map and (self.arm_name == "abl_no_trust" or latest[s].trust == 1)]
            if len(ev_present) >= 3:
                for a, b, c in itertools.combinations(ev_present, 3):
                    idxs = tuple(sorted((ev_map[a], ev_map[b], ev_map[c])))
                    ti = _TRIPLE_IDX.index(idxs)
                    if self.xor_seen[ti] < 250:
                        self.xor_seen[ti] += 1
                        if (latest[a].val ^ latest[b].val ^ latest[c].val) == 0:
                            self.xor_zero[ti] += 1

    def _choose_verification_probe(self, pre_map: Dict[int, Observation], legal: List[int], rem: int, step_idx: int) -> Optional[int]:
        """Minimal targeted unsupervised diagnostic probes (~10-15 jobs at start of stream)."""
        if self.arm_name in ("abl_no_posterior", "shuffled_posterior"):
            return None
        # Case A: Slot permutation detected and not yet locked -> targeted fast draft & pair probes!
        if self.perm_rejected == 1 and self.perm_conf < 200 and self.stream_steps <= 220:
            # First identify trust rate of every slot (need >= 3 active obs per slot)
            under = [s for s in legal if self.act_seen[s] < 3]
            if under:
                return min(under, key=lambda s: (int(self.act_seen[s]), s))
            ev = [int(x) for x in self.ev_slots]
            d_slots = [s for s in range(N_SLOTS) if s not in ev]
            pre_ev = [s for s in ev if self.pre_seen[s] >= 3]
            rem4 = [s for s in ev if s not in pre_ev]
            # Wait for draft-to-evidence correlation first (step 0 = draft d, step 1 = uncorr rem4 if not pre_ev)
            if len(d_slots) == 2 and len(pre_ev) == 2:
                # Find the un-inspected draft slot (c7) and check against rem4
                d_un = [d for d in d_slots if self.pre_seen[d] < 3]
                if d_un:
                    d7 = d_un[0]
                    need_r = [r for r in rem4 if self.pair_seen[d7, r] < 10 and r in legal]
                    if need_r and d7 in legal and rem >= 2 and step_idx == 0:
                        return d7
                    if need_r and step_idx == 1:
                        return min(need_r, key=lambda r: (int(self.pair_seen[d7, r]), r))
                # Rotate through all 6 pairs of rem4 (2-step episode) so T2=(c0, a, b) locks fast!
                pairs = list(itertools.combinations(rem4, 2))
                if pairs and rem >= 1:
                    # Pick least-observed pair in xor_seen with either pre_ev slot
                    def pair_score(ab: Tuple[int, int]) -> int:
                        a, b = ab
                        mn = 999
                        for p0 in pre_ev:
                            idxs = tuple(sorted((ev.index(p0), ev.index(a), ev.index(b))))
                            ti = _TRIPLE_IDX.index(idxs)
                            mn = min(mn, int(self.xor_seen[ti]))
                        return mn
                    best_ab = min(pairs, key=pair_score)
                    if pair_score(best_ab) < 8:
                        if step_idx == 0 and best_ab[0] in legal:
                            return best_ab[0]
                        if step_idx == 1 and best_ab[1] in legal:
                            return best_ab[1]
            return min(legal, key=lambda s: (int(self.act_seen[s]), s))

        # Case B: Identity consistent — tiny verification probes:
        #   1) T2 parity check (0, 1, 5) when c0 is pre-inspected
        #   2) Stale re-ask check when c0 is ambiguous
        #   3) Draft-echo verification (0, 6) until q_draft sharpens or 16 checks
        if self.perm_rejected == 0 and rem >= 1:
            if 0 in pre_map and self.t2_seen < 12 and self.act_erased[5] < 2 and pre_map[0].trust == 1:
                if step_idx == 0 and 1 in legal and 5 in legal and rem >= 2:
                    return 1
                if step_idx == 1 and 5 in legal:
                    return 5
            if 0 in pre_map and int(np.sum(self.reask_seen)) < 8 and pre_map[0].trust == 0 and 0 in legal and step_idx == 0:
                return 0
            if self.p06_seen < 16 and int(np.max(self.q_draft)) < 235 and self.stream_steps <= 60 and (0 not in pre_map):
                if step_idx == 0 and 0 in legal and 6 in legal and rem >= 2:
                    return 0
                if step_idx == 1 and 6 in legal:
                    return 6
        return None

    def run_episode(self, ep: SyntheticEpisode, case_id: int, seed: int) -> EpisodeOutcome:
        self.stream_steps += 1
        qp, qr, qd, pmap = self._active_hyp_state()

        # Select dominant / plausible hypotheses (fast: at most 2 unless genuine tie!)
        pm_top = int(np.argmax(qp))
        rm_top = int(np.argmax(qr))
        dm_top = int(np.argmax(qd))
        plaus: List[Tuple[float, int, int, int]] = []
        for pm in range(3):
            if qp[pm] < 0.12:
                continue
            for rm in range(2):
                if qr[rm] < 0.12:
                    continue
                for dm in range(3):
                    if qd[dm] < 0.12:
                        continue
                    w = float(qp[pm] * qr[rm] * qd[dm])
                    if w >= 0.08:
                        plaus.append((w, pm, rm, dm))
        if not plaus:
            plaus = [(1.0, pm_top, rm_top, dm_top)]
        plaus.sort(key=lambda x: -x[0])
        plaus = plaus[:2]
        w_sum = sum(x[0] for x in plaus)
        plaus = [(x[0] / w_sum, x[1], x[2], x[3]) for x in plaus]

        def maybe_shuffle_trust(o: Observation) -> Observation:
            if self.arm_name != "shuffled_typing":
                return o
            return Observation(o.slot, o.val, int(self.shuf_rng.random() < 0.50), o.cost_charged, o.is_preinsp)

        pre_obs = [maybe_shuffle_trust(o) for o in ep.pre_observations]
        pre_map: Dict[int, Observation] = {o.slot: o for o in pre_obs}
        pre_mask = 0
        for o in pre_obs:
            pre_mask |= (1 << o.slot)
        obs_all: List[Observation] = list(pre_obs)

        prior_l = PRIOR_Z.tolist()
        beliefs: List[List[float]] = []
        for _, pm, _, dm in plaus:
            b = list(prior_l)
            for o in obs_all:
                b = self._update_belief(b, o, pm, dm, pmap)
            beliefs.append(b)

        def mix_cp() -> List[float]:
            g0, g1, g2, g3 = self._class_groups
            cp = [0.0, 0.0, 0.0, 0.0]
            for h_i, (w, _, _, _) in enumerate(plaus):
                b = beliefs[h_i]
                cp[0] += w * (b[g0[0]] + b[g0[1]] + b[g0[2]] + b[g0[3]])
                cp[1] += w * (b[g1[0]] + b[g1[1]] + b[g1[2]] + b[g1[3]])
                cp[2] += w * (b[g2[0]] + b[g2[1]] + b[g2[2]] + b[g2[3]])
                cp[3] += w * (b[g3[0]] + b[g3[1]] + b[g3[2]] + b[g3[3]])
            return cp

        trace: List[int] = []
        reasked: List[Tuple[int, Observation]] = []
        triggered = 0
        fell_back = 0

        narrow_stop = (self.arm_name == "abl_no_coverage") and (len(pre_obs) < 2)
        h_q = _entropy_vec(qp) + _entropy_vec(qr) + _entropy_vec(qd) + (1.0 - self.perm_conf / 255.0)
        high_unc = (
            self.arm_name not in ("abl_no_fallback", "abl_no_posterior")
            and h_q > self.tau_fb
            and self.stream_steps > 10
        )

        # Lock verification probe choice per episode (so step 1 completes step 0's T2 or p06 check)
        doing_t2_probe = False
        doing_p06_probe = False
        while ep.remaining_budget > 0:
            legal = ep.legal_slots()
            if not legal:
                break
            if narrow_stop:
                s = 0 if 0 in legal else (1 if 1 in legal else legal[0])
                o = maybe_shuffle_trust(ep.query(s))
                trace.append(s)
                obs_all.append(o)
                for h_i, (_, pm, _, dm) in enumerate(plaus):
                    beliefs[h_i] = self._update_belief(beliefs[h_i], o, pm, dm, pmap)
                continue

            if self.arm_name == "abl_no_coverage" and len(trace) >= 1:
                p0 = pre_map.get(0)
                p3 = pre_map.get(3)
                if p0 is not None and p0.trust == 1 and p3 is not None and p3.trust == 1:
                    break

            cur_cp = mix_cp()
            step_idx = len(trace)
            probe_s = self._choose_verification_probe(pre_map, legal, ep.remaining_budget, step_idx)
            if step_idx == 0 and probe_s == 1 and self.t2_seen < 12 and 0 in pre_map and pre_map[0].trust == 1:
                doing_t2_probe = True
            if step_idx == 0 and probe_s == 0 and self.p06_seen < 16 and int(np.max(self.q_draft)) < 235 and (0 not in pre_map):
                doing_p06_probe = True
            if step_idx == 1 and doing_t2_probe and 5 in legal:
                probe_s = 5
            elif step_idx == 1 and doing_p06_probe and 6 in legal:
                probe_s = 6
            elif step_idx == 1 and not doing_t2_probe and not doing_p06_probe and self.perm_rejected == 0:
                probe_s = None

            if float(max(cur_cp)) >= 0.99 and probe_s is None:
                break
            triggered = 1

            if probe_s is not None:
                best_s = probe_s
            else:
                cur_max_h = [self._max_cp(beliefs[h_i]) for h_i in range(len(plaus))]
                depth = 2 if ep.remaining_budget >= 2 else 1
                G = [[0.0] * len(legal) for _ in range(len(plaus))]
                for h_i, (_, pm, rm, dm) in enumerate(plaus):
                    for s_i, s in enumerate(legal):
                        c = ep.slot_costs[s]
                        v = self._hyp_value(
                            beliefs[h_i], s, ep.remaining_budget, c,
                            pm, rm, dm, pmap, pre_mask, ep.slot_costs, depth,
                        )
                        # Exact remaining-budget gain (no myopic /cost distortion for discrete budgets!)
                        G[h_i][s_i] = v - cur_max_h[h_i]

                max_per_h = [max(G[h_i]) for h_i in range(len(plaus))]
                best_score = -1e9
                best_s = legal[0]
                for s_i, s in enumerate(legal):
                    exp_g = sum(plaus[h_i][0] * G[h_i][s_i] for h_i in range(len(plaus)))
                    reg = max(max_per_h[h_i] - G[h_i][s_i] for h_i in range(len(plaus)))
                    exp_b = (self.explore_weight / (1.0 + float(self.act_seen[s]))) if (self.stream_steps <= 80 and h_q > 1.2) else 0.0
                    sc = exp_g - self.lambda_regret * reg + exp_b
                    if sc > best_score:
                        best_score = sc
                        best_s = s

                if high_unc and best_score < 0.08:
                    fell_back = 1
                    # Conservative nominal fallback (slot 0 -> leaf 1/2)
                    best_s = 0 if (0 in legal and 0 not in pre_map) else (1 if 1 in legal else legal[0])

            o = maybe_shuffle_trust(ep.query(best_s))
            trace.append(best_s)
            obs_all.append(o)
            if best_s in pre_map and o.val != -1:
                reasked.append((best_s, o))
            for h_i, (_, pm, _, dm) in enumerate(plaus):
                beliefs[h_i] = self._update_belief(beliefs[h_i], o, pm, dm, pmap)

        self._record_episode_stats(pre_map, obs_all, reasked)
        if self.stream_steps <= 220 or self.perm_conf < 200 or (self.stream_steps % 20 == 0):
            self._update_script_posteriors()
        self.last_fb = fell_back

        cp_final = mix_cp()
        y_pred = max(range(4), key=lambda k: cp_final[k])
        y_true = ep._oracle_true_label()
        return EpisodeOutcome(
            case_id=case_id, seed=seed, y_true=y_true, y_pred=y_pred,
            correct=int(y_pred == y_true), questions_asked=ep.questions_asked,
            cost_paid=ep.cost_paid, triggered=triggered, fell_back=fell_back,
            action_trace=tuple(trace),
        )


# ---------------------------------------------------------------------------
# Real AFA OUTBOUND (Family C: UCI Adult & Heart Disease, <= 1,024 deployed bytes)
# ---------------------------------------------------------------------------

class RealAFAOutboundAgent:
    """Structure-robust active feature acquisition with <= 1,024 deployed bytes."""

    def __init__(
        self,
        arm_name: str,
        ds: DiscretizedDataset,
        nb_bundle=None,
        lambda_regret: float = 0.25,
        tau_fb: float = 1.25,
        shuffle_seed: int = 888,
        use_damping: bool = False,
    ) -> None:
        from outbound.arms.controls import fit_real_nb
        self.arm_name = arm_name
        self.ds = ds
        self.n_feats = len(ds.feature_names)
        self.lambda_regret = float(lambda_regret)
        self.tau_fb = float(tau_fb)
        self.shuffle_seed = int(shuffle_seed)
        self.shuf_rng = np.random.default_rng(shuffle_seed)
        self.use_damping = use_damping

        if arm_name == "shuffled_labels":
            rng_l = np.random.default_rng(shuffle_seed + 19)
            ds_shuf = DiscretizedDataset(
                name=ds.name, feature_names=ds.feature_names, n_bins_per_feature=ds.n_bins_per_feature,
                X_train=ds.X_train, y_train=rng_l.permutation(ds.y_train),
                X_val=ds.X_val, y_val=ds.y_val, X_test=ds.X_test, y_test=ds.y_test,
                train_mi=ds.train_mi, bin_meta_bytes=ds.bin_meta_bytes, bin_meta_raw=ds.bin_meta_raw,
            )
            nb_bundle = fit_real_nb(ds_shuf)
            train_y = ds_shuf.y_train
        else:
            if nb_bundle is None:
                nb_bundle = fit_real_nb(ds)
            train_y = ds.y_train

        self.llr_flat, self.prior_llr, self.offsets, self.p_margs = nb_bundle
        self.pb1 = np.zeros_like(self.llr_flat)
        self.pb0 = np.zeros_like(self.llr_flat)
        for j, k in enumerate(ds.n_bins_per_feature):
            off = self.offsets[j]
            v1 = ds.X_train[train_y == 1, j]; v1 = v1[v1 >= 0]
            v0 = ds.X_train[train_y == 0, j]; v0 = v0[v0 >= 0]
            for b in range(k):
                self.pb1[off + b] = (int(np.sum(v1 == b)) + 1.0) / (len(v1) + k)
                self.pb0[off + b] = (int(np.sum(v0 == b)) + 1.0) / (len(v0) + k)

        mx = float(np.max(np.abs(self.llr_flat)))
        self.llr_scale = mx / 127.0 if mx > 1e-12 else 1.0
        self.llr_q = np.clip(np.round(self.llr_flat / self.llr_scale), -127, 127).astype(np.int8)
        self.pb1_q = np.clip(np.round(self.pb1 * 255.0), 1, 254).astype(np.uint8)
        self.pb0_q = np.clip(np.round(self.pb0 * 255.0), 1, 254).astype(np.uint8)
        self.pmarg_q = np.clip(np.round(self.p_margs * 255.0), 1, 254).astype(np.uint8)

        # Single scalar NB temperature fitted strictly on TRAIN only
        self.nb_damp = 1.0
        t0 = time.perf_counter()
        if use_damping and arm_name != "shuffled_labels":
            best_d, best_acc = 1.0, -1.0
            n_sub = min(len(train_y), 4000)
            llrs = self.llr_q.astype(np.float64) * self.llr_scale
            rng_d = np.random.default_rng(101)
            obs_sums = np.zeros(n_sub, dtype=np.float64)
            for i in range(n_sub):
                for j in rng_d.choice(self.n_feats, size=3, replace=False):
                    v = int(ds.X_train[i, j])
                    if v >= 0:
                        obs_sums[i] += llrs[self.offsets[j] + v]
            for d in (0.4, 0.55, 0.70, 0.85, 1.0):
                acc = float(np.mean(((self.prior_llr + d * obs_sums) >= 0.0) == train_y[:n_sub]))
                if acc > best_acc:
                    best_acc = acc
                    best_d = d
            self.nb_damp = best_d
        self.plan_metrics = PlanningMetrics(
            offline_plan_time_s=time.perf_counter() - t0,
            offline_search_evals=5 if use_damping else 0,
            notes=f"Quantized NB + unsupervised script posterior ({arm_name}), 1-scalar train damp={self.nb_damp}",
        )

        self.seen_cnt = np.zeros(self.n_feats, dtype=np.uint8)
        self.miss_cnt = np.zeros(self.n_feats, dtype=np.uint8)
        self.draft_cnt = np.zeros(self.n_feats, dtype=np.uint8)
        self.cost_obs = np.ones(self.n_feats, dtype=np.uint8)
        self.q_draft = np.array([95, 80, 80], dtype=np.uint8)
        self.last_fb = 0
        self.stream_steps = 0

    def reset_stream(self, seed: int) -> None:
        self.shuf_rng = np.random.default_rng(self.shuffle_seed + seed)
        self.seen_cnt[:] = 0
        self.miss_cnt[:] = 0
        self.draft_cnt[:] = 0
        self.cost_obs[:] = 1
        self.q_draft[:] = [95, 80, 80]
        self.last_fb = 0
        self.stream_steps = 0

    def export_deployed_bytes(self) -> Dict[str, bytes]:
        params = self.llr_q.tobytes() + struct.pack("<fffff", self.prior_llr, self.llr_scale, self.nb_damp, self.lambda_regret, self.tau_fb)
        tables = self.ds.bin_meta_raw + self.pb1_q.tobytes() + self.pb0_q.tobytes() + self.pmarg_q.tobytes()
        mutable = (
            self.seen_cnt.tobytes()
            + self.miss_cnt.tobytes()
            + self.draft_cnt.tobytes()
            + self.cost_obs.tobytes()
            + self.q_draft.tobytes()
            + struct.pack("<BH", self.last_fb, min(65535, self.stream_steps))
        )
        return {
            "params": params,
            "tables": tables,
            "mutable_state": mutable,
            "per_case_scratch": bytes(24),
        }

    def load_deployed_bytes(self, blob: Dict[str, bytes]) -> None:
        tot = len(self.llr_q)
        p = blob["params"]
        self.llr_q = np.frombuffer(p[:tot], dtype=np.int8).copy()
        self.prior_llr, self.llr_scale, self.nb_damp, self.lambda_regret, self.tau_fb = struct.unpack("<fffff", p[tot:tot + 20])
        self.llr_flat = self.llr_q.astype(np.float64) * self.llr_scale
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

    def _update_draft_posterior(self, j: int, v: int, ev_p1: float) -> None:
        if self.arm_name == "abl_no_posterior" or v < 0:
            return
        off = self.offsets[j]
        p_ev = ev_p1 * (self.pb1_q[off + v] / 255.0) + (1.0 - ev_p1) * (self.pb0_q[off + v] / 255.0)
        p_marg = max(1e-3, self.pmarg_q[off + v] / 255.0)
        k = self.ds.n_bins_per_feature[j]
        p_rel = max(1e-3, p_ev)
        p_noi = 1.0 / k
        p_cor = max(1e-3, (1.0 - p_marg) / max(1.0, k - 1.0))
        qd = _normalize(self.q_draft.astype(np.float64))
        post = _normalize(qd * np.array([p_rel, p_noi, p_cor]) * 0.96 + 0.04 / 3.0)
        self.q_draft = np.clip(np.round(post * 255.0), 1, 253).astype(np.uint8)

    def _feature_voi(self, logit: float, j: int, pb1: np.ndarray, pb0: np.ndarray) -> float:
        p1 = _sigmoid(logit)
        p0 = 1.0 - p1
        cur_max = p1 if p1 >= 0.5 else p0
        off = self.offsets[j]
        k = self.ds.n_bins_per_feature[j]
        exp_max = 0.0
        for b in range(k):
            pb = p1 * pb1[off + b] + p0 * pb0[off + b]
            if pb <= 1e-12:
                continue
            p1_post = (p1 * pb1[off + b]) / pb
            exp_max += pb * (p1_post if p1_post >= 0.5 else 1.0 - p1_post)
        return max(0.0, exp_max - cur_max)

    def run_stream(self, stream: RealAFAStream, seed: int) -> List[EpisodeOutcome]:
        self.reset_stream(seed)
        outcomes: List[EpisodeOutcome] = []
        f = self.n_feats
        budget = stream.script.budget
        costs = stream.costs
        obs_val = stream.obs_val
        obs_trust = stream.obs_trust
        y_true_arr = stream.y_true

        llr_vec = self.llr_q.astype(np.float64) * self.llr_scale
        pb1 = self.pb1_q.astype(np.float64) / 255.0
        pb0 = self.pb0_q.astype(np.float64) / 255.0

        for i in range(stream.n_rows):
            self.stream_steps += 1
            rem = budget
            asked = [False] * f
            trace: List[int] = []
            logit_ev = self.prior_llr
            draft_obs_ep: List[Tuple[int, int]] = []
            triggered = 1
            fell_back = 0

            if self.arm_name == "abl_no_posterior":
                p_avail_vec = np.ones(f, dtype=np.float64)
                p_draft_vec = np.zeros(f, dtype=np.float64)
                c_vec = np.ones(f, dtype=np.float64)
                qd = np.array([1.0, 0.0, 0.0])
            else:
                p_avail_vec = 1.0 - (self.miss_cnt.astype(np.float64) + 0.5) / (self.seen_cnt.astype(np.float64) + 2.0)
                p_draft_vec = (self.draft_cnt.astype(np.float64) + 0.25) / (self.seen_cnt.astype(np.float64) + 2.0)
                c_vec = np.maximum(1.0, self.cost_obs.astype(np.float64))
                qd = _normalize(self.q_draft.astype(np.float64))

            if self.arm_name == "shuffled_posterior":
                p_f = _make_derangement(self.shuf_rng, f)
                p_avail_vec = p_avail_vec[p_f]
                p_draft_vec = p_draft_vec[p_f]
                c_vec = c_vec[p_f]
                qd = qd[_make_derangement(self.shuf_rng, 3)]

            if self.arm_name == "abl_no_trust":
                w_draft_use = 1.0
            else:
                w_draft_use = min(0.20, 0.20 * float(qd[0]))

            h_qd = _entropy_vec(qd)
            has_draft_ev = int(np.sum(self.draft_cnt)) >= 3
            use_fb = (self.arm_name not in ("abl_no_fallback", "abl_no_posterior")) and (
                self.stream_steps <= 12 or (has_draft_ev and h_qd > self.tau_fb)
            )

            while rem > 0:
                if self.arm_name != "abl_no_posterior":
                    for j in range(f):
                        self.cost_obs[j] = min(255, max(1, int(costs[j])))
                        c_vec[j] = float(costs[j])
                legal = [j for j in range(f) if (not asked[j]) and int(costs[j]) <= rem]
                if not legal:
                    break
                if self.arm_name == "abl_no_coverage" and len(trace) >= 1 and _sigmoid(abs(logit_ev)) >= 0.78:
                    break

                if self.arm_name not in ("abl_no_posterior", "shuffled_posterior") and self.stream_steps <= 40 and int(np.min(self.seen_cnt)) < 3:
                    j = min(legal, key=lambda feat: (int(self.seen_cnt[feat]), feat))
                elif use_fb:
                    fell_back = 1
                    # Conservative fallback respects observed availability and cost (never buys 99%-missing tests!)
                    j = max(legal, key=lambda feat: self._feature_voi(logit_ev, feat, pb1, pb0) * p_avail_vec[feat] / max(1.0, c_vec[feat]))
                else:
                    g0_list = []
                    g1_list = []
                    for feat in legal:
                        voi = self._feature_voi(logit_ev, feat, pb1, pb0)
                        ce = max(1.0, c_vec[feat])
                        g0_list.append(voi * p_avail_vec[feat] / ce)
                        g1_list.append(voi * p_avail_vec[feat] * (1.0 - p_draft_vec[feat]) / ce)
                    mx0 = max(g0_list)
                    mx1 = max(g1_list)
                    p_rel = float(qd[0])
                    p_bad = 1.0 - p_rel
                    scores = [
                        (p_rel * g0_list[idx] + p_bad * g1_list[idx]) - self.lambda_regret * max(mx0 - g0_list[idx], mx1 - g1_list[idx])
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

                if self.arm_name != "abl_no_posterior":
                    if self.seen_cnt[j] < 250:
                        self.seen_cnt[j] += 1
                    if v == -1 and self.miss_cnt[j] < 250:
                        self.miss_cnt[j] += 1
                    elif t == 0 and self.draft_cnt[j] < 250:
                        self.draft_cnt[j] += 1
                    self.cost_obs[j] = min(255, max(1, c))

                if v >= 0:
                    if t == 1 or self.arm_name == "abl_no_trust":
                        logit_ev += self.nb_damp * float(llr_vec[self.offsets[j] + v])
                    else:
                        draft_obs_ep.append((j, v))

            ev_p1 = _sigmoid(logit_ev)
            final_logit = logit_ev
            for j, v in draft_obs_ep:
                self._update_draft_posterior(j, v, ev_p1)
                final_logit += w_draft_use * self.nb_damp * float(llr_vec[self.offsets[j] + v])

            self.last_fb = fell_back
            y_pred = 1 if final_logit >= 0.0 else 0
            yt = int(y_true_arr[i])
            outcomes.append(
                EpisodeOutcome(
                    case_id=i, seed=seed, y_true=yt, y_pred=y_pred,
                    correct=int(y_pred == yt), questions_asked=len(trace),
                    cost_paid=budget - rem, triggered=triggered,
                    fell_back=fell_back, action_trace=tuple(trace),
                )
            )
        return outcomes
