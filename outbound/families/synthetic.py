"""Family A (in-structure) and Family B (changed inspection scripts) synthetic device jobs.

Underlying latent state Z = (z0, z1, z2, z3) in {0,1}^4 (16 states):
  P(z0=1) = P(z1=1) = P(z2=1) = 0.50, P(z3=1) = 0.35.
Label y in {0,1,2,3} (exact uniform 25% each):
  leaf = (z1 if z0 == 0 else z2) if z3 == 0 else (z1 ^ z2)
  y = (z0 << 1) | leaf

8 semantic probe channels mapped to observable slots via script.slot_perm:
  ch 0: z0 (router)
  ch 1: z1 (leaf A)
  ch 2: z2 (leaf B)
  ch 3: z3 (mode)
  ch 4: z1 ^ z2 (parity 1 - solves leaf in 1 query when z3 == 1)
  ch 5: z0 ^ z1 (parity 2 - links router & leaf A)
  ch 6: draft echo of z0 (always tagged trust=0 DRAFT)
  ch 7: draft echo of z1 ^ z2 (always tagged trust=0 DRAFT)
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Dict, List, Optional, Tuple
import numpy as np

N_STATES = 16
N_CLASSES = 4
N_CHANNELS = 8
N_SLOTS = 8
P_Z3_MODE1 = 0.35


def state_bits(z: int) -> Tuple[int, int, int, int]:
    return (z & 1, (z >> 1) & 1, (z >> 2) & 1, (z >> 3) & 1)


def state_label(z: int) -> int:
    z0, z1, z2, z3 = state_bits(z)
    leaf = (z1 ^ z2) if z3 else (z2 if z0 else z1)
    return (z0 << 1) | leaf


def channel_true_bit(z: int, ch: int) -> int:
    z0, z1, z2, z3 = state_bits(z)
    if ch == 0:
        return z0
    if ch == 1:
        return z1
    if ch == 2:
        return z2
    if ch == 3:
        return z3
    if ch == 4:
        return z1 ^ z2
    if ch == 5:
        return z0 ^ z1
    if ch == 6:
        return z0
    if ch == 7:
        return z1 ^ z2
    raise ValueError(f"Unknown channel {ch}")


# Precomputed tables for fast exact Bayes inference
PRIOR_Z = np.array(
    [
        ((1.0 - P_Z3_MODE1) if ((z >> 3) & 1) == 0 else P_Z3_MODE1) / 8.0
        for z in range(N_STATES)
    ],
    dtype=np.float64,
)
LABEL_OF_Z = np.array([state_label(z) for z in range(N_STATES)], dtype=np.int8)
STATE_CLASS_MAT = np.zeros((N_CLASSES, N_STATES), dtype=np.float64)
for _z in range(N_STATES):
    STATE_CLASS_MAT[LABEL_OF_Z[_z], _z] = 1.0
CH_TRUE = np.array(
    [[channel_true_bit(z, c) for z in range(N_STATES)] for c in range(N_CHANNELS)],
    dtype=np.int8,
)


@dataclass(frozen=True)
class Observation:
    """Single answer returned by pre-inspection or an active query."""

    slot: int
    val: int          # 0, 1, or -1 (erasure)
    trust: int        # 1 = EVIDENCE, 0 = DRAFT/UNTRUSTED
    cost_charged: int
    is_preinsp: bool


@dataclass(frozen=True)
class ScriptSpec:
    """Inspection script controlling the questioning structure."""

    name: str
    budget: int = 2
    insp_rate: float = 0.98
    pre_err_clean: float = 0.03
    pre_err_ambig: float = 0.40
    ambig_prob: float = 0.25
    pre_draft_prob: float = 0.0        # fraction of pre-inspected ch 0/3 forced to untrusted noisy DRAFT
    pre_draft_err: float = 0.80        # flip prob when forced to untrusted DRAFT
    eps_direct: float = 0.03
    eps_parity: float = 0.03
    draft_err: float = 0.15            # flip prob for draft echo channels 6, 7
    retry_mode: str = "fresh"          # "fresh" | "stale" | "degraded"
    parity_mode: str = "normal"        # "normal" | "absent" | "inverted"
    costs: Tuple[int, ...] = (1, 1, 1, 1, 1, 1, 1, 1)  # indexed by semantic channel
    slot_perm: Tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6, 7)  # slot_perm[slot] = semantic channel


def _derive_permutation(tag: str, forbid: List[Tuple[int, ...]]) -> Tuple[int, ...]:
    """Derive a deterministic non-trivial slot permutation not in `forbid`."""
    forbid_set = set(forbid)
    counter = 0
    while True:
        digest = hashlib.sha256(f"{tag}:{counter}".encode("ascii")).digest()
        # Deterministic Fisher-Yates using SHA-256 bytes
        arr = list(range(N_CHANNELS))
        for i in range(N_CHANNELS - 1, 0, -1):
            j = digest[i] % (i + 1)
            arr[i], arr[j] = arr[j], arr[i]
        perm = tuple(arr)
        if perm not in forbid_set:
            return perm
        counter += 1


VAL_PERM = _derive_permutation("outbound-val-perm-v1", [(0, 1, 2, 3, 4, 5, 6, 7)])
SEALED_PERM = _derive_permutation("outbound-sealed-perm-v1", [(0, 1, 2, 3, 4, 5, 6, 7), VAL_PERM])


def get_nominal_script(budget: int = 2) -> ScriptSpec:
    return ScriptSpec(
        name=f"A_nominal_B{budget}",
        budget=budget,
        insp_rate=0.98,
        pre_err_clean=0.03,
        pre_err_ambig=0.40,
        ambig_prob=0.25,
        pre_draft_prob=0.0,
        pre_draft_err=0.80,
        eps_direct=0.03,
        eps_parity=0.03,
        draft_err=0.15,
        retry_mode="fresh",
        parity_mode="normal",
        costs=(1, 1, 1, 1, 1, 1, 1, 1),
        slot_perm=(0, 1, 2, 3, 4, 5, 6, 7),
    )


def get_val_scripts() -> Dict[str, ScriptSpec]:
    """Held-out validation changed scripts (distinct params from sealed)."""
    return {
        "B_retry_stale": ScriptSpec(
            name="B_retry_stale", budget=2, insp_rate=0.96, pre_err_clean=0.04,
            pre_err_ambig=0.42, ambig_prob=0.40, retry_mode="stale",
        ),
        "B_retry_fresh_noisy": ScriptSpec(
            name="B_retry_fresh_noisy", budget=2, insp_rate=0.96, pre_err_clean=0.04,
            pre_err_ambig=0.46, ambig_prob=0.50, retry_mode="fresh",
        ),
        "B_parity_removed": ScriptSpec(
            name="B_parity_removed", budget=2, parity_mode="absent", insp_rate=0.90,
        ),
        "B_parity_inverted": ScriptSpec(
            name="B_parity_inverted", budget=2, parity_mode="inverted", insp_rate=0.90,
        ),
        "B_insp_50": ScriptSpec(name="B_insp_50", budget=2, insp_rate=0.50),
        "B_insp_25": ScriptSpec(name="B_insp_25", budget=2, insp_rate=0.25),
        "B_insp_0": ScriptSpec(name="B_insp_0", budget=2, insp_rate=0.00),
        "B_cost_skewed": ScriptSpec(
            name="B_cost_skewed", budget=3, insp_rate=0.40,
            costs=(2, 2, 2, 1, 1, 1, 1, 1),
        ),
        "B_permuted_slots": ScriptSpec(
            name="B_permuted_slots", budget=2, insp_rate=0.80, slot_perm=VAL_PERM,
        ),
        "B_untrusted_high": ScriptSpec(
            name="B_untrusted_high", budget=2, insp_rate=0.95,
            draft_err=0.82, pre_draft_prob=0.35, pre_draft_err=0.78,
        ),
        "B_compound_A": ScriptSpec(
            name="B_compound_A", budget=2, insp_rate=0.30,
            parity_mode="inverted", draft_err=0.82, pre_draft_prob=0.35, pre_draft_err=0.78,
        ),
        "B_compound_B": ScriptSpec(
            name="B_compound_B", budget=3, insp_rate=0.00,
            costs=(2, 2, 2, 1, 1, 1, 1, 1), retry_mode="stale",
            draft_err=0.80, pre_draft_prob=0.30, pre_draft_err=0.78,
        ),
    }


def get_sealed_scripts() -> Dict[str, ScriptSpec]:
    """Sealed Family B changed scripts — ONLY called in Phase 4!"""
    return {
        "B_retry_stale": ScriptSpec(
            name="B_retry_stale", budget=2, insp_rate=0.98, pre_err_clean=0.03,
            pre_err_ambig=0.45, ambig_prob=0.45, retry_mode="stale",
        ),
        "B_retry_fresh_noisy": ScriptSpec(
            name="B_retry_fresh_noisy", budget=2, insp_rate=0.98, pre_err_clean=0.03,
            pre_err_ambig=0.48, ambig_prob=0.55, retry_mode="fresh",
        ),
        "B_parity_removed": ScriptSpec(
            name="B_parity_removed", budget=2, parity_mode="absent", insp_rate=0.98,
        ),
        "B_parity_inverted": ScriptSpec(
            name="B_parity_inverted", budget=2, parity_mode="inverted", insp_rate=0.98,
        ),
        "B_insp_50": ScriptSpec(name="B_insp_50", budget=2, insp_rate=0.50),
        "B_insp_25": ScriptSpec(name="B_insp_25", budget=2, insp_rate=0.25),
        "B_insp_0": ScriptSpec(name="B_insp_0", budget=2, insp_rate=0.00),
        "B_cost_skewed": ScriptSpec(
            name="B_cost_skewed", budget=3, insp_rate=0.25,
            costs=(2, 2, 2, 1, 1, 1, 1, 1),
        ),
        "B_permuted_slots": ScriptSpec(
            name="B_permuted_slots", budget=2, insp_rate=0.80, slot_perm=SEALED_PERM,
        ),
        "B_untrusted_high": ScriptSpec(
            name="B_untrusted_high", budget=2, insp_rate=0.98,
            draft_err=0.85, pre_draft_prob=0.40, pre_draft_err=0.80,
        ),
        "B_compound_A": ScriptSpec(
            name="B_compound_A", budget=2, insp_rate=0.25,
            parity_mode="inverted", draft_err=0.85, pre_draft_prob=0.40, pre_draft_err=0.80,
        ),
        "B_compound_B": ScriptSpec(
            name="B_compound_B", budget=3, insp_rate=0.00,
            costs=(2, 2, 2, 1, 1, 1, 1, 1), retry_mode="stale",
            draft_err=0.82, pre_draft_prob=0.35, pre_draft_err=0.80,
        ),
    }


def _flip_bit(bit: int, err: float, rng: np.random.Generator) -> int:
    return (bit ^ 1) if rng.random() < err else bit


class SyntheticEpisode:
    """Single device-job realization with label-free active querying."""

    def __init__(self, z: int, script: ScriptSpec, rng: np.random.Generator) -> None:
        self._z = int(z)
        self._y = int(LABEL_OF_Z[z])
        self._script = script
        self._rng = rng
        self.budget = script.budget
        self.remaining_budget = script.budget
        self.slot_costs: Tuple[int, ...] = tuple(script.costs[script.slot_perm[s]] for s in range(N_SLOTS))
        self.queried_counts = [0] * N_SLOTS
        self._pre_obs: Dict[int, Observation] = {}
        self.pre_observations: List[Observation] = []

        # Pre-generate fresh/degraded samples for deterministic hindsight ceiling access
        self._fresh_samples: Dict[int, List[Observation]] = {}
        self._ch_to_slot = {ch: s for s, ch in enumerate(script.slot_perm)}

        if rng.random() < script.insp_rate:
            # Pre-inspect semantic channels 0 (router), 3 (mode), 6 (draft echo of z0)
            for ch in (0, 3):
                slot = self._ch_to_slot[ch]
                base = channel_true_bit(self._z, ch)
                if rng.random() < script.pre_draft_prob:
                    val = _flip_bit(base, script.pre_draft_err, rng)
                    trust = 0
                elif rng.random() < script.ambig_prob:
                    val = _flip_bit(base, script.pre_err_ambig, rng)
                    trust = 0
                else:
                    val = _flip_bit(base, script.pre_err_clean, rng)
                    trust = 1
                obs = Observation(slot=slot, val=val, trust=trust, cost_charged=0, is_preinsp=True)
                self._pre_obs[slot] = obs
                self.pre_observations.append(obs)
            # Channel 6: always DRAFT echo of z0
            s6 = self._ch_to_slot[6]
            v6 = _flip_bit(channel_true_bit(self._z, 6), script.draft_err, rng)
            o6 = Observation(slot=s6, val=v6, trust=0, cost_charged=0, is_preinsp=True)
            self._pre_obs[s6] = o6
            self.pre_observations.append(o6)

        # Draw up to budget+1 potential outcomes per slot using exact RNG stream
        for s in range(N_SLOTS):
            self._fresh_samples[s] = self._sample_slot_outcomes(s, k=script.budget + 1)

    def _sample_slot_outcomes(self, slot: int, k: int) -> List[Observation]:
        sc = self._script
        ch = sc.slot_perm[slot]
        cost = sc.costs[ch]
        out: List[Observation] = []
        base = channel_true_bit(self._z, ch)
        for _ in range(k):
            if ch in (4, 5):
                if sc.parity_mode == "absent":
                    out.append(Observation(slot=slot, val=-1, trust=1, cost_charged=cost, is_preinsp=False))
                    continue
                b = (base ^ 1) if sc.parity_mode == "inverted" else base
                v = _flip_bit(b, sc.eps_parity, self._rng)
                out.append(Observation(slot=slot, val=v, trust=1, cost_charged=cost, is_preinsp=False))
            elif ch in (6, 7):
                v = _flip_bit(base, sc.draft_err, self._rng)
                out.append(Observation(slot=slot, val=v, trust=0, cost_charged=cost, is_preinsp=False))
            else:
                # Direct channel 0..3
                if slot in self._pre_obs and sc.retry_mode == "stale":
                    po = self._pre_obs[slot]
                    out.append(Observation(slot=slot, val=po.val, trust=po.trust, cost_charged=cost, is_preinsp=False))
                elif slot in self._pre_obs and sc.retry_mode == "degraded":
                    v = _flip_bit(base, 0.25, self._rng)
                    out.append(Observation(slot=slot, val=v, trust=1, cost_charged=cost, is_preinsp=False))
                else:
                    v = _flip_bit(base, sc.eps_direct, self._rng)
                    out.append(Observation(slot=slot, val=v, trust=1, cost_charged=cost, is_preinsp=False))
        return out

    def clone_fresh(self) -> "SyntheticEpisode":
        """Create an exact paired clone reset to before any active queries."""
        ep = object.__new__(SyntheticEpisode)
        ep._z = self._z
        ep._y = self._y
        ep._script = self._script
        ep._rng = self._rng
        ep.budget = self.budget
        ep.remaining_budget = self.budget
        ep.slot_costs = self.slot_costs
        ep.queried_counts = [0] * N_SLOTS
        ep._pre_obs = dict(self._pre_obs)
        ep.pre_observations = list(self.pre_observations)
        ep._fresh_samples = self._fresh_samples
        ep._ch_to_slot = self._ch_to_slot
        return ep

    def legal_slots(self) -> List[int]:
        return [s for s in range(N_SLOTS) if self.slot_costs[s] <= self.remaining_budget]

    def query(self, slot: int) -> Observation:
        if slot < 0 or slot >= N_SLOTS:
            raise ValueError(f"Invalid slot {slot}")
        cost = self.slot_costs[slot]
        if cost > self.remaining_budget:
            raise ValueError(f"Slot {slot} cost {cost} exceeds remaining budget {self.remaining_budget}")
        idx = self.queried_counts[slot]
        self.queried_counts[slot] += 1
        self.remaining_budget -= cost
        return self._fresh_samples[slot][idx]

    @property
    def cost_paid(self) -> int:
        return self.budget - self.remaining_budget

    @property
    def questions_asked(self) -> int:
        return sum(self.queried_counts)

    def _oracle_true_label(self) -> int:
        """ONLY accessed by evaluation harness and oracle ceilings."""
        return self._y

    def _oracle_peek_script(self) -> ScriptSpec:
        """ONLY accessed by oracle ceilings (ceiling_native, ceiling_hindsight, ceiling_full_info)."""
        return self._script

    def _oracle_all_clean_obs(self) -> List[Observation]:
        """ONLY accessed by ceiling_full_info."""
        sc = self._script
        obs: List[Observation] = []
        for ch in range(6):  # all 6 evidence channels (4 direct + 2 parity)
            slot = self._ch_to_slot[ch]
            if ch in (4, 5) and sc.parity_mode == "absent":
                continue
            b = channel_true_bit(self._z, ch)
            if ch in (4, 5) and sc.parity_mode == "inverted":
                b ^= 1
            eps = sc.eps_parity if ch in (4, 5) else sc.eps_direct
            obs.append(Observation(slot=slot, val=b, trust=1, cost_charged=0, is_preinsp=False))
        return obs

    def _oracle_peek_sample(self, slot: int, occ: int = 0) -> Observation:
        """ONLY accessed by ceiling_hindsight."""
        return self._fresh_samples[slot][occ]


def generate_stream(script: ScriptSpec, n_jobs: int, seed: int) -> List[SyntheticEpisode]:
    """Generate a deterministic paired stream of synthetic episodes."""
    rng = np.random.default_rng(seed)
    zs = rng.choice(N_STATES, size=n_jobs, p=PRIOR_Z)
    return [SyntheticEpisode(int(z), script, rng) for z in zs]


def exact_bayes_update(belief: np.ndarray, obs: Observation, script: ScriptSpec) -> np.ndarray:
    """Exact Bayesian latent-state update under a known ScriptSpec."""
    if obs.val == -1:
        return belief
    ch = script.slot_perm[obs.slot]
    if ch in (6, 7):
        err = script.draft_err
    elif ch in (4, 5):
        if script.parity_mode == "absent":
            return belief
        err = script.eps_parity
    else:
        if obs.is_preinsp:
            if obs.trust == 1:
                err = script.pre_err_clean
            else:
                # Could be pre_draft or ambig — marginalize mixture
                if script.pre_draft_prob > 0.0:
                    w_d = script.pre_draft_prob
                    w_a = script.ambig_prob * (1.0 - w_d)
                    err = (w_d * script.pre_draft_err + w_a * script.pre_err_ambig) / max(w_d + w_a, 1e-9)
                else:
                    err = script.pre_err_ambig
        else:
            if obs.trust == 0 and script.pre_draft_prob > 0.0 and script.retry_mode == "stale":
                w_d = script.pre_draft_prob
                w_a = script.ambig_prob * (1.0 - w_d)
                err = (w_d * script.pre_draft_err + w_a * script.pre_err_ambig) / max(w_d + w_a, 1e-9)
            elif obs.trust == 0:
                err = script.pre_err_ambig
            else:
                err = script.eps_direct

    truth = CH_TRUE[ch]
    if ch in (4, 5) and script.parity_mode == "inverted":
        truth = truth ^ 1
    match = (truth == obs.val)
    lik = np.where(match, 1.0 - err, err)
    post = belief * lik
    s = float(post.sum())
    if s <= 1e-30:
        return belief.copy()
    return post / s


def class_probs(belief: np.ndarray) -> np.ndarray:
    return STATE_CLASS_MAT @ belief
