"""Shared arm interface, episode record format, and trace hashing."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from typing import Dict, List, Optional, Tuple


@dataclass
class EpisodeOutcome:
    """Per-case record stored for zero-dependency verdict recalculation."""

    case_id: int
    seed: int
    y_true: int
    y_pred: int
    correct: int
    questions_asked: int
    cost_paid: int
    triggered: int
    fell_back: int
    action_trace: Tuple[int, ...]


@dataclass
class PlanningMetrics:
    """Offline planning / fitting cost metrics recorded per arm per family."""

    offline_plan_time_s: float = 0.0
    offline_peak_mem_mb: float = 0.0
    offline_search_evals: int = 0
    notes: str = ""


def trace_signature(outcomes: List[EpisodeOutcome]) -> str:
    """Stable SHA-256 digest of an arm's (action_trace, y_pred) sequence."""
    h = hashlib.sha256()
    for o in outcomes:
        h.update(f"{o.case_id}:{o.action_trace}:{o.y_pred}\n".encode("ascii"))
    return h.hexdigest()


def trace_disagreement_rate(a: List[EpisodeOutcome], b: List[EpisodeOutcome]) -> float:
    """Fraction of cases where action_trace or y_pred differs between two arms."""
    if len(a) != len(b) or not a:
        raise ValueError("Need matching non-empty outcome lists")
    diff = sum(
        1
        for x, y in zip(a, b)
        if x.action_trace != y.action_trace or x.y_pred != y.y_pred
    )
    return diff / len(a)
