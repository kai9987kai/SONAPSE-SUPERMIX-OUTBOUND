"""Exact deployed byte accounting and round-trip zero-hidden-state checks.

Every deployed byte that can influence a decision (parameters, lookup tables,
hypothesis definitions, bin edges, and mutable cross-case state) must be packed
into raw uncompressed bytes. Gzip/zip compression is NOT allowed for meeting
the 1,024-byte cap.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Protocol

BYTE_CAP = 1024


@dataclass(frozen=True)
class ByteBreakdown:
    """Full-system deployed byte accounting for one arm."""

    params_bytes: int
    tables_bytes: int
    mutable_state_bytes: int
    per_case_scratch_bytes: int
    total_deployed_bytes: int
    cap_bytes: int = BYTE_CAP

    @property
    def within_cap(self) -> bool:
        return self.total_deployed_bytes <= self.cap_bytes

    def to_dict(self) -> Dict[str, int | bool]:
        return {
            "params_bytes": self.params_bytes,
            "tables_bytes": self.tables_bytes,
            "mutable_state_bytes": self.mutable_state_bytes,
            "per_case_scratch_bytes": self.per_case_scratch_bytes,
            "total_deployed_bytes": self.total_deployed_bytes,
            "cap_bytes": self.cap_bytes,
            "within_cap": self.within_cap,
        }


class ByteAccounted(Protocol):
    """Protocol implemented by every arm."""

    def export_deployed_bytes(self) -> Dict[str, bytes]:
        """Return raw uncompressed byte buffers keyed by:
        'params', 'tables', 'mutable_state', 'per_case_scratch'.
        """
        ...

    def load_deployed_bytes(self, blob: Dict[str, bytes]) -> None:
        """Restore complete decision-relevant state strictly from raw bytes."""
        ...


def measure_bytes(arm: ByteAccounted, cap_bytes: int = BYTE_CAP) -> ByteBreakdown:
    """Measure uncompressed full-system deployed bytes of an arm."""
    parts = arm.export_deployed_bytes()
    required = {"params", "tables", "mutable_state", "per_case_scratch"}
    missing = required - set(parts.keys())
    if missing:
        raise ValueError(f"Arm missing byte-accounting sections: {sorted(missing)}")
    for k, v in parts.items():
        if not isinstance(v, (bytes, bytearray)):
            raise TypeError(f"Section {k!r} must be raw bytes, got {type(v).__name__}")
    p = len(parts["params"])
    t = len(parts["tables"])
    m = len(parts["mutable_state"])
    s = len(parts["per_case_scratch"])
    # All four sections count toward full-system deployed bytes.
    total = p + t + m + s
    return ByteBreakdown(
        params_bytes=p,
        tables_bytes=t,
        mutable_state_bytes=m,
        per_case_scratch_bytes=s,
        total_deployed_bytes=total,
        cap_bytes=cap_bytes,
    )
