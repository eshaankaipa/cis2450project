"""Map raw dataset sentiment strings to binary sent_label (1=positive, 0=not positive)."""

from __future__ import annotations

import math
from typing import Any


def _norm(x: Any) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return ""
    return str(x).strip().lower()


def raw_to_sent_label(
    raw: Any,
    *,
    positive_labels: list[str],
    negative_labels: list[str],
    non_positive_as_zero: bool = True,
) -> float:
    """Return 1.0, 0.0, or nan (exclude from training)."""
    s = _norm(raw)
    if not s:
        return float("nan")
    pos = {_norm(p) for p in positive_labels if p}
    neg = {_norm(p) for p in negative_labels if p}
    if s in pos:
        return 1.0
    if s in neg:
        return 0.0
    if non_positive_as_zero:
        return 0.0
    return float("nan")
