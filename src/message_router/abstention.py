"""Selective prediction: risk-coverage analysis and threshold selection.

The router answers on its own only when the calibrated confidence of the top class
reaches a threshold; everything else goes to a human. "Coverage" is the share of
messages answered automatically and "risk" is the error rate among those.
An out-of-scope message that is answered automatically always counts as an error.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class SelectivePoint:
    """Outcome of applying one threshold to a set of scored messages."""

    threshold: float
    coverage: float
    risk: float
    n_auto: int
    n_wrong: int

    def to_dict(self) -> dict[str, float | int]:
        return asdict(self)


def selective_point(
    confidence: np.ndarray, correct: np.ndarray, threshold: float
) -> SelectivePoint:
    """Coverage and risk when auto-answering every message with confidence >= threshold."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    auto = confidence >= threshold
    n_auto = int(auto.sum())
    n_wrong = int((auto & ~correct).sum())
    return SelectivePoint(
        threshold=float(threshold),
        coverage=n_auto / len(confidence) if len(confidence) else 0.0,
        risk=n_wrong / n_auto if n_auto else 0.0,
        n_auto=n_auto,
        n_wrong=n_wrong,
    )


def risk_coverage_curve(
    confidence: np.ndarray, correct: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(thresholds, coverage, risk)`` sorted from most to least confident.

    Point ``i`` answers the ``i + 1`` most confident messages.
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    order = np.argsort(-confidence, kind="stable")
    wrong_cum = np.cumsum(~correct[order])
    n_answered = np.arange(1, len(confidence) + 1)
    return confidence[order], n_answered / len(confidence), wrong_cum / n_answered


def area_under_risk_coverage(confidence: np.ndarray, correct: np.ndarray) -> float:
    """AURC: mean risk over all coverage levels (lower is better)."""
    _, _, risk = risk_coverage_curve(confidence, correct)
    return float(np.mean(risk)) if len(risk) else 0.0


def select_threshold(
    confidence: np.ndarray, correct: np.ndarray, target_risk: float = 0.05
) -> SelectivePoint:
    """Lowest threshold whose risk on the given (validation) data is <= ``target_risk``.

    Among all thresholds meeting the target this maximises coverage. Candidate
    thresholds are the observed confidence values. If no threshold meets the target
    the most conservative candidate (highest confidence) is returned.
    """
    if not 0.0 <= target_risk <= 1.0:
        raise ValueError("target_risk must be between 0 and 1")
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    if len(confidence) == 0:
        raise ValueError("cannot select a threshold without data")
    best: SelectivePoint | None = None
    for threshold in np.unique(confidence):
        point = selective_point(confidence, correct, float(threshold))
        if point.risk <= target_risk and (best is None or point.coverage > best.coverage):
            best = point
    if best is None:
        return selective_point(confidence, correct, float(confidence.max()))
    return best
