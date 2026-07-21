"""Prediction-distribution drift signal.

Tracks the distribution of predicted entity *types* over a rolling window of
recent predictions and compares it to a baseline distribution computed once,
offline, from the held-out eval set (`evaluate.py` writes this baseline into
the model version's `metrics.json` as `baseline_entity_distribution`).

What this catches: a shift in *what kinds of entities* the model is
predicting in production relative to what it predicted on the eval set --
e.g. a sudden flood of CREDIT_CARD predictions where there used to be very
few, which could indicate a change in traffic mix, an upstream data issue,
or degenerate model behavior.

What this does NOT catch, and should not be read as measuring:
  - Shifts in the raw input text distribution itself (e.g. a new language or
    format arriving) that don't happen to change the predicted-label mix.
  - Model accuracy degradation. That requires labeled production data to
    compare predictions against ground truth, which this project -- by
    design, since it never sees real production data -- does not have.
This is a proxy signal on model output, not a correctness or accuracy
monitor. The README states this plainly rather than overselling it.
"""

from __future__ import annotations

import math
from collections import Counter, deque
from dataclasses import dataclass, field

from torchserve_sentinel.labels import ENTITY_TYPES

_EPSILON = 1e-6


def population_stability_index(
    baseline: dict[str, float], current: dict[str, float]
) -> float:
    """PSI = sum over categories of (current% - baseline%) * ln(current% / baseline%).

    Zero-probability categories are clamped to a small epsilon on both sides
    so the statistic stays finite. Common rule-of-thumb thresholds: < 0.1 no
    significant shift, 0.1-0.25 moderate shift worth a look, > 0.25 major
    shift.
    """
    score = 0.0
    for entity_type in ENTITY_TYPES:
        b = baseline.get(entity_type, 0.0) or _EPSILON
        c = current.get(entity_type, 0.0) or _EPSILON
        score += (c - b) * math.log(c / b)
    return score


def chi_square_statistic(baseline: dict[str, float], current: dict[str, float], n: int) -> float:
    """Chi-square goodness-of-fit of the current window's observed entity
    counts against the counts expected under the baseline distribution,
    scaled to the window's total count `n`. Provided as an alternative
    statistic to PSI; `torchserve_sentinel_drift_score` (metrics.py) reports
    PSI by default."""
    score = 0.0
    for entity_type in ENTITY_TYPES:
        expected = (baseline.get(entity_type, 0.0) or _EPSILON) * n
        observed = (current.get(entity_type, 0.0) or 0.0) * n
        score += (observed - expected) ** 2 / expected
    return score


@dataclass
class DriftTracker:
    """Rolling in-memory tracker of predicted entity types. Not persisted:
    a process restart resets the window, which is an accepted tradeoff for
    keeping this self-contained (see README for the scope discussion)."""

    baseline_distribution: dict[str, float]
    window_size: int = 1000
    _window: deque = field(default_factory=deque, repr=False)

    def __post_init__(self) -> None:
        self._window = deque(maxlen=self.window_size)

    def record(self, entity_types: list[str]) -> None:
        """Record the entity types predicted for one request (may be empty
        if no entities were found)."""
        for entity_type in entity_types:
            self._window.append(entity_type)

    @property
    def sample_size(self) -> int:
        return len(self._window)

    def current_distribution(self) -> dict[str, float]:
        if not self._window:
            return {t: 0.0 for t in ENTITY_TYPES}
        counts = Counter(self._window)
        total = len(self._window)
        return {t: counts.get(t, 0) / total for t in ENTITY_TYPES}

    def psi(self) -> float:
        """Current PSI vs. baseline. Returns 0.0 when the window is empty
        (no data yet -- not a claim of "no drift")."""
        if not self._window:
            return 0.0
        return population_stability_index(self.baseline_distribution, self.current_distribution())

    def chi_square(self) -> float:
        if not self._window:
            return 0.0
        return chi_square_statistic(
            self.baseline_distribution, self.current_distribution(), n=len(self._window)
        )
