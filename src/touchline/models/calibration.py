"""Proper scoring rules and validation-only probability calibration.

Calibration asks whether predicted probabilities match observed frequencies: of
the shots assigned xG near 0.2, about 20% should be goals. We report the standard
proper scores (log loss and Brier score) and a reliability table that bins
predictions and compares mean prediction to observed rate per bin.

Calibrators are fit on a validation split only, never on training or test data,
so a reported test calibration is honest. Platt scaling fits a one-dimensional
logistic map from raw scores to calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def log_loss(y: np.ndarray, p: np.ndarray, eps: float = 1e-12) -> float:
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


@dataclass(frozen=True)
class ReliabilityBin:
    low: float
    high: float
    count: int
    mean_prediction: float
    observed_rate: float


def reliability_table(y: np.ndarray, p: np.ndarray, bins: int = 10) -> list[ReliabilityBin]:
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    out: list[ReliabilityBin] = []
    for i in range(bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (p >= lo) & (p < hi if i < bins - 1 else p <= hi)
        count = int(mask.sum())
        if count == 0:
            out.append(ReliabilityBin(lo, hi, 0, float("nan"), float("nan")))
            continue
        out.append(
            ReliabilityBin(
                lo,
                hi,
                count,
                float(p[mask].mean()),
                float(y[mask].mean()),
            )
        )
    return out


def expected_calibration_error(y: np.ndarray, p: np.ndarray, bins: int = 10) -> float:
    """Weighted average absolute gap between predicted and observed per bin."""
    table = reliability_table(y, p, bins)
    n = len(y)
    ece = 0.0
    for b in table:
        if b.count == 0:
            continue
        ece += (b.count / n) * abs(b.mean_prediction - b.observed_rate)
    return float(ece)


def brier_decomposition(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, float]:
    """Exact empirical Brier decomposition with forecast coarsening correction.

    The usual reliability-resolution-uncertainty identity applies to the
    bin-mean forecast, not necessarily the original individual predictions.
    Retain the within-bin forecast variance and covariance with the outcome
    so the decomposition accounts for the actual Brier score.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    if (y.ndim != 1 or p.shape != y.shape or not y.size
            or not np.isin(y, (0, 1)).all() or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1)) or type(bins) is not int or not 1 <= bins <= 1000):
        raise ValueError("expected aligned binary outcomes, probabilities and 1..1000 bins")
    frequency = float(y.mean())
    uncertainty = frequency * (1 - frequency)
    reliability = resolution = correction = coarsened = 0.0
    buckets = np.minimum(bins - 1, (p * bins).astype(int))
    for bucket in np.unique(buckets):
        selected = buckets == bucket
        observed, predicted = y[selected], p[selected]
        weight = len(observed) / len(y)
        mean_y, mean_p = float(observed.mean()), float(predicted.mean())
        reliability += weight * (mean_p - mean_y) ** 2
        resolution += weight * (mean_y - frequency) ** 2
        coarsened += weight * float(np.mean((mean_p - observed) ** 2))
        deviation = predicted - mean_p
        correction += weight * float(np.mean(deviation ** 2 - 2 * deviation * (observed - mean_y)))
    return dict(brier=brier_score(y, p), uncertainty=uncertainty, reliability=reliability,
                resolution=resolution, coarsened_brier=coarsened, within_bin_correction=correction)


def prior_shift_scores(y: np.ndarray, p: np.ndarray, prevalences: np.ndarray) -> dict:
    """Score fixed forecasts at hypothetical goal rates.

    Assume empirical score distributions conditional on goal/no goal remain
    unchanged. This is a sensitivity diagnostic, not a new calibration,
    a forecast of prevalence, or evidence that label shift actually holds.
    Compare with the constant forecast equal to each hypothetical rate.
    """
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    rates = np.asarray(prevalences, dtype=float)
    if (y.ndim != 1 or p.shape != y.shape or not y.size
            or not np.isin(y, (0, 1)).all() or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))
            or rates.ndim != 1 or not rates.size or not np.isfinite(rates).all()
            or np.any((rates < 0) | (rates > 1))):
        raise ValueError("expected aligned binary observations and finite probabilities/rates")
    positive = y == 1
    negative = y == 0
    if not positive.any() or not negative.any():
        raise ValueError("both goal and no-goal support required")
    pb, nb = float(np.mean((1-p[positive])**2)), float(np.mean(p[negative]**2))
    pl = log_loss(y[positive], p[positive])
    nl = log_loss(y[negative], p[negative])
    scenarios = []
    for prior in rates:
        rate = float(prior)
        brier = rate*pb+(1-rate)*nb
        baseline = rate*(1-rate)
        entropy = -sum(x*np.log(x) for x in (rate, 1-rate) if x > 0)
        scenarios.append(dict(prevalence=rate, brier=brier, log_loss=rate*pl+(1-rate)*nl,
                              constant_brier=baseline, constant_log_loss=float(entropy),
                              brier_skill=1-brier/baseline if baseline > 0 else None))
    return dict(observed_prevalence=float(y.mean()), positive_count=int(positive.sum()),
                negative_count=int(negative.sum()), scenarios=scenarios)


def rank_offset_sensitivity(y, p, context, offsets) -> dict:
    """Stress pooled rank comparisons under a fixed binary context offset.

    Offsets are applied to ranking scores only, not probability forecasts.
    Within-context ordering is unchanged; unsupported pairs remain null.
    A context must be fixed independently of outcomes and test performance.
    """
    y, p, context, offsets = (np.asarray(v, dtype=float)
                               for v in (y, p, context, offsets))
    if (y.ndim != 1 or p.shape != y.shape or context.shape != y.shape
            or not y.size or not np.isin(y, (0, 1)).all()
            or not np.isin(context, (0, 1)).all() or not np.isfinite(p).all()
            or ((p < 0) | (p > 1)).any() or offsets.ndim != 1
            or not offsets.size or not np.isfinite(offsets).all()
            or (np.abs(offsets) > 1).any()):
        raise ValueError("expected binary outcomes/context, probabilities and offsets in [-1,1]")

    positive = [p[(y == 1) & (context == group)] for group in (0, 1)]
    negative = [np.sort(p[(y == 0) & (context == group)]) for group in (0, 1)]

    def doubled_wins(pos, neg, shift):
        shifted = pos + shift
        return int(np.searchsorted(neg, shifted, side="left").sum()
                   + np.searchsorted(neg, shifted, side="right").sum())

    groups = []
    within_wins = within_pairs = 0
    for group in (0, 1):
        pairs = len(positive[group]) * len(negative[group])
        wins = doubled_wins(positive[group], negative[group], 0)
        groups.append(dict(context=group, pairs=pairs,
                           auc=wins / (2 * pairs) if pairs else None))
        within_wins += wins
        within_pairs += pairs
    total = int(np.sum(y == 1)) * int(np.sum(y == 0))
    cross_pairs = total - within_pairs
    scenarios = []
    for offset in offsets:
        cross = (doubled_wins(positive[0], negative[1], -offset)
                 + doubled_wins(positive[1], negative[0], offset))
        scenarios.append(dict(offset=float(offset),
                              pooled_auc=(within_wins + cross)/(2*total) if total else None,
                              cross_group_auc=cross/(2*cross_pairs) if cross_pairs else None))
    return dict(groups=groups, within_pairs=within_pairs, cross_pairs=cross_pairs,
                within_group_auc=within_wins/(2*within_pairs) if within_pairs else None,
                scenarios=scenarios)


@dataclass
class PlattCalibrator:
    """One-dimensional logistic calibration of raw probabilities.

    Fit on validation data only. It maps a raw probability ``p`` through its logit
    and a learned affine transform back through a sigmoid, correcting systematic
    over- or under-confidence without touching the model.
    """

    a: float = 1.0
    b: float = 0.0
    lr: float = 0.1
    epochs: int = 500
    _fitted: bool = field(default=False, init=False)

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        p = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        y = np.asarray(y, dtype=float)
        a, b = 1.0, 0.0
        for _ in range(self.epochs):
            pred = 1.0 / (1.0 + np.exp(-(a * z + b)))
            err = pred - y
            grad_a = float(np.mean(err * z))
            grad_b = float(np.mean(err))
            a -= self.lr * grad_a
            b -= self.lr * grad_b
        self.a, self.b = a, b
        self._fitted = True
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p_raw, dtype=float), 1e-6, 1 - 1e-6)
        z = np.log(p / (1 - p))
        return 1.0 / (1.0 + np.exp(-(self.a * z + self.b)))
