"""Offline fixed-prediction model selection and disjoint-match confirmation."""
from __future__ import annotations

from fractions import Fraction

import numpy as np


def _dataset(labels, groups):
    y, ids = np.asarray(labels), np.asarray(groups)
    if (y.ndim != 1 or ids.shape != y.shape or not y.size
            or not np.isin(y, [0, 1]).all() or ids.dtype.kind not in "iuU"
            or (ids.dtype.kind == "U" and np.any(ids == ""))):
        raise ValueError("Require binary labels and matching nonempty match identities")
    identities, index = np.unique(ids, return_inverse=True)
    return y, set(identities.tolist()), index


def _macro_brier(y, prediction, index):
    p = np.asarray(prediction, dtype=float)
    if p.shape != y.shape or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Require aligned finite probabilities in [0,1]")
    totals = np.bincount(index, weights=(y-p)**2)
    counts = np.bincount(index)
    return float(np.mean(totals/counts))


def frozen_match_selection_audit(candidates, validation, confirmation):
    """Choose on equal-match Brier, evaluate that choice only on confirmation.

    Each candidate maps a name to two frozen prediction vectors. Splits are
    (binary labels, match IDs), and must be distinct actual held-out matches.
    This is a retrospective evaluation diagnostic, not a forecast or advice.
    """
    if not candidates or any(type(k) is not str or not k for k in candidates):
        raise ValueError("Require named candidates")
    y, ids, index = _dataset(*validation)
    h, held_ids, held_index = _dataset(*confirmation)
    if ids & held_ids:
        raise ValueError("Selection and confirmation matches overlap")
    scores = {name: _macro_brier(y, pair[0], index) for name, pair in candidates.items()}
    winner = min(scores, key=lambda k: (scores[k], k))
    held = _macro_brier(h, candidates[winner][1], held_index)
    return {"selected": winner, "candidate_count": len(scores),
            "validation_equal_match_brier": scores[winner],
            "confirmation_equal_match_brier": held, "confirmation_minus_validation": held-scores[winner],
            "validation_matches": len(ids), "confirmation_matches": len(held_ids)}


def match_brier_completion_bounds(labels, groups, candidate_a, candidate_b):
    """Sharp equal-match Brier(A)-Brier(B) range, conditional on known labels.

    The full planned row roster and match IDs must be supplied, including
    unavailable predictions represented by None. Present probabilities must
    be finite in [0,1]. Equal-match weight includes wholly missing matches.
    Endpoints use exact rationals of supplied binary floating-point values.
    The interval is descriptive, not a confidence interval or a forecast.
    """
    y, ids, index = _dataset(labels, groups)
    a, b = list(candidate_a), list(candidate_b)
    if len(a) != len(y) or len(b) != len(y):
        raise ValueError("Predictions must cover the full row roster")
    lows = [Fraction() for _ in ids]
    highs = lows.copy()
    counts = [0 for _ in ids]
    missing = 0

    def bounds(label, value):
        if value is None:
            return Fraction(), Fraction(1)
        if isinstance(value, (str, bytes, bool, np.bool_)):
            raise ValueError("Require numeric probability or None")
        p = float(value)
        if not np.isfinite(p) or not 0 <= p <= 1:
            raise ValueError("Require finite probability in [0,1]")
        loss = (Fraction(label) - Fraction(p)) ** 2
        return loss, loss

    for label, group, pa, pb in zip(y, index, a, b, strict=True):
        al, ah = bounds(int(label), pa)
        bl, bh = bounds(int(label), pb)
        lows[group] += al - bh
        highs[group] += ah - bl
        counts[group] += 1
        missing += int(pa is None) + int(pb is None)
    lower = sum((v/n for v, n in zip(lows, counts, strict=True)), Fraction()) / len(ids)
    upper = sum((v/n for v, n in zip(highs, counts, strict=True)), Fraction()) / len(ids)
    return {"lower": float(lower), "upper": float(upper),
            "lower_exact": str(lower), "upper_exact": str(upper),
            "strict_direction": -1 if upper < 0 else 1 if lower > 0 else 0,
            "matches": len(ids), "missing_predictions": missing}
