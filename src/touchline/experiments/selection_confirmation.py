"""Offline fixed-prediction model selection and disjoint-match confirmation."""
from __future__ import annotations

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
