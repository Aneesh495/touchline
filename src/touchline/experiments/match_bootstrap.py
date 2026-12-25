"""Compare row-wise and match-cluster uncertainty for held-out xG scores."""

from __future__ import annotations

import numpy as np


def _match_ids(groups: np.ndarray) -> np.ndarray:
    identities = np.asarray(groups)
    if identities.ndim != 1 or identities.dtype.kind not in "iuU":
        raise ValueError("Match identities must be a vector of integers or strings")
    if identities.dtype.kind == "U" and np.any(identities == ""):
        raise ValueError("Match identities cannot be empty")
    if len(np.unique(identities)) < 2:
        raise ValueError("Need at least two distinct matches")
    return identities


def split_by_match(groups: np.ndarray, train_fraction: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Select whole matches in first-seen cache order, not necessarily chronology."""
    groups = _match_ids(groups)
    if not 0 < train_fraction < 1:
        raise ValueError("Training fraction must be strictly between zero and one")
    _, first = np.unique(groups, return_index=True)
    sequence = groups[np.sort(first)]
    cut = max(1, min(len(sequence) - 1, int(train_fraction * len(sequence))))
    training = np.isin(groups, sequence[:cut])
    return np.flatnonzero(training), np.flatnonzero(~training)


def loss_interval_audit(
    y: np.ndarray, p: np.ndarray, groups: np.ndarray, *, draws: int = 1000, seed: int = 0
) -> dict:
    """Bootstrap mean per-shot log loss by rows and by whole matches.

    Each cluster draw samples as many matches as originally observed, with
    replacement and with *all* their shots. The denominator is the number
    of sampled shots, not matches, retaining the original per-shot estimand.
    Predictions stay frozen: this is conditional test-set uncertainty, not
    uncertainty from estimating the model or across competitions.
    """
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    groups = _match_ids(groups)
    if (y.ndim != 1 or p.shape != y.shape or groups.shape != y.shape
            or not np.isin(y, [0, 1]).all() or not np.isfinite(p).all()
            or np.any((p < 0) | (p > 1))):
        raise ValueError("Labels, probabilities and match identities must align and be valid")
    if type(draws) is not int or not 1 <= draws <= 100_000:
        raise ValueError("Bootstrap draws must be an integer from 1 to 100000")
    p = np.clip(p, 1e-12, 1 - 1e-12)
    loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    identities, inverse = np.unique(groups, return_inverse=True)
    sums = np.bincount(inverse, weights=loss)
    sizes = np.bincount(inverse)
    rng = np.random.default_rng(seed)
    iid = np.array([loss[rng.integers(len(loss), size=len(loss))].mean() for _ in range(draws)])
    cluster = []
    for _ in range(draws):
        sample = rng.integers(len(identities), size=len(identities))
        cluster.append(sums[sample].sum() / sizes[sample].sum())
    # Prefix/suffix sums avoid subtracting a large removed group's loss
    # from a nearly equal total. Keep the original per-shot estimand.
    left = np.r_[0., np.cumsum(sums[:-1])]
    right = np.r_[np.cumsum(sums[:0:-1])[::-1], 0.]
    remaining = (left + right) / (len(loss) - sizes)
    mean = float(loss.mean())
    weights = sizes / len(loss)
    influence = {
        "effective_match_mass": float(1 / np.sum(weights**2)),
        "without_match": [
            {"match": ident.item(), "removed_shots": int(size),
             "remaining_shots": int(len(loss)-size),
             "mean_log_loss": float(value), "delta": float(value-mean)}
            for ident, size, value in zip(identities, sizes, remaining, strict=True)
        ],
        "max_absolute_change": float(np.max(np.abs(remaining-mean))),
        "scope": "fixed-prediction-deletion-sensitivity-not-confidence-interval",
    }
    return {"mean_log_loss": mean, "shots": len(y), "matches": len(identities),
            "draws": draws, "seed": seed, "sampling_unit": "whole-match-with-replacement",
            "iid_interval95": np.percentile(iid, [2.5, 97.5]).tolist(),
            "match_interval95": np.percentile(cluster, [2.5, 97.5]).tolist(),
            "match_influence": influence}
