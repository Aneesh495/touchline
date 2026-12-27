"""Exact labelled finite point-vector polynomial, a standalone math study.

All labels and outcome multiplicities are synthetic integers. No real fixtures,
historical data, forecasts or inferred probabilities are used.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

MAX_LABELS = 6
MAX_WORK = 2_000_000


@dataclass(frozen=True)
class Factor:
    """An unordered pair of labels with three formal term multiplicities."""

    left: int
    right: int
    weights: tuple[int, int, int] = (1, 1, 1)


@dataclass(frozen=True)
class PointPolynomial:
    """Canonical finite coefficients, or explicit unknown without partial mass."""

    status: str
    coefficients: tuple[tuple[tuple[int, ...], int], ...]
    transitions: int
    completed_factors: int


def _bounded_int(value: int, low: int, high: int) -> bool:
    return type(value) is int and low <= value <= high


def validate_factors(
    labels: int,
    factors: tuple[Factor, ...],
    points: tuple[int, int, int],
    budget: int,
) -> tuple[Factor, ...]:
    if not _bounded_int(labels, 2, MAX_LABELS):
        raise ValueError("expected two to six formal labels")
    if not _bounded_int(budget, 0, MAX_WORK):
        raise ValueError("invalid work bound")
    if (
        len(points) != 3
        or not all(_bounded_int(p, 0, 8) for p in points)
        or not points[0] > points[1] >= points[2]
    ):
        raise ValueError("expected bounded descending point values")
    if len(factors) > labels * (labels - 1) // 2:
        raise ValueError("too many formal pair factors")
    seen = set()
    ordered = []
    for factor in factors:
        if not isinstance(factor, Factor):
            raise ValueError("expected formal factor")
        a, b = factor.left, factor.right
        if not (
            _bounded_int(a, 0, labels - 1)
            and _bounded_int(b, 0, labels - 1)
            and a < b
            and (a, b) not in seen
        ):
            raise ValueError("expected distinct canonical label pairs")
        if (
            len(factor.weights) != 3
            or not all(_bounded_int(w, 0, 8) for w in factor.weights)
            or not any(factor.weights)
        ):
            raise ValueError("expected bounded nonnegative nonzero multiplicities")
        seen.add((a, b))
        ordered.append(factor)
    return tuple(sorted(ordered, key=lambda factor: (factor.left, factor.right)))


def point_polynomial(
    labels: int,
    factors: tuple[Factor, ...],
    points: tuple[int, int, int] = (3, 1, 0),
    budget: int = MAX_WORK,
) -> PointPolynomial:
    """Multiply formal factors and aggregate equal integer exponent vectors.

    Each enabled term contributes its integer multiplicity. A transition is
    counted for every previous monomial and enabled term; an exhausted budget
    returns no coefficient vector, so incomplete mass cannot be mistaken for
    an exact result. Fixture order is canonically normalized.
    """
    return _multiply(labels, factors, points, budget)


def _multiply(
    labels: int,
    factors: tuple[Factor, ...],
    points: tuple[int, int, int],
    budget: int,
    stages: list[tuple[tuple[tuple[int, ...], int], ...]] | None = None,
) -> PointPolynomial:
    ordered = validate_factors(labels, factors, points, budget)
    win, draw, loss = points
    increments = ((win, loss), (draw, draw), (loss, win))
    current = {(0,) * labels: 1}
    transitions = 0
    if stages is not None:
        stages.append(tuple(current.items()))
    for index, factor in enumerate(ordered):
        enabled = tuple(
            (delta, weight)
            for delta, weight in zip(increments, factor.weights, strict=True)
            if weight
        )
        needed = len(current) * len(enabled)
        if transitions + needed > budget:
            return PointPolynomial("unknown", (), transitions, index)
        following: Counter[tuple[int, ...]] = Counter()
        for vector, count in current.items():
            for (left, right), weight in enabled:
                new = list(vector)
                new[factor.left] += left
                new[factor.right] += right
                following[tuple(new)] += count * weight
        transitions += needed
        current = dict(following)
        if stages is not None:
            stages.append(tuple(sorted(current.items())))
    return PointPolynomial("exact", tuple(sorted(current.items())), transitions, len(ordered))


@dataclass(frozen=True)
class RankSpectrum:
    """Exact formal mass by tied-rank intervals and pair-order relations."""

    mass: int
    rank_intervals: tuple[tuple[int, int, int, int], ...]
    pair_order: tuple[tuple[int, int, int, int, int], ...]


def rank_spectrum(
    labels: int,
    polynomial: PointPolynomial,
    total_points: int | None = None,
) -> RankSpectrum:
    """Summarize point order without inventing a tie-break.

    Rank interval [lo, hi] is one-based: all equal coordinates share the
    entire interval. Pair-order rows are (i, j, less, equal, greater).
    Conditioning on an unattainable total returns zero formal mass.
    Incomplete polynomials are never treated as exact empty results.
    """
    if not _bounded_int(labels, 2, MAX_LABELS):
        raise ValueError("invalid formal label count")
    if polynomial.status != "exact" or not polynomial.coefficients:
        raise ValueError("rank spectrum requires exact coefficients")
    if total_points is not None and not _bounded_int(total_points, 0, 240):
        raise ValueError("invalid total point condition")
    prior = None
    ranks: Counter[tuple[int, int, int]] = Counter()
    pairs = {(i, j): [0, 0, 0] for i in range(labels) for j in range(i + 1, labels)}
    mass = 0
    for vector, count in polynomial.coefficients:
        if (
            len(vector) != labels
            or any(not _bounded_int(p, 0, 8 * (labels - 1)) for p in vector)
            or type(count) is not int
            or count <= 0
            or (prior is not None and vector <= prior)
        ):
            raise ValueError("invalid canonical coefficient vector")
        prior = vector
        if total_points is not None and sum(vector) != total_points:
            continue
        mass += count
        for i, points in enumerate(vector):
            lo = 1 + sum(other > points for other in vector)
            hi = sum(other >= points for other in vector)
            ranks[i, lo, hi] += count
        for (i, j), bins in pairs.items():
            relation = 0 if vector[i] < vector[j] else 2 if vector[i] > vector[j] else 1
            bins[relation] += count
    return RankSpectrum(
        mass,
        tuple((i, lo, hi, count) for (i, lo, hi), count in sorted(ranks.items())),
        tuple((i, j, *bins) for (i, j), bins in sorted(pairs.items())),
    )
