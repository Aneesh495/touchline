"""Detached coefficient-chain certificates for synthetic finite polynomials."""

from __future__ import annotations

from dataclasses import dataclass

from touchline.analysis.point_polynomial import (
    MAX_WORK,
    Factor,
    PointPolynomial,
    _multiply,
    validate_factors,
)

CoefficientRows = tuple[tuple[tuple[int, ...], int], ...]


@dataclass(frozen=True)
class PointCertificate:
    labels: int
    factors: tuple[Factor, ...]
    points: tuple[int, int, int]
    transitions: int
    stages: tuple[CoefficientRows, ...]


def certify_points(
    labels: int,
    factors: tuple[Factor, ...],
    points: tuple[int, int, int] = (3, 1, 0),
    budget: int = MAX_WORK,
) -> PointCertificate | None:
    """Return a complete chain or no certificate if the work bound is exhausted."""
    ordered = validate_factors(labels, factors, points, budget)
    # Snapshot the validated values into the canonical immutable representation
    # accepted by independent replay, even when callers supply mutable sequences.
    points = tuple(points)
    ordered = tuple(Factor(f.left, f.right, tuple(f.weights)) for f in ordered)
    stages: list[CoefficientRows] = []
    result = _multiply(labels, ordered, points, budget, stages)
    if result.status != "exact":
        return None
    return PointCertificate(labels, ordered, points, result.transitions, tuple(stages))


def _read_rows(rows: CoefficientRows, width: int) -> dict[tuple[int, ...], int]:
    if type(rows) is not tuple:
        raise ValueError("expected canonical stage tuple")
    decoded = {}
    prior = None
    for row in rows:
        if type(row) is not tuple or len(row) != 2:
            raise ValueError("invalid coefficient row")
        vector, mass = row
        if (
            type(vector) is not tuple
            or len(vector) != width
            or any(type(value) is not int or not 0 <= value <= 8 * (width - 1)
                   for value in vector)
            or type(mass) is not int
            or mass <= 0
            or (prior is not None and vector <= prior)
        ):
            raise ValueError("invalid or unordered coefficient")
        prior = vector
        decoded[vector] = mass
    return decoded


def verify_points(certificate: PointCertificate, budget: int = MAX_WORK) -> PointPolynomial:
    """Independently verify every edge of the chain; never call its producer.

    Each predecessor contributes three explicit translated terms. Absence,
    duplication, a wrong multiplicity, or a spurious term invalidates the
    entire certificate. This verifies the declared formal instance only.
    """
    if not isinstance(certificate, PointCertificate):
        raise ValueError("expected point certificate")
    labels, factors, points = certificate.labels, certificate.factors, certificate.points
    if (
        type(factors) is not tuple
        or type(points) is not tuple
        or type(certificate.stages) is not tuple
        or any(type(f.weights) is not tuple for f in factors if isinstance(f, Factor))
    ):
        raise ValueError("noncanonical certificate parameters")
    canonical = validate_factors(labels, factors, points, budget)
    if factors != canonical or len(certificate.stages) != len(factors) + 1:
        raise ValueError("invalid factor order or chain length")
    if type(certificate.transitions) is not int or not 0 <= certificate.transitions <= budget:
        raise ValueError("invalid transition count")
    current = _read_rows(certificate.stages[0], labels)
    if current != {(0,) * labels: 1}:
        raise ValueError("wrong initial monomial")
    high, middle, low = points
    work = 0
    for factor, rows in zip(factors, certificate.stages[1:], strict=True):
        expected = {}
        needed = len(current) * sum(weight != 0 for weight in factor.weights)
        if work + needed > budget:
            raise ValueError("verification work bound exceeded")
        for vector, mass in current.items():
            for index in range(3):
                weight = factor.weights[index]
                if weight == 0:
                    continue
                translated = list(vector)
                if index == 0:
                    translated[factor.left] += high
                    translated[factor.right] += low
                elif index == 1:
                    translated[factor.left] += middle
                    translated[factor.right] += middle
                else:
                    translated[factor.left] += low
                    translated[factor.right] += high
                key = tuple(translated)
                expected[key] = expected.get(key, 0) + mass * weight
        work += needed
        if type(rows) is not tuple or len(rows) != len(expected):
            raise ValueError("wrong stage size")
        current = _read_rows(rows, labels)
        if current != expected:
            raise ValueError("coefficient recurrence mismatch")
    if work != certificate.transitions:
        raise ValueError("wrong transition count")
    return PointPolynomial("exact", certificate.stages[-1], work, len(factors))
