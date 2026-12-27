"""Independent literal term enumeration for the finite point polynomial."""

import unittest
from collections import Counter
from itertools import combinations, product
from math import comb, prod

from touchline.analysis.point_polynomial import (
    Factor,
    PointPolynomial,
    point_polynomial,
    rank_spectrum,
)


def literal(labels, factors, points=(3, 1, 0)):
    result = Counter()
    win, draw, loss = points
    for choices in product(range(3), repeat=len(factors)):
        vector = [0] * labels
        count = 1
        for factor, choice in zip(factors, choices, strict=True):
            count *= factor.weights[choice]
            if choice == 0:
                vector[factor.left] += win
                vector[factor.right] += loss
            elif choice == 1:
                vector[factor.left] += draw
                vector[factor.right] += draw
            else:
                vector[factor.left] += loss
                vector[factor.right] += win
        if count:
            result[tuple(vector)] += count
    return tuple(sorted(result.items()))


class PointPolynomialTests(unittest.TestCase):
    def test_all_four_label_subgraphs_against_literal_terms(self):
        pairs = tuple(combinations(range(4), 2))
        for mask in range(1 << len(pairs)):
            factors = tuple(
                Factor(a, b, (1 + i % 3, i % 2, 3 - i % 3))
                for i, (a, b) in enumerate(pairs)
                if mask >> i & 1
            )
            for points in [(3, 1, 0), (2, 1, 0), (5, 2, 1)]:
                with self.subTest(mask=mask, points=points):
                    got = point_polynomial(4, factors, points)
                    self.assertEqual(got.status, "exact")
                    self.assertEqual(got.coefficients, literal(4, factors, points))
                    self.assertEqual(sum(c for _, c in got.coefficients),
                                     prod(sum(f.weights) for f in factors))
                    self.assertEqual(point_polynomial(4, factors[::-1], points), got)

    def test_full_five_label_polynomial_and_exact_work_limit(self):
        factors = tuple(Factor(a, b) for a, b in combinations(range(5), 2))
        got = point_polynomial(5, factors)
        self.assertEqual(got.coefficients, literal(5, factors))
        self.assertEqual(sum(c for _, c in got.coefficients), 3 ** 10)
        self.assertEqual(len(got.coefficients), 21978)
        self.assertEqual(got.transitions, 52557)
        self.assertEqual(point_polynomial(5, factors, budget=got.transitions), got)
        short = point_polynomial(5, factors, budget=got.transitions - 1)
        self.assertEqual(short.status, "unknown")
        self.assertEqual(short.coefficients, ())
        self.assertLess(short.completed_factors, len(factors))
        self.assertEqual(point_polynomial(2, (), budget=0).coefficients, (((0, 0), 1),))
        self.assertEqual(point_polynomial(2, (Factor(0, 1),), budget=0).status, "unknown")

    def test_invalid_domain_and_disabled_terms(self):
        for labels, factors in [
            (True, ()), (7, ()), (1, ()),
            (2, (Factor(1, 0),)), (2, (Factor(0, 0),)),
            (3, (Factor(0, 1), Factor(0, 1))),
            (3, (Factor(0, 3),)), (2, (Factor(0, 1, (0, 0, 0)),)),
            (2, (Factor(0, 1, (True, 1, 1)),)),
        ]:
            with self.assertRaises(ValueError):
                point_polynomial(labels, factors)
        with self.assertRaises(ValueError):
            point_polynomial(2, (), points=(1, 2, 0))
        with self.assertRaises(ValueError):
            point_polynomial(2, (), budget=-1)
        got = point_polynomial(2, (Factor(0, 1, (0, 8, 0)),))
        self.assertEqual(got.coefficients, (((1, 1), 8),))
        self.assertEqual(got.transitions, 1)


class RankSpectrumTests(unittest.TestCase):
    def test_rank_intervals_and_pair_order_from_independent_literal_vectors(self):
        pairs = tuple(combinations(range(4), 2))
        for mask in range(64):
            factors = tuple(Factor(a, b, (1, 2, 3)) for i, (a, b) in enumerate(pairs)
                            if mask >> i & 1)
            original = literal(4, factors)
            polynomial = point_polynomial(4, factors)
            for total in [None, 0, 2 * len(factors), 3 * len(factors)]:
                chosen = [(v, count) for v, count in original
                          if total is None or sum(v) == total]
                ranks = Counter()
                order = {(i, j): [0, 0, 0] for i, j in pairs}
                for vector, count in chosen:
                    sorted_points = sorted(vector, reverse=True)
                    for i, score in enumerate(vector):
                        lo = sorted_points.index(score) + 1
                        hi = len(sorted_points) - sorted_points[::-1].index(score)
                        ranks[i, lo, hi] += count
                    for i, j in pairs:
                        bin_id = (vector[i] > vector[j]) - (vector[i] < vector[j]) + 1
                        order[i, j][bin_id] += count
                result = rank_spectrum(4, polynomial, total)
                self.assertEqual(result.mass, sum(count for _, count in chosen))
                self.assertEqual(result.rank_intervals,
                                 tuple((*key, count) for key, count in sorted(ranks.items())))
                self.assertEqual(result.pair_order,
                                 tuple((*key, *bins) for key, bins in sorted(order.items())))

    def test_full_five_label_symmetry_and_rank_mass(self):
        factors = tuple(Factor(a, b) for a, b in combinations(range(5), 2))
        result = rank_spectrum(5, point_polynomial(5, factors))
        self.assertEqual(result.mass, 59049)
        reference = [(lo, hi, count) for i, lo, hi, count in result.rank_intervals if i == 0]
        for label in range(5):
            spectrum = [(lo, hi, count) for i, lo, hi, count in result.rank_intervals
                        if i == label]
            self.assertEqual(spectrum, reference)
            self.assertEqual(sum(count for _, _, count in spectrum), result.mass)
        for _, _, less, equal, greater in result.pair_order:
            self.assertEqual(less, greater)
            self.assertEqual(less + equal + greater, result.mass)
        polynomial = point_polynomial(5, factors)
        self.assertEqual(rank_spectrum(5, polynomial, 0).mass, 0)
        # Each pair contributes total 2 for its draw term or 3 for either
        # decisive term. The independent binomial formula gives total mass.
        for decisive in range(11):
            expected = comb(10, decisive) * 2 ** decisive
            self.assertEqual(rank_spectrum(5, polynomial, 20 + decisive).mass, expected)

    def test_ambiguous_tie_and_incomplete_or_malformed_evidence(self):
        factors = (Factor(0, 1, (0, 1, 0)),)
        tied = rank_spectrum(2, point_polynomial(2, factors))
        self.assertEqual(tied.rank_intervals, ((0, 1, 2, 1), (1, 1, 2, 1)))
        self.assertEqual(tied.pair_order, ((0, 1, 0, 1, 0),))
        with self.assertRaises(ValueError):
            rank_spectrum(2, point_polynomial(2, factors, budget=0))
        with self.assertRaises(ValueError):
            rank_spectrum(2, PointPolynomial("exact", (((1, 1), 0),), 1, 1))
        with self.assertRaises(ValueError):
            rank_spectrum(2, PointPolynomial("exact", (), 1, 1))
        with self.assertRaises(ValueError):
            rank_spectrum(2, PointPolynomial("exact", (((1, 1), 1), ((1, 1), 1)), 1, 1))
