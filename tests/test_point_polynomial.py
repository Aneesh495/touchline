"""Independent literal term enumeration for the finite point polynomial."""

import unittest
from collections import Counter
from itertools import combinations, product
from math import prod

from touchline.analysis.point_polynomial import Factor, point_polynomial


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
