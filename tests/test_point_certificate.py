"""Exact independent replay and negative certificate controls."""

import unittest
from dataclasses import replace
from itertools import combinations

from touchline.analysis.point_certificate import certify_points, verify_points
from touchline.analysis.point_polynomial import Factor, point_polynomial


class PointCertificateTests(unittest.TestCase):
    def test_all_four_label_subgraphs(self):
        pairs = tuple(combinations(range(4), 2))
        for mask in range(64):
            factors = tuple(Factor(a, b, (0, 2, 3)) for i, (a, b) in enumerate(pairs)
                            if mask >> i & 1)
            cert = certify_points(4, factors[::-1], (5, 2, 1))
            self.assertIsNotNone(cert)
            self.assertEqual(verify_points(cert), point_polynomial(4, factors, (5, 2, 1)))
            self.assertEqual(cert, certify_points(4, factors, (5, 2, 1)))

    def test_full_graph_exact_bound(self):
        factors = tuple(Factor(a, b) for a, b in combinations(range(5), 2))
        cert = certify_points(5, factors, budget=52557)
        self.assertIsNotNone(cert)
        verified = verify_points(cert, budget=52557)
        self.assertEqual(verified.transitions, 52557)
        self.assertEqual(len(verified.coefficients), 21978)
        self.assertEqual(sum(c for _, c in verified.coefficients), 59049)
        self.assertIsNone(certify_points(5, factors, budget=52556))
        with self.assertRaises(ValueError):
            verify_points(cert, budget=52556)
        self.assertEqual(verify_points(certify_points(2, (), budget=0)).coefficients,
                         (((0, 0), 1),))

    def test_mutated_chain_rejected(self):
        factors = (Factor(0, 1), Factor(1, 2, (2, 0, 4)))
        cert = certify_points(3, factors)
        first, middle, final = cert.stages
        vector, count = middle[0]
        wrong = ((vector, count + 1), *middle[1:])
        bad = (
            replace(cert, stages=()),
            replace(cert, stages=(first, final)),
            replace(cert, stages=((((0, 0, 0), 2),), middle, final)),
            replace(cert, stages=(first, wrong, final)),
            replace(cert, stages=(first, middle[:-1], final)),
            replace(cert, stages=(first, (middle[0], *middle), final)),
            replace(cert, stages=(first, middle[::-1], final)),
            replace(cert, stages=(first, middle, final[:-1])),
            replace(cert, factors=factors[::-1]),
            replace(cert, factors=(Factor(0, 1, (2, 1, 1)), factors[1])),
            replace(cert, points=(4, 1, 0)),
            replace(cert, transitions=cert.transitions + 1),
            replace(cert, transitions=True),
            replace(cert, stages=(first, ((vector, True), *middle[1:]), final)),
        )
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                verify_points(item)

    def test_producer_snapshots_mutable_parameter_sequences(self):
        weights = [1, 2, 3]
        points = [5, 2, 1]
        factors = [Factor(0, 1, weights)]
        cert = certify_points(2, factors, points)
        expected = point_polynomial(2, (Factor(0, 1, (1, 2, 3)),), (5, 2, 1))
        self.assertEqual(verify_points(cert), expected)
        weights[0] = 8
        points[0] = 7
        factors.clear()
        self.assertEqual(verify_points(cert), expected)
        self.assertEqual(cert.points, (5, 2, 1))
        self.assertEqual(cert.factors, (Factor(0, 1, (1, 2, 3)),))
