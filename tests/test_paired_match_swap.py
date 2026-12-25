"""Exact frozen-decision audit with synthetic match IDs only."""

import itertools
import unittest

import numpy as np

from touchline.experiments.match_bootstrap import paired_match_decision_audit


class PairedMatchSwapTests(unittest.TestCase):
    def test_match_replication_preserves_tail_when_all_groups_replicated_equally(self):
        labels = np.ones(6, dtype=int)
        first = np.ones_like(labels)
        second = np.zeros_like(labels)
        ids = np.arange(6)
        base = paired_match_decision_audit(labels, first, second, ids)
        expanded = paired_match_decision_audit(*(np.repeat(a, 5) for a in (labels, first, second, ids)))
        self.assertEqual(base["tail_fraction"], 2/64)
        self.assertEqual(expanded["tail_fraction"], base["tail_fraction"])
        self.assertEqual(expanded["net_correct"], 30)

    def test_oracle_with_unequal_support_and_order(self):
        rng = np.random.default_rng(2235)
        groups = np.repeat(np.arange(5), [1, 2, 3, 4, 5])
        for _ in range(24):
            y, a, b = rng.integers(0, 2, (3, len(groups)))
            result = paired_match_decision_audit(y, a, b, groups)
            weights = [row["net_correct"] for row in result["match_differences"]]
            expected = sum(abs(sum(s * w for s,w in zip(signs, weights, strict=True))) >= abs(sum(weights))
                           for signs in itertools.product((-1, 1), repeat=len(weights)))
            self.assertEqual(result["extreme"], expected)
            self.assertEqual(result["tail_fraction"], paired_match_decision_audit(y[::-1], b[::-1], a[::-1], groups[::-1])["tail_fraction"])
        with self.assertRaises(ValueError):
            paired_match_decision_audit(y, a, b, np.zeros_like(groups))
