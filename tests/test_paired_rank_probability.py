import unittest

import numpy as np

from touchline.models.calibration import paired_rank_probability_audit


class PairedRankProbabilityTests(unittest.TestCase):
    def test_strict_monotone_changed_proper_scores_not_rank(self):
        y = [0, 1, 0, 1]
        p = np.array([.2, .2, .8, .9])
        report = paired_rank_probability_audit(y, p, p**2)
        self.assertTrue(report["rank_and_ties_preserved"])
        self.assertEqual(report["original"]["rank"], report["revised"]["rank"])
        self.assertEqual(report["original"]["rank"]["auc"], .625)
        self.assertNotEqual(report["original"]["brier"], report["revised"]["brier"])
        self.assertNotEqual(report["original"]["log_loss"], report["revised"]["log_loss"])

    def test_tie_split_reversal_and_missing_class(self):
        report = paired_rank_probability_audit([0, 1, 1], [.2, .2, .8], [.1, .2, .8])
        self.assertFalse(report["rank_and_ties_preserved"])
        self.assertEqual(report["original"]["rank"]["ties"], 1)
        self.assertEqual(report["revised"]["rank"]["ties"], 0)
        report = paired_rank_probability_audit([0, 1], [.2, .8], [.8, .2])
        self.assertFalse(report["rank_and_ties_preserved"])
        self.assertEqual(report["original"]["rank"]["auc"], 1)
        self.assertEqual(report["revised"]["rank"]["auc"], 0)
        report = paired_rank_probability_audit([1, 1], [0., 1.], [.1, .9])
        self.assertIsNone(report["original"]["rank"]["auc"])

    def test_rejects_invalid_input(self):
        for y, a, b in [([], [], []), ([1, 0], [.5], [.5, .6]),
                        ([1, 2], [.1, .2], [.1, .2]),
                        ([1, 0], [.1, float("nan")], [.2, .3])]:
            with self.assertRaises(ValueError):
                paired_rank_probability_audit(y, a, b)
