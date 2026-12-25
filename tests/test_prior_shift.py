import unittest

import numpy as np

from touchline.models.calibration import prior_shift_scores


class PriorShiftScoresTests(unittest.TestCase):
    def test_ranking_reversal_and_matched_baseline(self):
        y = [1, 0]
        a = prior_shift_scores(y, [.8, .3], [.1, .4, .8])
        b = prior_shift_scores(y, [.6, .1], [.1, .4, .8])
        self.assertGreater(a["scenarios"][0]["brier"], b["scenarios"][0]["brier"])
        self.assertAlmostEqual(a["scenarios"][1]["brier"], b["scenarios"][1]["brier"])
        self.assertLess(a["scenarios"][2]["brier"], b["scenarios"][2]["brier"])
        self.assertAlmostEqual(a["scenarios"][0]["constant_brier"], .09)

    def test_expanded_oracle_and_missing_support(self):
        result = prior_shift_scores([1, 1, 0, 0], [.2, .9, .1, .8], [.25])
        y = np.array([1, 1] + [0, 0]*3)
        p = np.array([.2, .9] + [.1, .8]*3)
        row = result["scenarios"][0]
        self.assertAlmostEqual(row["brier"], float(np.mean((p-y)**2)))
        self.assertAlmostEqual(row["log_loss"], float(-np.mean(y*np.log(p)+(1-y)*np.log(1-p))))
        for y, p, rates in (([0], [.5], [.5]), ([0, 1], [.5, .5], [float("nan")]),
                            ([0, 1], [.5, 2], [.2]), ([0, 1], [.5, .5], [])):
            with self.subTest(y=y, p=p, rates=rates), self.assertRaises(ValueError):
                prior_shift_scores(y, p, rates)
