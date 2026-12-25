import unittest

import numpy as np

from touchline.models.calibration import rank_offset_sensitivity


class RankOffsetSensitivityTests(unittest.TestCase):
    def test_cross_group_scale_changes_pooled_not_within(self):
        y = [1, 0, 0, 1, 1, 0]
        p = [.125, .25, .375, .75, .875, .625]
        g = [0, 0, 0, 1, 1, 1]
        r = rank_offset_sensitivity(y, p, g, [-1, 0, 1])
        self.assertEqual(r["within_group_auc"], .5)
        self.assertLess(r["scenarios"][0]["pooled_auc"], r["scenarios"][2]["pooled_auc"])
        self.assertEqual(r["scenarios"][1]["offset"], 0)
        self.assertEqual(sum(x["pairs"] for x in r["groups"]), r["within_pairs"])

    def test_seeded_direct_pairs_and_missing_support(self):
        rng = np.random.default_rng(42)
        for _ in range(25):
            y, g = rng.integers(0, 2, (2, 32))
            p = rng.integers(0, 9, 32) / 8
            result = rank_offset_sensitivity(y, p, g, [-.5, 0, .5])
            for row in result["scenarios"]:
                delta = (p[y == 1, None] - p[y == 0]
                         + row["offset"] * (g[y == 1, None] - g[y == 0]))
                if delta.size:
                    self.assertAlmostEqual(row["pooled_auc"],
                                           np.mean((delta > 0) + .5 * (delta == 0)))
                else:
                    self.assertIsNone(row["pooled_auc"])
        r = rank_offset_sensitivity([0, 1], [.5, .5], [0, 1], [0])
        self.assertIsNone(r["within_group_auc"])
        self.assertEqual(r["scenarios"][0]["pooled_auc"], .5)
        with self.assertRaises(ValueError):
            rank_offset_sensitivity([0, 1], [.5, .5], [0, 2], [0])
