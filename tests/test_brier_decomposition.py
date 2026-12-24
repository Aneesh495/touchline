import unittest

import numpy as np

from touchline.models.calibration import brier_decomposition


class BrierDecompositionTests(unittest.TestCase):
    def test_coarsening_correction_reconstructs_actual_brier(self):
        y = np.array([1]*50+[0]*150)
        p = np.repeat([.21, .29], 100)
        coarse = brier_decomposition(y, p, bins=10)
        fine = brier_decomposition(y, p, bins=20)
        self.assertAlmostEqual(coarse["brier"], .2091)
        self.assertAlmostEqual(coarse["coarsened_brier"], .1875)
        self.assertAlmostEqual(coarse["within_bin_correction"], .0216)
        self.assertAlmostEqual(coarse["reliability"], 0)
        self.assertAlmostEqual(fine["reliability"], .29**2)
        self.assertAlmostEqual(fine["within_bin_correction"], 0)
        for result in (coarse, fine):
            self.assertAlmostEqual(result["brier"],
                result["uncertainty"] - result["resolution"]
                + result["reliability"] + result["within_bin_correction"])

    def test_constant_and_endpoint_controls(self):
        result = brier_decomposition([0, 1], [0, 1])
        self.assertEqual(result["brier"], 0)
        self.assertAlmostEqual(result["resolution"], .25)
        self.assertAlmostEqual(result["uncertainty"], .25)
        self.assertEqual(result["reliability"], 0)
        result = brier_decomposition([0, 1], [.5, .5])
        self.assertAlmostEqual(result["brier"], .25)
        self.assertEqual(result["within_bin_correction"], 0)

    def test_seeded_direct_score_identity(self):
        rng = np.random.default_rng(2135)
        for bins in (1, 5, 10, 20, 40):
            for _ in range(20):
                p = rng.integers(0, 101, size=37) / 100
                y = rng.integers(0, 2, size=37)
                report = brier_decomposition(y, p, bins=bins)
                self.assertAlmostEqual(report["brier"], float(np.mean((p-y)**2)), places=13)
                self.assertAlmostEqual(report["brier"], report["uncertainty"] - report["resolution"]
                    + report["reliability"] + report["within_bin_correction"], places=13)

    def test_invalid_contract(self):
        for y, p, bins in (([], [], 10), ([0, 2], [.1, .3], 10),
                           ([0], [float("nan")], 10), ([0], [.1], 0),
                           ([0, 1], [.2], 10)):
            with self.subTest(y=y, p=p, bins=bins), self.assertRaises(ValueError):
                brier_decomposition(y, p, bins=bins)
