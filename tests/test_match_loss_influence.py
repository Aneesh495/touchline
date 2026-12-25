import unittest

import numpy as np

from touchline.experiments.match_bootstrap import loss_interval_audit


class MatchLossInfluenceTests(unittest.TestCase):
    def test_unequal_matches_exact_leave_out_and_weight_concentration(self):
        rng = np.random.default_rng(835)
        for _ in range(24):
            g = np.repeat(np.arange(5), rng.integers(1, 9, 5))
            y = rng.integers(0, 2, len(g))
            p = rng.uniform(.01, .99, len(g))
            result = loss_interval_audit(y, p, g, draws=3, seed=1)
            influence = result["match_influence"]
            loss = -(y*np.log(p)+(1-y)*np.log1p(-p))
            for record in influence["without_match"]:
                expected = loss[g != record["match"]].mean()
                self.assertAlmostEqual(record["mean_log_loss"], expected)
                self.assertAlmostEqual(record["delta"], expected-loss.mean())
            weights = np.bincount(g)/len(g)
            self.assertAlmostEqual(influence["effective_match_mass"], 1/np.sum(weights**2))

    def test_large_match_can_dominate_loss_without_many_matches(self):
        g = np.array(["large"]*30+["small"])
        y = np.ones(len(g))
        p = np.array([.1]*30+[.9])
        result = loss_interval_audit(y, p, g, draws=5)
        influence = result["match_influence"]
        self.assertAlmostEqual(influence["without_match"][0]["mean_log_loss"], -np.log(.9))
        self.assertGreater(influence["max_absolute_change"], 2.)
        self.assertLess(influence["effective_match_mass"], 1.1)
