"""Match-level inferential checks without downloading football data."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from touchline.ingest.cache import ContentCache
from touchline.ingest.sources import statsbomb_events_ref, statsbomb_matches_ref
from touchline.pipeline.statsbomb_pipeline import build_from_cache


class MatchBootstrapTests(unittest.TestCase):
    def test_offline_pipeline_preserves_one_match_id_per_included_shot(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache = ContentCache(root)
            matches = [
                {"match_id": i, "home_team": {"home_team_id": 1, "home_team_name": "A"},
                 "away_team": {"away_team_id": 2, "away_team_name": "B"},
                 "home_score": 1, "away_score": 0}
                for i in (11, 12, 13)
            ]
            cache.put(statsbomb_matches_ref(11, 90).key, json.dumps(matches).encode(), None,
                      "synthetic fixture")
            event = {"index": 1, "period": 1, "minute": 10, "second": 0,
                     "type": {"name": "Shot"}, "team": {"id": 1, "name": "A"},
                     "location": [110, 40], "shot": {"outcome": {"name": "Goal"},
                                                    "type": {"name": "Open Play"}}}
            for identity, count in ((11, 2), (13, 3)):
                rows = [dict(event, index=i) for i in range(count)]
                rows.append(dict(event, period=5, index=99))
                cache.put(statsbomb_events_ref(identity).key, json.dumps(rows).encode(), None,
                          "synthetic fixture")
            result = build_from_cache(root, 11, 90, "LALIGA", "synthetic")
            self.assertEqual(result.n_shots, 5)
            self.assertEqual(result.match_ids.tolist(), ["11", "11", "13", "13", "13"])

    def test_group_split_preserves_first_seen_match_order_and_disjointness(self):
        from touchline.experiments.match_bootstrap import split_by_match

        groups = np.array(["a", "b", "a", "c", "b", "d", "d"])
        training, test = split_by_match(groups, train_fraction=0.5)
        np.testing.assert_array_equal(training, [0, 1, 2, 4])
        np.testing.assert_array_equal(test, [3, 5, 6])
        self.assertFalse(set(groups[training]) & set(groups[test]))
        with self.assertRaisesRegex(ValueError, "at least two"):
            split_by_match(np.array(["a", "a"]))

    def test_cluster_bootstrap_matches_explicit_unequal_match_resampling(self):
        from touchline.experiments.match_bootstrap import loss_interval_audit

        y = np.array([0, 1, 0, 1, 1, 0])
        p = np.array([0.3, 0.5, 0.2, 0.7, 0.8, 0.4])
        groups = np.array(["a", "a", "b", "b", "b", "c"])
        seed = 87
        result = loss_interval_audit(y, p, groups, draws=100, seed=seed)
        loss = -(y * np.log(p) + (1-y) * np.log(1-p))
        rng = np.random.default_rng(seed)
        row_values = [loss[rng.integers(0, 6, 6)].mean() for _ in range(100)]
        match_values = []
        ids = np.array(["a", "b", "c"])
        for _ in range(100):
            sampled = rng.choice(ids, size=3, replace=True)
            match_values.append(np.concatenate([loss[groups == ident] for ident in sampled]).mean())
        np.testing.assert_allclose(result["iid_interval95"], np.percentile(row_values, [2.5, 97.5]))
        np.testing.assert_allclose(result["match_interval95"], np.percentile(match_values, [2.5, 97.5]))
        self.assertAlmostEqual(result["mean_log_loss"], loss.mean())
        self.assertEqual(result["matches"], 3)

    def test_correlated_fixture_exposes_optimistic_row_uncertainty(self):
        from touchline.experiments.match_bootstrap import loss_interval_audit

        rng = np.random.default_rng(20261224)
        latent = rng.choice([0.05, 0.45], 36)
        labels = (rng.random((36, 24)) < latent[:, None]).astype(float).ravel()
        groups = np.repeat(np.arange(36), 24)
        summary = loss_interval_audit(labels, np.full(len(labels), 0.25), groups,
                                      draws=2000, seed=20261224)
        self.assertGreater(np.ptp(summary["match_interval95"]),
                           2 * np.ptp(summary["iid_interval95"]))
        # A one-row-per-match control makes both estimators equivalent in law.
        control = loss_interval_audit(labels[::24], np.full(36, 0.25), np.arange(36),
                                      draws=2000, seed=20261224)
        self.assertLess(abs(np.ptp(control["match_interval95"]) -
                            np.ptp(control["iid_interval95"])), 0.06)

    def test_malformed_probabilities_or_group_counts_reject(self):
        from touchline.experiments.match_bootstrap import loss_interval_audit

        for y, p, groups in (
                ([0, 1], [0.2, 1.1], ["a", "b"]),
                ([0, 2], [0.2, 0.5], ["a", "b"]),
                ([0, 1], [0.2, 0.5], ["a"]),
                ([0, 1], [0.2, 0.5], ["a", "a"]),
                ([0, 1], [0.2, 0.5], ["", "b"])):
            with self.subTest(y=y, p=p, groups=groups):
                with self.assertRaises(ValueError):
                    loss_interval_audit(np.array(y), np.array(p), np.array(groups))
