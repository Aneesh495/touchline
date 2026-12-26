"""Reject impossible league-table observations without changing valid scoring."""

import unittest

import numpy as np

from touchline.simulate.rules import Fixture, LeagueRules, compute_table


class TableInputContractTests(unittest.TestCase):
    def test_invalid_observation_cannot_make_a_table(self):
        for teams, fixtures in (
            (["A", "A", "B"], []),
            (["A", "B"], [Fixture("A", "A", 2, 1)]),
            (["A", "B"], [Fixture("A", "C", 2, 1)]),
            (["A", "B"], [Fixture("A", "B", -1, 0)]),
            (["A", "B"], [Fixture("A", "B", 1, -1)]),
            (["A", "B"], [Fixture("A", "B", .5, 0)]),
            (["A", "B"], [Fixture("A", "B", 1, True)]),
            (["A", "B"], [Fixture("A", "B", float("nan"), 1)]),
        ):
            with self.subTest(teams=teams, fixtures=fixtures), self.assertRaises(ValueError):
                compute_table(teams, fixtures, LeagueRules())

    def test_integer_scores_preserve_table_conservation(self):
        rows = compute_table(
            ["A", "B", "C"],
            [Fixture("A", "B", np.int64(2), 1), Fixture("A", "C", 0, 0)],
            LeagueRules(),
        )
        self.assertEqual([row.team for row in rows], ["A", "C", "B"])
        self.assertEqual(sum(row.played for row in rows), 4)
        self.assertEqual(sum(row.goals_for for row in rows), 3)
        self.assertEqual(sum(row.goals_against for row in rows), 3)
        self.assertEqual(sum(row.won for row in rows), 1)
        self.assertEqual(sum(row.lost for row in rows), 1)
