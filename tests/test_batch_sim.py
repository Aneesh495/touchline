"""Batch simulation serving oracles."""

from dataclasses import replace

import numpy as np
import numpy.testing as npt
import pytest

from touchline.serving.batch_sim import (
    BatchSimBounds,
    BatchSimulationService,
    SimBoundsExceeded,
)
from touchline.simulate.monte_carlo import SeasonSimulator
from touchline.simulate.rules import LeagueRules


def _scenario(key, n_sims=500):
    teams = ["A", "B", "C", "D"]
    attack = {"A": 0.5, "B": 0.0, "C": -0.2, "D": -0.4}
    return BatchSimulationService.scenario_from_strengths(key, teams, attack, 0.3, n_sims)


def test_batch_sim_runs_and_caches():
    svc = BatchSimulationService()
    s = _scenario("sc1")
    r1 = svc.run(s, seed=1)
    misses_before = svc.cache.misses
    r2 = svc.run(s, seed=1)  # same key -> cache hit, same object
    assert r1 is r2
    assert svc.cache.misses == misses_before  # no new miss


def test_batch_sim_rejects_too_many_draws():
    svc = BatchSimulationService(bounds=BatchSimBounds(max_sims=100))
    with pytest.raises(SimBoundsExceeded):
        svc.run(_scenario("big", n_sims=101))


def test_batch_sim_rejects_too_many_scenarios():
    svc = BatchSimulationService(bounds=BatchSimBounds(max_scenarios=2))
    with pytest.raises(SimBoundsExceeded):
        svc.run_batch([_scenario(f"s{i}") for i in range(3)])


def test_strongest_team_leads_title_odds():
    svc = BatchSimulationService()
    res = svc.run(_scenario("sc", n_sims=3000), seed=2)
    probs = {t: res.top_n_prob(t, 1) for t in ["A", "B", "C", "D"]}
    assert max(probs, key=probs.get) == "A"


@pytest.mark.parametrize("change", ["seed", "draws", "goals", "order", "teams"])
def test_reused_label_only_hits_for_identical_simulations(change):
    svc = BatchSimulationService()
    scenario = _scenario("same-label", n_sims=50)
    original = svc.run(scenario, seed=12)
    seed = 12
    if change == "seed":
        seed = 22
    elif change == "draws":
        scenario = replace(scenario, n_sims=100)
    elif change == "goals":
        scenario.expected_goals[("A", "B")] = (0.0, 15.0)
    elif change == "order":
        scenario = replace(scenario, expected_goals=dict(reversed(scenario.expected_goals.items())))
    else:
        scenario = replace(scenario, teams=(*scenario.teams, "E"))

    result = svc.run(scenario, seed=seed)
    fresh = BatchSimulationService().run(scenario, seed=seed)
    assert result is not original
    assert result.n_sims == fresh.n_sims
    assert result.teams == fresh.teams
    for team in fresh.teams:
        npt.assert_array_equal(result.position_counts[team], fresh.position_counts[team])
    assert svc.run(scenario, seed=seed) is result


def test_repeated_scenario_in_batch_uses_each_slots_seed():
    scenario = _scenario("duplicate", n_sims=50)
    svc = BatchSimulationService()
    first, second = svc.run_batch([scenario, scenario], seed=10)
    assert first is not second
    assert svc.run(scenario, seed=10) is first
    assert svc.run(scenario, seed=11) is second


@pytest.mark.parametrize("draws", [0, -1, True, np.bool_(True), 1.5])
def test_library_and_cached_service_reject_invalid_draw_counts(draws):
    sim = SeasonSimulator(["A", "B"], LeagueRules())
    with pytest.raises(ValueError, match="n_sims must be a positive integer"):
        sim.simulate(lambda *_: (1, 0), n_sims=draws)

    svc = BatchSimulationService()
    scenario = _scenario("same-label", n_sims=1)
    good = svc.run(scenario)
    with pytest.raises(ValueError, match="n_sims must be a positive integer"):
        svc.run(replace(scenario, n_sims=draws))
    assert svc.run(scenario) is good


def test_draw_count_accepts_numpy_integer():
    sim = SeasonSimulator(["A", "B"], LeagueRules())
    result = sim.simulate(lambda *_: (1, 0), n_sims=np.int64(1))
    assert result.n_sims == 1
