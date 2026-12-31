"""The models of stocks and flows, against answers known by hand."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.tutorials.balances import (
    Belief,
    Flow,
    belief_from,
    first_order,
    fit,
    mass_action,
    net_change,
    run,
)


DRUG = (
    Flow("gut", "blood", first_order("gut", "in")),
    Flow("blood", None, first_order("blood", "out")),
)
WAVE = (
    Flow("well", "ill", mass_action("well", "ill", "contact")),
    Flow("ill", "over", first_order("ill", "recovery")),
)


def test_a_drug_follows_its_exact_solution():
    times = np.array([0.0, 0.5, 2.0, 12.0])
    start = {"gut": np.array(4.0), "blood": np.array(0.0)}
    found = run(DRUG, start, {"in": 1.5, "out": 0.1}, times, 0.05)
    exact = 4.0 * 1.5 / 1.4 * (np.exp(-0.1 * times) - np.exp(-1.5 * times))
    np.testing.assert_allclose(found["blood"], exact, atol=1e-6)


def test_an_epidemic_keeps_everyone_and_ends_where_theory_says():
    # the final size z of an epidemic solves z = 1 − exp(−R z): 0.5828 for R = 1.5
    start = {"well": 1 - 1e-7, "ill": 1e-7, "over": 0.0}
    start = {name: np.array(value) for name, value in start.items()}
    settings = {"contact": 1.5 / 2.6, "recovery": 1 / 2.6}
    found = run(WAVE, start, settings, [0.0, 100.0, 600.0], 0.5)
    np.testing.assert_allclose(sum(found.values()), 1.0, atol=1e-12)
    assert found["over"][-1] == pytest.approx(0.5828, abs=1e-4)


def test_what_comes_from_outside_or_leaves_changes_one_stock():
    rain = Flow(None, "lake", lambda stocks, settings: np.array(3.0))
    change = net_change([rain], {"lake": np.array(1.0)}, {})
    assert change["lake"] == 3.0


def test_many_cases_run_as_each_does_alone():
    rates = np.array([0.5, 1.5])
    start = {"gut": np.ones(2), "blood": np.zeros(2)}
    both = run(DRUG, start, {"in": rates, "out": 0.1}, [0.0, 3.0], 0.1)["blood"]
    for k, rate in enumerate(rates):
        alone = {"gut": np.array(1.0), "blood": np.array(0.0)}
        found = run(DRUG, alone, {"in": rate, "out": 0.1}, [0.0, 3.0], 0.1)
        assert both[-1, k] == pytest.approx(found["blood"][-1], rel=1e-14)


def test_times_that_fall_are_an_error():
    with pytest.raises(ValueError, match="rise"):
        run(DRUG, {"gut": np.array(1.0), "blood": np.array(0.0)}, {}, [1.0, 0.0], 0.1)


def test_a_fit_finds_the_parameters_that_made_the_readings():
    times = np.linspace(0.0, 12.0, 9)

    def answer(theta: np.ndarray) -> np.ndarray:
        start = {"gut": np.full(theta.shape[1], 4.0), "blood": np.zeros(theta.shape[1])}
        settings = {"in": np.exp(theta[0]), "out": np.exp(theta[1])}
        return run(DRUG, start, settings, times, 0.1)["blood"]

    truth = np.log([1.2, 0.15])
    wide = Belief(np.log([2.0, 0.1]), np.array([1.0, 1.0]))
    found = fit(answer, answer(truth[:, None])[:, 0], np.full(9, 1e-4), wide)
    np.testing.assert_allclose(found, truth, atol=1e-5)


def test_a_fit_weighs_the_readings_against_the_belief():
    # two readings of 3 with error 1 against a belief 1 ± 1: (2 · 3 + 1) / 3
    belief = Belief(np.array([1.0]), np.array([1.0]))
    found = fit(lambda t: np.vstack([t, t]), np.full(2, 3.0), np.ones(2), belief)
    assert found[0] == pytest.approx(7 / 3)
    np.testing.assert_array_equal(fit(lambda t: t, np.empty(0), np.empty(0), belief), 1)


def test_a_belief_is_the_mean_and_the_spread_of_the_others():
    belief = belief_from([np.array([0.0, 1.0]), np.array([2.0, 1.0])])
    np.testing.assert_allclose(belief.mean, [1.0, 1.0])
    np.testing.assert_allclose(belief.spread, [np.sqrt(2), 0.0])
