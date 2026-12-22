"""The sentences on a function that is not seen directly, whose variants put the plan's
strategy and its rival to the same truth."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import features, series, signals, stepping
from geobench.kb.runners import covariance_features, fast_series, model_run
from geobench.worlds.referees.dynamical_systems import SYSTEMS, end_state
from geobench.worlds.referees.stationary_covariance import COVARIANCES


@pytest.mark.parametrize("name", COVARIANCES)
def test_a_spectrum_is_that_of_its_covariance(name):
    covariance, spectrum = COVARIANCES[name]
    positions = np.array([0.0, 0.5, 2.0])
    # k(h) = 2 ∫₀^∞ p(u) cos(u h) du; the Matérn's tail beyond 400 holds 2 × 10⁻⁷ of it
    nodes = (np.arange(400_000) + 0.5) * 1e-3
    waves = np.cos(np.outer(positions, nodes))
    np.testing.assert_allclose(
        2e-3 * waves @ spectrum(nodes), covariance(positions)[0], atol=1e-6
    )


@pytest.mark.parametrize(
    "rule",
    [
        lambda x, p: features.midpoint_fourier_features(x, p, 64, 6.0),
        lambda x, p: features.hilbert_space_features(x, p, 64, 10.0),
        lambda x, p: features.bayesian_fourier_features(x, p, 64, 6.0, 0.5, 1e-10),
    ],
    ids=["midpoint", "hilbert_space", "bayesian"],
)
def test_enough_features_give_the_covariance(rule):
    covariance, spectrum = COVARIANCES["squared_exponential"]
    positions = np.linspace(0.0, 4.0, 40)
    phi = rule(positions, spectrum)
    assert phi.shape == (40, 64)
    np.testing.assert_allclose(phi @ phi.T, covariance(positions), atol=1e-6)


def test_quadrature_states_the_variance_of_its_own_prior():
    # one node: v = ∬ k − z² / k(0, 0), by a sum over a fine grid
    grid = (np.arange(2000) + 0.5) * 1e-3 - 1.0
    kernel = np.exp(-(np.subtract.outer(grid, grid) ** 2) / (2 * 0.7**2))
    single = np.exp(-(grid**2) / (2 * 0.7**2))
    weights, variance = features.quadrature_weights(np.zeros(1), 1.0, 0.7, 0.0)
    assert np.isclose(weights[0], single.sum() * 1e-3, atol=1e-6)
    expected = kernel.sum() * 1e-6 - (single.sum() * 1e-3) ** 2
    assert np.isclose(variance, expected, atol=1e-6)


@pytest.mark.parametrize("name", SYSTEMS)
def test_the_jacobians_are_those_of_the_step(name):
    system = SYSTEMS[name]
    size = {"lorenz_convection": 3, "van_der_pol": 2}[name]
    state = np.random.default_rng(0).normal(size=(4, size))
    found = stepping.runge_kutta_jacobian(system, state, 0.05)
    for column, nudge in enumerate(1e-6 * np.eye(size)):
        above = stepping.runge_kutta_step(system, state + nudge, 0.05)
        below = stepping.runge_kutta_step(system, state - nudge, 0.05)
        # central differences: round-off over 2 × 10⁻⁶ is about 10⁻⁹
        slope = (above - below) / 2e-6
        np.testing.assert_allclose(found[..., column], slope, atol=1e-7)


def test_solved_at_once_is_stepped_through():
    system, start = SYSTEMS["lorenz_convection"], np.array([-5.0, -6.0, 22.0])
    guess = np.tile(start, (50, 1))
    solved = stepping.parallel_newton(
        system, start, 0.01, guess, tolerance=1e-10, most_updates=30
    )
    assert solved.converged
    path = stepping.step_through(system, start, 0.01, 50)
    np.testing.assert_allclose(solved.path, path, atol=1e-9)
    # and stepping ends near the truth: fourth order over half a time unit
    assert np.allclose(path[-1], end_state(system, start, 0.5), atol=1e-4)


def test_giving_up_is_not_converging():
    system, start = SYSTEMS["lorenz_convection"], np.array([-5.0, -6.0, 22.0])
    guess = np.tile(start, (50, 1))
    solved = stepping.parallel_newton(
        system, start, 0.01, guess, tolerance=1e-10, most_updates=1
    )
    assert (solved.updates, solved.converged) == (1, False)


def test_one_signal_nears_the_smoother_as_the_readings_close_up():
    # the same signal noise per unit of time, on readings twice as close each time
    gaps = []
    for count in (100, 200, 400):
        times = np.arange(count) * 5.0 / count
        prior = series.ExponentialCovariance(0.0, 1.0, 2.0, 0.01 * count)
        values = np.sin(times)
        _, variance = signals.continuous_time_smoother(times, values, prior)
        _, exact = series.kalman_smoother(times, values, prior)
        gaps.append(np.max(np.abs(variance / exact - 1.0)))
    assert gaps[0] > 1.8 * gaps[1] > 3.2 * gaps[2]


@pytest.mark.parametrize(
    ("scenario", "run"),
    [
        ("track_covariance_features_v1", covariance_features.run_scenario),
        ("chaotic_trajectory_v1", model_run.run_scenario),
        ("fast_thermistor_v1", fast_series.run_scenario),
    ],
)
def test_every_variant_behaves_as_expected(knowledge_base, scenario, run):
    outcomes = run(knowledge_base, knowledge_base[scenario])
    assert [o.variant for o in outcomes if not o.as_expected] == []


def test_no_rule_is_best_at_the_edge_of_its_search(knowledge_base):
    scenario = knowledge_base["track_covariance_features_v1"]
    variants = {v["id"]: v for v in scenario["variants"]}
    for strategy in scenario["measure"]["strategies"]:
        for name in scenario["measure"]["variants"]:
            setting, _ = covariance_features.best_setting(
                scenario, variants[name], strategy
            )
            for knob, value in setting.items():
                grid = scenario["search"][knob]
                assert grid["first"] < value < grid["last"], (strategy, name, knob)


def test_quadrature_loses_to_both_rivals_and_is_overconfident(knowledge_base):
    scenario = knowledge_base["track_covariance_features_v1"]
    errors = covariance_features.measure_errors(scenario)
    for variant in ("baseline", "rough_covariance"):
        lost = errors["bayesian_fourier_features"][variant]
        assert lost > 2.0 * errors["midpoint_fourier_features"][variant]
        assert lost > 2.0 * errors["hilbert_space_features"][variant]
    stated = covariance_features.stated_variance(scenario)
    assert stated["error"] > 100.0 * stated["stated_deviation"]
