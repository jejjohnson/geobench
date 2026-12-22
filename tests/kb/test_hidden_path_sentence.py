"""The cell count sentence: two samplers of one posterior. NumPyro runs in the libraries
environment, so the samplers' tests skip elsewhere."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.libraries import paths
from geobench.kb.runners import hidden_path
from geobench.worlds.referees.random_field import matern32_covariance


PRIOR = paths.PathPrior(mean=1.0, variance=1.0, time_scale=10.0, spacing=1.0)


def test_the_steps_have_the_matern_covariance():
    days = np.arange(4.0).reshape(-1, 1)
    expected = matern32_covariance(days, days, 10.0, 1.0)
    state = PRIOR.stationary
    for lag in range(1, 4):
        state = PRIOR.transition @ state
        assert np.isclose(state[0, 0], expected[0, lag])
    # and a step leaves the stationary covariance as it is
    carried = PRIOR.transition @ PRIOR.stationary @ PRIOR.transition.T + PRIOR.kick
    np.testing.assert_allclose(carried, PRIOR.stationary, atol=1e-12)


def test_simulated_paths_have_the_covariance_of_their_prior():
    path, counts = hidden_path.simulate_counts(PRIOR, 40_000, np.random.default_rng(0))
    # about 40 000 / 20 independent days: an error of √(2 / 2000) = 0.03 on a variance
    assert abs(np.var(path) - 1.0) < 0.15
    scaled = np.sqrt(3.0) / 2.0
    lagged = np.mean(path[5:] * path[:-5])
    assert abs(lagged - (1.0 + scaled) * np.exp(-scaled)) < 0.15
    # the mean of a Poisson count with a lognormal rate: exp(μ + s² / 2)
    assert abs(np.mean(counts) / np.exp(1.5) - 1.0) < 0.15


@pytest.mark.slow
def test_both_samplers_draw_from_one_posterior():
    pytest.importorskip("numpyro")
    _, counts = hidden_path.simulate_counts(PRIOR, 40, np.random.default_rng(0))
    kicked = paths.hamiltonian_path_sampler(
        counts, PRIOR, draws=1000, warmup=300, acceptance=0.8, tree_depth=10, seed=0
    )
    smoothed = paths.auxiliary_kalman_sampler(
        counts,
        PRIOR,
        draws=20000,
        warmup=2000,
        acceptance=0.5,
        first_noise=0.25,
        adaptation=0.1,
        seed=0,
    )
    spread = kicked.paths.std(axis=0)
    # the slower one has about 400 effective draws: 4 / √400 = 0.2 at four errors
    gap = np.abs(kicked.paths.mean(axis=0) - smoothed.paths.mean(axis=0)) / spread
    assert gap.max() < 0.25
    np.testing.assert_allclose(smoothed.paths.std(axis=0) / spread, 1.0, atol=0.2)


@pytest.mark.slow
def test_a_record_is_held_as_often_as_the_interval_says(knowledge_base):
    pytest.importorskip("numpyro")
    scenario = knowledge_base["cell_count_path_v1"]
    small = {**scenario, "series": {**scenario["series"], "records": 2}}
    outcomes = hidden_path.run_scenario(knowledge_base, small)
    assert [o.variant for o in outcomes if not o.as_expected] == []
