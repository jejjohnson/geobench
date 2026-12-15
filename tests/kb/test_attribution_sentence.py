"""The attribution sentence end to end: a GEV fitted to a warming record by HMC, and
the probability ratio read from its draws. NumPyro runs in the libraries environment,
so the sampler's tests skip elsewhere; CI runs them there."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from geobench.kb.backends.numpy import extremes
from geobench.kb.runners import attribution


def test_the_ratio_of_a_gumbel_is_its_two_tail_chances():
    # ξ = 0 and σ = 1: 1 − G(z; μ) = 1 − exp(−exp(−(z − μ)))
    draws = np.array([[0.0, 1.0, 1.0, 0.0], [0.0, 2.0, 1.0, 0.0]])
    ratios = extremes.gev_probability_ratio(draws, 3.0, 1.0, 0.0)
    for ratio, slope in zip(ratios, (1.0, 2.0), strict=True):
        now = 1.0 - np.exp(-np.exp(-(3.0 - slope)))
        then = 1.0 - np.exp(-np.exp(-3.0))
        assert ratio == pytest.approx(now / then)


def test_a_level_beyond_the_cooler_climate_is_an_infinite_ratio():
    # ξ = −0.5: the upper end is μ + σ / 0.5 = μ + 2
    draws = np.array([[0.0, 1.0, 1.0, -0.5]])
    assert np.isinf(extremes.gev_probability_ratio(draws, 2.5, 1.0, 0.0)[0])


@pytest.mark.slow
def test_the_scenario_holds_the_ratio_and_misses_it_off_a_wrong_line(knowledge_base):
    # Three records of each variant, from seed 6 (fixed seeds: incidental draws): the
    # linear location holds the true ratio in every one, and the warm, accelerating
    # record overstates the ratio in every one, missing it in at least one.
    pytest.importorskip("numpyro")
    scenario = copy.deepcopy(knowledge_base["heatwave_attribution_v1"])
    scenario["records"] = {"count": 3, "seed": 6}
    baseline, accelerating = attribution.run_scenario(knowledge_base, scenario)
    assert baseline.coverage == 1.0
    assert accelerating.coverage < 1.0
    assert all(error > 0.0 for error in accelerating.errors)
