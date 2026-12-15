"""The detection-curve sentence end to end: a curve fitted to a year of overpasses,
scored against the referee's."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import statistics
from geobench.kb.runners import detection_curve


def test_logistic_regression_recovers_the_curve_that_made_the_outcomes():
    # Oracle: outcomes drawn from σ(−3 + 2 log r); with 20 000 of them the maximum
    # likelihood weights sit within a few standard errors (about 0.05) of the truth.
    rng = np.random.default_rng(3)
    ratio = rng.uniform(0.5, 30.0, 20000)
    chance = statistics.logistic_curve(np.array([-3.0, 2.0]), ratio)
    outcome = (rng.random(20000) < chance).astype(float)
    weights = statistics.logistic_regression(outcome, ratio, 25)
    assert np.allclose(weights, [-3.0, 2.0], atol=0.15)


def test_the_binned_curve_is_the_binned_fraction_of_the_cost_batch():
    rng = np.random.default_rng(4)
    ratio = rng.uniform(1.0, 9.0, 500)
    outcome = (rng.random(500) < ratio / 10.0).astype(float)
    # four equal bins over the range of the ratios, as np.histogram(ratio, 4) makes
    edges = np.histogram_bin_edges(ratio, 4)
    shares = statistics.binned_detection_fraction(ratio, outcome, edges)
    # the middle of each bin reads that bin's share
    middles = (edges[:-1] + edges[1:]) / 2.0
    assert np.allclose(statistics.binned_curve(ratio, outcome, 4, middles), shares)


@pytest.mark.slow
def test_every_variant_behaves_as_the_scenario_expects(knowledge_base):
    scenario = knowledge_base["detection_curve_from_overpasses_v1"]
    for outcome in detection_curve.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant
