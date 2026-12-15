"""The sea level mapping sentence: two readings, a "for each", and calibrated errors."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import mapping as numpy_mapping
from geobench.kb.runners import mapping as mapping_runner


def test_local_interpolation_equals_dense_when_it_uses_every_observation():
    # Oracle: with m = M the local estimate is the dense one.
    rng = np.random.default_rng(0)
    obs_locations = rng.uniform(0.0, 500e3, size=(40, 2))
    grid_locations = rng.uniform(0.0, 500e3, size=(15, 2))
    obs_values = rng.standard_normal(40)
    arguments = (obs_values, obs_locations, grid_locations, 100e3, 1.0, 0.04)
    dense_mean, dense_variance = numpy_mapping.optimal_interpolation(*arguments)
    local_mean, local_variance = numpy_mapping.local_optimal_interpolation(
        *arguments, 40
    )
    np.testing.assert_allclose(local_mean, dense_mean, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(local_variance, dense_variance, rtol=1e-8, atol=1e-10)


@pytest.mark.slow
def test_every_variant_behaves_as_the_scenario_expects(knowledge_base):
    scenario = knowledge_base["gulf_stream_like_field_v1"]
    for outcome in mapping_runner.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant
