"""The cloud-gap sentence end to end: a month filled under its clouds, and the plan's
estimate of the error it made there."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import gaps
from geobench.kb.runners import gap_filling


def test_a_low_rank_month_is_filled_under_its_gaps():
    rng = np.random.default_rng(7)
    truth = rng.standard_normal((31, 3)) @ rng.standard_normal((3, 400))
    seen = rng.random(truth.shape) > 0.4
    filled = gaps.eof_reconstruction(np.where(seen, truth, 0.0), seen, 3, 100, 1e-8)
    gap_error = np.sqrt(np.mean((filled - truth)[~seen] ** 2))
    assert gap_error < 0.05 * np.std(truth)


def test_a_cloud_shaped_hold_out_holds_only_observed_values_under_other_clouds():
    seen = np.array([[True, True], [False, True], [True, False]])
    calls = []

    def record(values, visible):
        calls.append(visible.copy())
        return values

    gaps.cloud_shaped_holdout(
        np.zeros((3, 2)), seen, record, 1.0, 1, np.random.default_rng(0)
    )
    held = seen & ~calls[0]
    # day t holds what is clear on it and cloudy on day t + 1
    assert held.tolist() == [[True, False], [False, True], [False, False]]


@pytest.mark.slow
def test_every_variant_behaves_as_the_scenario_expects(knowledge_base):
    scenario = knowledge_base["sst_cloud_gaps_v1"]
    for outcome in gap_filling.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant
