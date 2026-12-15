"""The detection sentence end to end: a yes-or-no answer, scored as a rate."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import detection as numpy_detection
from geobench.kb.runners import plume_detection


def test_peak_test_holds_its_rate_on_noise():
    # Oracle: on white noise the test says yes in a share α of fields.
    # 2000 fields at α = 0.05: 100 expected, standard deviation 9.7.
    rng = np.random.default_rng(1)
    alarms = sum(
        numpy_detection.peak_exceedance_test(rng.standard_normal((20, 20)), 0.05)
        for _ in range(2000)
    )
    assert 60 <= alarms <= 140


def test_group_test_holds_its_rate_on_noise():
    # The size limit is rounded up, so the rate is at most α: 0.05 here, 25 of 500.
    rng = np.random.default_rng(2)
    alarms = sum(
        numpy_detection.connected_excess_test(rng.standard_normal((40, 40)), 0.05)
        for _ in range(500)
    )
    assert alarms <= 40


def test_largest_group_counts_cells_that_touch_over_edges():
    # A background in [−1, 1]: its scale is about 0.74, so no background cell is
    # above 2σ ≈ 1.5, and a background of zeros would have no scale at all.
    field = np.random.default_rng(0).uniform(-1.0, 1.0, (9, 9))
    # five cells in a row, and one that touches the row only over a corner
    field[4, 2:7] = 10.0
    field[5, 7] = 10.0
    assert numpy_detection.largest_group_size(field, 2.0) == 5


@pytest.mark.slow
def test_every_variant_behaves_as_the_scenario_expects(knowledge_base):
    scenario = knowledge_base["empty_and_leaking_scenes_v1"]
    for outcome in plume_detection.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant


def test_group_test_sees_a_fainter_source_than_the_peak_test(knowledge_base):
    # At 40 kg/h the bench measured 46 % for the peak test and 79 % for the groups.
    scenario = knowledge_base["empty_and_leaking_scenes_v1"]
    peak, group = (
        plume_detection.detection_curve(knowledge_base, scenario, strategy, [40.0], 60)[
            0
        ]
        for strategy in ("peak_exceedance_test", "connected_excess_test")
    )
    assert group > peak + 0.1
