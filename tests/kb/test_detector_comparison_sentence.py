"""The detector-comparison sentence end to end: a paired test of two plume tests, how
often it says the better one is better and how often it says so of two equal ones."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import statistics
from geobench.kb.runners import detector_comparison


def test_mcnemar_counts_only_the_scenes_where_the_two_disagree():
    # b = 30, c = 10: χ² = (|30 − 10| − 1)² / 40 = 9.025 > χ²₁(0.95) = 3.84
    first = np.array([True] * 30 + [False] * 10 + [True] * 500)
    second = np.array([False] * 30 + [True] * 10 + [True] * 500)
    assert statistics.mcnemar_test(first, second, 0.05, True)
    # b = 13, c = 7: χ² = 25 / 20 = 1.25, below the limit
    first = np.array([True] * 13 + [False] * 7)
    second = np.array([False] * 13 + [True] * 7)
    assert not statistics.mcnemar_test(first, second, 0.05, True)


def test_the_unpaired_test_ignores_which_scenes_agree():
    # 80 % against 70 % of 400: z = 0.1 / √(0.75 · 0.25 · 2 / 400) = 3.27 > 1.96
    first = np.arange(400) < 320
    second = np.arange(400) < 280
    assert statistics.two_proportion_z_test(first, second, 0.05)
    # 75 % against 70 %: z = 1.6, below the limit
    assert not statistics.two_proportion_z_test(np.arange(400) < 300, second, 0.05)


@pytest.mark.slow
def test_every_variant_behaves_as_the_scenario_expects(knowledge_base):
    scenario = knowledge_base["paired_detector_comparison_v1"]
    for outcome in detector_comparison.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant
