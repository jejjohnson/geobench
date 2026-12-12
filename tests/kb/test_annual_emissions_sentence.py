"""The annual-emissions sentence end to end: the interval of a thinned point process
over simulated years. NumPyro runs in the libraries environment, so these tests skip
elsewhere; CI runs them there."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from geobench.kb.runners import annual_emissions


pytest.importorskip("numpyro")


def test_the_true_mean_rate_is_the_share_on_times_the_mean_mark():
    facility = {"on_share": 0.6, "rate_median_kg_per_h": 60.0, "rate_log_sd": 0.7}
    # π exp(μ + σ² / 2) = 0.6 · 60 · exp(0.245)
    assert annual_emissions.true_mean_rate(facility) == pytest.approx(
        0.6 * 60.0 * np.exp(0.245)
    )


def test_the_given_curve_holds_and_an_optimistic_one_reads_low(knowledge_base):
    # Three years of the scenario (its seeds, fewer years): the referee's curve holds
    # the truth every year, and a curve ten times too optimistic puts the median
    # below the referee's curve's median every year. Fixed seeds: incidental draws.
    scenario = copy.deepcopy(knowledge_base["annual_emissions_from_overpasses_v1"])
    scenario["years"]["count"] = 3
    baseline, optimistic = annual_emissions.run_scenario(knowledge_base, scenario)
    assert baseline.coverage == 1.0
    assert all(
        low < high for low, high in zip(optimistic.errors, baseline.errors, strict=True)
    )
