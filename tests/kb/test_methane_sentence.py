"""The methane sentence end to end: entries are consistent, selection decides, the bench
agrees."""

from __future__ import annotations

import einx
import numpy as np
import pytest

from geobench.data.referees import gaussian_plume
from geobench.experiment.backends.numpy import methane as numpy_methane
from geobench.experiment.runners import methane_flux


def test_plume_carries_source_rate_over_wind_per_metre():
    # Oracle: ∫ Ω dy = Q / U in every row downwind of the source.
    downwind_distance = np.array([-15.0, 15.0, 945.0, 3015.0])
    crosswind_offset = (np.arange(201) - 100) * 30.0
    column = gaussian_plume.gaussian_plume_column(
        0.3, 3.0, downwind_distance, crosswind_offset, 30.0
    )
    line_density = einx.sum("along [cross]", column) * 30.0
    np.testing.assert_allclose(line_density, [0.0, 0.1, 0.1, 0.1], rtol=1e-9)


def test_ime_flux_is_exact_on_the_noise_free_plume():
    # Oracle: with the true column and a mask of every plume cell, Q̂ = Q.
    downwind_distance = (np.arange(100) - 10 + 0.5) * 30.0
    crosswind_offset = (np.arange(201) - 100) * 30.0
    column = gaussian_plume.gaussian_plume_column(
        0.3, 3.0, downwind_distance, crosswind_offset, 30.0
    )
    flux, _ = numpy_methane.ime_flux(column, column > 0.0, 3.0, 30.0)
    assert flux == pytest.approx(0.3, rel=1e-9)


def test_cross_sectional_flux_is_exact_on_the_noise_free_plume():
    # Oracle: every row downwind of the source carries λ = Q / U, so Q̂ = Q.
    downwind_distance = (np.arange(100) - 10 + 0.5) * 30.0
    crosswind_offset = (np.arange(201) - 100) * 30.0
    column = gaussian_plume.gaussian_plume_column(
        0.3, 3.0, downwind_distance, crosswind_offset, 30.0
    )
    flux, line_density = numpy_methane.cross_sectional_flux(
        column, column > 0.0, 3.0, 30.0
    )
    assert flux == pytest.approx(0.3, rel=1e-9)
    np.testing.assert_allclose(line_density, 0.1, rtol=1e-9)


def test_clause_factor_is_the_code_default_air(knowledge_base):
    # The clause's factor is c at the temperature and pressure it names.
    settings = knowledge_base["convert_column_units"]["bindings"]["scale_by_constant"][
        "settings"
    ]
    expected = gaussian_plume.ppm_m_to_kg_per_m2(
        settings["temperature_K"], settings["pressure_Pa"]
    )
    assert settings["factor"] == pytest.approx(expected, rel=1e-3)


def test_bench_runs_the_plan_selection_chose(knowledge_base):
    scenario = knowledge_base["permian_point_source_v1"]
    strategy = methane_flux.selected_flux_strategy(knowledge_base, scenario)
    # Selection ranks on declared errors (geostack #424): the mass enhancement's
    # declared ±50 % is over the tolerance, so the cross-section is chosen.
    assert strategy == "cross_sectional_flux"


def test_every_variant_behaves_as_the_scenario_expects(knowledge_base):
    scenario = knowledge_base["permian_point_source_v1"]
    for outcome in methane_flux.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant
