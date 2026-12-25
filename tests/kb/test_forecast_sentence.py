"""The forecast sentence end to end: a year of hindcasts of a linear system, and its
verdict against persistence."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import forecast
from geobench.kb.runners import forecast as forecast_runner
from geobench.worlds.referees.linear_system import rotation_matrix, run_system


def test_the_model_recovers_the_propagator_of_a_long_record():
    # Oracle: 20 000 steps of z_{t+1} = A z_t + ξ, observed exactly; C(1) C(0)⁻¹
    # estimates A with an error of order 1 / √T ≈ 0.007 per entry.
    rng = np.random.default_rng(8)
    matrix = rotation_matrix(np.array([20.0, 50.0]), 0.9)
    states = run_system(matrix, 20000, rng)
    model = forecast.linear_inverse_model(states, 4, 1)
    # the propagator in the record's own coordinates: Φᵀ G Φ
    recovered = model.patterns.T @ model.propagator @ model.patterns
    assert np.allclose(recovered, matrix, atol=0.05)


def test_persistence_scores_zero_against_itself():
    starts = np.arange(6.0).reshape(3, 2)
    verifying = starts + 1.0
    assert forecast.mse_skill_score(starts, starts, verifying) == 0.0


def test_the_scenario_names_the_lead_of_its_strategy(knowledge_base):
    settings = knowledge_base["linear_inverse_model"]["settings"]
    assert knowledge_base["sla_forecast_v1"]["lead_days"] == settings["lead_days"]


@pytest.mark.slow
def test_every_variant_behaves_as_the_scenario_expects(knowledge_base):
    scenario = knowledge_base["sla_forecast_v1"]
    for outcome in forecast_runner.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant
