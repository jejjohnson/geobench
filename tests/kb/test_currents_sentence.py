"""The currents sentence end to end, and the Matérn draws with exact derivatives that
give it a truth."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import ocean
from geobench.kb.runners import currents
from geobench.worlds.referees.fourier_field import matern_fourier_draw
from geobench.worlds.referees.random_field import matern32_covariance


def test_fourier_draws_have_the_matern_correlation():
    # 2000 draws of ν = 3/2 at two points ℓ apart: k(ℓ) / σ² = (1 + √3) e^−√3 ≈ 0.483;
    # a correlation from n draws has a standard error of about (1 − ρ²) / √n ≈ 0.017,
    # so 0.05 is three of them.
    rng = np.random.default_rng(5)
    points = np.array([[0.0, 0.0], [1.0, 0.0]])
    values = np.array(
        [
            matern_fourier_draw(points, 1.0, 1.0, 1.5, 400, rng).values
            for _ in range(2000)
        ]
    )
    expected = matern32_covariance(points, points, 1.0, 1.0)[0, 1]
    assert abs(np.corrcoef(values.T)[0, 1] - expected) < 0.05


def test_the_draws_derivatives_are_its_slopes():
    # Oracle: a centred difference of a small step reproduces the exact gradient.
    rng = np.random.default_rng(6)
    step = 1.0e-4
    points = np.array([[0.3, 0.4], [0.3 + step, 0.4], [0.3 - step, 0.4]])
    seed_state = rng.bit_generator.state
    draw = matern_fourier_draw(points, 1.0, 1.0, 2.5, 50, rng)
    rng.bit_generator.state = seed_state
    difference = (draw.values[1] - draw.values[2]) / (2.0 * step)
    assert np.isclose(difference, draw.gradient[0, 0], rtol=1e-5)


def test_geostrophy_of_a_plane_slope_is_a_uniform_current():
    # η = s y: u = −(g / f) s everywhere, v = 0
    rows = np.arange(5.0)[:, None] * np.ones((1, 5))
    latitude = np.full((5, 5), 45.0)
    u, v = ocean.f_plane_geostrophy(0.01 * rows, latitude, 1.0, 9.81)
    expected = -9.81 / ocean.coriolis(latitude) * 0.01
    assert np.allclose(u, expected)
    assert np.allclose(v, 0.0)


@pytest.mark.slow
def test_every_variant_behaves_as_the_scenario_expects(knowledge_base):
    scenario = knowledge_base["geostrophic_currents_from_a_map_v1"]
    for outcome in currents.run_scenario(knowledge_base, scenario):
        assert outcome.as_expected, outcome.variant
