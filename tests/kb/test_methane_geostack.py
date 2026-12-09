"""The methane bench with radtrax and plumax running the steps they are linked to."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.data.observers import spectrometer
from geobench.experiment.backends.numpy import methane as numpy_methane
from geobench.experiment.runners import methane_flux


pytest.importorskip("plumax.geo", reason="needs the geostack extra")

from geobench.experiment.backends.geostack.methane import GEOSTACK_STEPS


def test_plumax_converts_with_the_clause_factor(knowledge_base):
    # convert() raises if the code's factor and the clause's differ by over 0.1 %.
    factor = methane_flux.clause_factor(knowledge_base)
    assert GEOSTACK_STEPS.convert(1.0, factor) == pytest.approx(factor, rel=1e-3)


def test_radtrax_retrieves_the_column_the_numpy_filter_does():
    # Same three passes; radtrax divides the covariance by N and NumPy by N − 1,
    # so the two columns agree to a small share of the noise, not exactly.
    rng = np.random.default_rng(3)
    column = np.zeros(4000)
    column[:40] = 600.0
    radiance, target = spectrometer.simulate_scene(column, 12, 40.0, 0.05, rng)
    valid = np.ones(4000, dtype=bool)
    numpy_amount, numpy_noise = numpy_methane.matched_filter(radiance, target, valid)
    amount, noise = GEOSTACK_STEPS.retrieve(radiance, target, valid)
    assert noise == pytest.approx(numpy_noise, rel=1e-3)
    np.testing.assert_allclose(amount, numpy_amount, atol=1e-3 * numpy_noise, rtol=1e-3)


def test_every_variant_behaves_as_expected_with_plumax(knowledge_base):
    scenario = knowledge_base["permian_point_source_v1"]
    outcomes = methane_flux.run_scenario(knowledge_base, scenario, GEOSTACK_STEPS)
    for outcome in outcomes:
        assert outcome.as_expected, outcome.variant


@pytest.mark.parametrize("strategy", ["ime_flux", "cross_sectional_flux"])
def test_plumax_and_numpy_agree_on_the_baseline(knowledge_base, strategy):
    # Same scene, same seed: the two backends differ in the mask's components, the
    # plume length and how a transect is read, so they agree to 10 points, not more.
    scenario = knowledge_base["permian_point_source_v1"]
    numpy_error = methane_flux.measure_baseline(
        knowledge_base, scenario, strategy, seeds=1
    )
    geostack_error = methane_flux.measure_baseline(
        knowledge_base, scenario, strategy, seeds=1, steps=GEOSTACK_STEPS
    )
    assert geostack_error[0] == pytest.approx(numpy_error[0], abs=0.10)
