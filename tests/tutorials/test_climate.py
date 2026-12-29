"""The made-up climate has the mean, the spread and the memory it was asked for."""

import numpy as np
import pytest

from geobench.tutorials.climate import SimulatedClimate


@pytest.fixture(scope="module")
def climate():
    rng = np.random.default_rng(0)
    when = np.tile(np.arange(1, 366), 40)
    usual = 30 - 10 * ((when - 200) / 50) ** 2
    values = usual + 2 * rng.standard_normal(when.size)
    return SimulatedClimate(
        when,
        values,
        season=(150, 250),
        waves=2,
        tail=0.95,
        memory=0.8,
        settle=40,
    )


def test_the_season_comes_back(climate):
    days = climate.draw(2000, np.random.default_rng(1))
    usual = 30 - 10 * ((climate.day - 200) / 50) ** 2
    assert days.shape == (2000, 101)
    # the record's 40 years leave 2 / √40 = 0.3 on a day, less after the polynomial
    np.testing.assert_allclose(days.mean(0), usual, atol=0.35)
    np.testing.assert_allclose(days.std(0), 2, atol=0.25)


def test_a_day_remembers_the_last_one_and_not_the_last_month(climate):
    left = climate.draw_anomalies(2000, 60, np.random.default_rng(2))
    near = np.corrcoef(left[:, 30], left[:, 31])[0, 1]
    far = np.corrcoef(left[:, 0], left[:, 59])[0, 1]
    assert near == pytest.approx(0.8, abs=0.03)
    assert abs(far) < 0.08


def test_an_anomaly_is_a_quantile_and_grows_past_the_record(climate):
    u = np.array([0.1, 0.5, 0.94, 0.96, 0.999, 1 - 1e-6])
    found = climate.anomaly(u)
    assert np.all(np.diff(found) > 0)
    assert found[1] == pytest.approx(0, abs=0.05)
