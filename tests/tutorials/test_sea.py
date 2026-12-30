"""The chemistry of sea water and the growth of plankton, against published values."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from geobench.tutorials.sea import (
    carbon_constants,
    carbonate_system,
    column_production,
    daylight,
    growth_per_chlorophyll,
    lit_depth,
)


def test_the_constants_are_the_check_values_of_the_handbook():
    # Dickson, Sabine & Christian (2007), Guide to best practices for ocean CO2
    # measurements, chapter 5: at 25 degC and a salinity of 35, on the total scale
    found = carbon_constants(np.array([25.0]), np.array([35.0]))
    assert np.log(found.solubility)[0] == pytest.approx(-3.5617, abs=1e-4)
    assert np.log10(found.first)[0] == pytest.approx(-5.8472, abs=1e-4)
    assert np.log10(found.second)[0] == pytest.approx(-8.9660, abs=1e-4)
    assert np.log(found.boric)[0] == pytest.approx(-19.7964, abs=1e-4)
    assert np.log(found.water)[0] == pytest.approx(-30.434, abs=1e-3)
    assert found.borate[0] == pytest.approx(4.157e-4)


def test_an_acidity_is_found_again_from_its_own_alkalinity():
    water = carbon_constants(np.array([5.0, 28.0]), np.array([33.0, 37.0]))
    acidity, carbon = 10.0 ** -np.array([7.6, 8.3]), np.array([2.1e-3, 2.0e-3])
    k1, k2 = water.first, water.second
    parts = acidity**2 + k1 * acidity + k1 * k2
    alkalinity = (
        carbon * k1 * (acidity + 2 * k2) / parts
        + water.borate * water.boric / (water.boric + acidity)
        + water.water / acidity
        - acidity
    )
    found, pressure = carbonate_system(carbon, alkalinity, water)
    np.testing.assert_allclose(found, acidity, rtol=1e-9)
    expected = carbon * acidity**2 / parts / water.solubility
    np.testing.assert_allclose(pressure, expected, rtol=1e-9)


def test_water_that_no_acidity_balances_is_not_answered():
    water = carbon_constants(np.array([20.0]), np.array([35.0]))
    acidity, _ = carbonate_system(np.array([2e-3]), np.array([0.5]), water)
    assert np.isnan(acidity[0])


def test_alkalinity_that_is_all_carbonate_holds_too_little_pressure():
    water = carbon_constants(np.array([23.0]), np.array([36.6]))
    nothing = {"borate": np.array([0.0]), "water": np.array([0.0])}
    alone = dataclasses.replace(water, **nothing)
    carbon, alkalinity = np.array([2050e-6]), np.array([2390e-6])
    _, pressure = carbonate_system(carbon, alkalinity, alone)
    # the knowledge base says 211 microatm in place of 343
    assert 1e6 * pressure[0] == pytest.approx(211, abs=0.5)


def test_a_column_grows_with_chlorophyll_light_depth_and_day():
    one = column_production(1.0, 2.0, 4.1, 10.0, 12.0)
    assert one == pytest.approx(0.66125 * 2.0 * 0.5 * 10.0 * 12.0)
    warmth = np.linspace(-1, 28.5, 296)
    assert warmth[growth_per_chlorophyll(warmth).argmax()] == pytest.approx(19.7)


def test_light_reaches_less_deep_in_greener_water():
    depths = lit_depth(np.geomspace(0.02, 20.0, 60))
    assert np.all(np.diff(depths) < 0)


def test_days_are_twelve_hours_at_the_equator():
    length, _ = daylight(np.arange(1, 366), 0.0)
    np.testing.assert_allclose(length, 12.0)
    # FAO Irrigation and drainage paper 56, example 8: 20 degrees south, 3 September
    assert daylight(np.array([246]), -20.0)[1][0] == pytest.approx(32.2, abs=0.05)
