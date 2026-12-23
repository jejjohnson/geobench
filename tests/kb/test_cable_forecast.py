"""The forecast of the Florida Current by an average that forgets."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pytest

from geobench.kb import knowledge
from geobench.kb.backends.numpy import series
from geobench.kb.runners import cable_forecast
from geobench.worlds.observers.cable import read_dated_transport


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "references" / "geoknowledge" / "kb"
SCENARIOS = ROOT / "configs" / "scenarios"
needs_the_knowledge_base = pytest.mark.skipif(
    not KNOWLEDGE_BASE.exists(), reason="the geoknowledge submodule is not checked out"
)
YEAR = 365.2425


def test_the_reader_dates_every_day(tmp_path):
    text = "% a comment\n 1998 12 31 30.0\n 1999 1 1 NaN\n 1999 1 2 32.0 0\n"
    (tmp_path / "1998.dat").write_text(text)
    dates, values = read_dated_transport(tmp_path.iterdir())
    assert dates.astype(datetime.date).tolist() == [
        datetime.date(1998, 12, 31),
        datetime.date(1999, 1, 1),
        datetime.date(1999, 1, 2),
    ]
    assert np.array_equal(values, [30.0, np.nan, 32.0], equal_nan=True)


def test_exponential_smoothing_is_its_recursion():
    x = np.random.default_rng(0).standard_normal(50)
    expected = [x[0]]
    for value in x[1:]:
        expected.append(0.3 * value + 0.7 * expected[-1])
    assert series.exponential_smoothing(x, 0.3) == pytest.approx(expected)
    # the whole weight on the newest value, and nothing to smooth
    assert np.array_equal(series.exponential_smoothing(x, 1.0), x)
    assert series.exponential_smoothing(x[:0], 0.3).size == 0


def test_the_average_trails_a_yearly_wave_as_its_filter_does():
    dates = np.datetime64("1980-01-01") + np.arange(12000)
    values = 30.0 + 2.0 * np.cos(2.0 * np.pi * np.arange(12000) / YEAR)
    level = cable_forecast.followed(values, 0.01)
    # the phase of α / (1 − (1 − α) exp(−iω)), once the start value is forgotten
    turn = np.angle(1.0 - 0.99 * np.exp(-2.0j * np.pi / YEAR))
    late = cable_forecast.days_late(dates[2000:], values[2000:], level[2000:])
    assert late == pytest.approx(turn / (2.0 * np.pi) * YEAR, abs=0.1)
    assert cable_forecast.days_late(dates, values, values) == pytest.approx(0.0)


@needs_the_knowledge_base
def test_the_average_wins_on_a_level_that_wanders_under_noise():
    # a random walk read with noise, for which this average is the best forecast there
    # is, with the weight α where α² / (1 − α) is the walk's variance over the noise's
    rng = np.random.default_rng(0)
    dates = np.arange(np.datetime64("1982-01-01"), np.datetime64("2023-01-01"))
    walk = np.cumsum(rng.normal(0.0, np.sqrt(0.05), dates.size))
    values = 30.0 + walk + rng.standard_normal(dates.size)
    values[rng.random(dates.size) < 0.1] = np.nan
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = knowledge_base["florida_current_days_ahead_v1"]
    outcomes = cable_forecast.run_scenario(knowledge_base, scenario, dates, values)
    found = {outcome.variant: outcome for outcome in outcomes}
    tomorrow = found["tomorrow"]
    assert 0.15 <= tomorrow.extra["alpha_min"] <= tomorrow.extra["alpha_max"] <= 0.3
    # the last reading misses by its noise as well: 2 + 0.05 against 1 / (1 − α)
    assert tomorrow.error == pytest.approx(1.25, rel=0.05)
    assert tomorrow.baseline_error == pytest.approx(2.05, rel=0.05)
    assert found["baseline"].extra["leads_won"] == 10
    assert found["baseline"].extra["first_lead_won_d"] == 1
    # too long a memory cannot keep up with the walk
    assert found["memory_of_a_hundred_days"].error > found["baseline"].error


@needs_the_knowledge_base
def test_no_setting_is_chosen_on_the_years_ahead():
    # a season and a departure that fades; the years held out are then replaced
    rng = np.random.default_rng(1)
    dates = np.arange(np.datetime64("1990-01-01"), np.datetime64("2006-01-01"))
    departure = np.zeros(dates.size)
    for day in range(1, dates.size):
        departure[day] = 0.8 * departure[day - 1] + rng.standard_normal()
    values = 30.0 + 3.0 * np.sin(2.0 * np.pi * np.arange(dates.size) / YEAR) + departure
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    entry = knowledge_base["florida_current_days_ahead_v1"]
    scenario = {**entry, "held_out_years": [[2001, 2005]]}
    ahead = dates >= np.datetime64("2001-01-01")
    garbled = np.where(ahead, 100.0 + 50.0 * rng.standard_normal(dates.size), values)
    found, other = (
        {
            outcome.variant: outcome
            for outcome in cable_forecast.run_scenario(
                knowledge_base, scenario, dates, readings
            )
        }
        for readings in (values, garbled)
    )
    for variant in found:
        assert found[variant].extra["alpha_min"] == other[variant].extra["alpha_min"]
    # Σ_τ (1 − 0.64^τ) / 10 of the variance 1 / 0.36, the best a forecast can do here
    best = np.mean(1.0 - 0.64 ** np.arange(1, 11)) / 0.36
    fading = found["season_apart_and_fading"]
    assert fading.baseline_error == pytest.approx(best, rel=0.1)
    assert fading.error == pytest.approx(best, rel=0.1)
    # the season alone misses by all of the departure
    season = found["against_the_season"]
    assert season.baseline_error == pytest.approx(1.0 / 0.36, rel=0.1)
