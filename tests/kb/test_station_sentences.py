"""The Madrid sentences: the reader, each step against a closed form, and each runner on
a synthetic station whose answer is known."""

from __future__ import annotations

import datetime
import gzip
import zipfile

import numpy as np
import pytest
from scipy import stats

from geobench.kb.backends.numpy import extremes, prediction
from geobench.kb.runners import held_out_years, hot_extremes, next_day
from geobench.worlds.observers import station


SPLITS = [[1970, 1979], [1980, 1989]]


def _station(years: int, seed: int = 0) -> station.StationRecord:
    # a yearly cycle, errors that last a day or two, and rain after a small range
    rng = np.random.default_rng(seed)
    start = datetime.date(1940, 1, 1)
    count = (datetime.date(1940 + years, 1, 1) - start).days
    dates = [start + datetime.timedelta(days=day) for day in range(count)]
    cycle = 20.0 - 12.0 * np.cos(2.0 * np.pi * np.arange(count) / 365.25)
    weather = np.zeros(count)
    for day in range(1, count):
        weather[day] = 0.7 * weather[day - 1] + rng.normal(scale=2.0)
    highest = cycle + weather
    spread = rng.uniform(2.0, 18.0, count)
    # P(rain tomorrow) = σ(4 − 2 log r)
    chance = 1.0 / (1.0 + np.exp(-(4.0 - 2.0 * np.log(spread))))
    rain = np.zeros(count)
    rain[1:] = 5.0 * (rng.random(count - 1) < chance[:-1])
    years_of, months_of = zip(*[(d.year, d.month) for d in dates], strict=True)
    return station.StationRecord(
        np.array(years_of), np.array(months_of), highest, highest - spread, rain
    )


@pytest.fixture(scope="module")
def record() -> station.StationRecord:
    return _station(50)


def _scenario(knowledge_base: dict, name: str) -> dict:
    return {**knowledge_base[name], "held_out_years": SPLITS}


# --- the readers ---


def test_the_rows_kept_are_the_days_up_to_the_pin_with_failed_readings_left_out(
    tmp_path,
):
    rows = [
        "S,20251229,TMAX,119,,,E,",
        "S,20251229,TMIN,20,,,E,",
        "S,20251231,TMAX,400,,I,E,",
        "S,20251231,PRCP,12,,,E,",
        "S,20251231,TAVG,60,,,E,",
        "S,20260101,TMAX,90,,,E,",
    ]
    content = gzip.compress("\n".join(rows).encode() + b"\n")
    until = datetime.date(2025, 12, 31)
    path = tmp_path / "station.csv"
    path.write_bytes(station.kept_rows(content, ["TMAX", "TMIN", "PRCP"], until))
    read = station.read_station(path)
    assert read.highest.size == 3
    assert read.highest[0] == 11.9
    # the day between is there and empty, and the reading that failed a check is gone
    assert np.isnan(read.highest[1:]).all()
    assert read.rain[2] == 1.2


def test_two_readings_of_one_day_are_refused(tmp_path):
    path = tmp_path / "station.csv"
    path.write_text("S,20251231,TMAX,119,,,E,\n" * 2)
    with pytest.raises(ValueError, match="two readings"):
        station.read_station(path)


def test_the_global_temperature_is_read_from_the_archive(tmp_path):
    path = tmp_path / "release.zip"
    name = "release/data/base/global_mean_temperatures/annual_averages.csv"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            name, "time,timebound_lower,timebound_upper,GMST\n1850.5,1850,1851,-0.046\n"
        )
    years, means = station.read_global_temperature(path)
    assert (years.tolist(), means.tolist()) == ([1850], [-0.046])


# --- the steps ---


def test_the_crps_of_a_normal_is_its_closed_form():
    levels = prediction.midpoint_levels(4000)
    quantiles = np.expand_dims(stats.norm.ppf(levels), 0)
    score = prediction.quantile_crps(quantiles, np.array([0.7]))
    # z (2 Φ(z) − 1) + 2 φ(z) − 1 / √π
    exact = 0.7 * (2 * stats.norm.cdf(0.7) - 1) + 2 * stats.norm.pdf(0.7)
    assert np.isclose(score[0], exact - 1 / np.sqrt(np.pi), atol=1e-3)


def test_the_likelihood_fit_finds_a_location_that_moves():
    rng = np.random.default_rng(1)
    warming = np.linspace(0.0, 1.5, 2000)
    maxima = stats.genextreme.rvs(
        0.2, loc=36.0 + 1.5 * warming, scale=1.5, random_state=rng
    )
    cost = extremes.gev_cost(maxima, warming)
    fitted = extremes.maximum_likelihood(cost, np.array([36.0, 0.0, 1.0, -0.1]))
    draws = extremes.laplace_draws(cost, fitted, 2000, rng)
    # each parameter within four of the fit's own standard errors
    truth = np.array([36.0, 1.5, 1.5, -0.2])
    assert (np.abs(fitted - truth) < 4.0 * draws.std(axis=0)).all()


def test_the_rate_fit_finds_a_rate_that_grows():
    rng = np.random.default_rng(2)
    time = np.arange(0.0, 100.0, 1.0 / 365.25) - 50.0
    rate = np.exp(1.0 + 0.01 * time)
    peaks = time[rng.random(time.size) < rate / 365.25]
    cost = extremes.peak_rate_cost(peaks, time, 1.0 / 365.25)
    fitted = extremes.maximum_likelihood(cost, np.array([0.0, 0.0]))
    draws = extremes.laplace_draws(cost, fitted, 2000, rng)
    assert (np.abs(fitted - [1.0, 0.01]) < 4.0 * draws.std(axis=0)).all()


def test_a_spell_counted_once_gives_the_chance_the_years_show():
    # spells of three hot days, two a year, each spell's days within a degree
    rng = np.random.default_rng(3)
    years, days = 400, 100
    temperature = np.full((years, days), 20.0) + rng.random((years, days))
    for year in range(years):
        for start in rng.choice(np.arange(5, 90, 10), size=2, replace=False):
            peak = 35.0 + rng.exponential(1.5)
            temperature[year, start : start + 3] = peak - np.array([0.5, 0.0, 0.5])
    time = np.arange(years * days) / days
    level = np.array([36.5])
    reached = np.mean(temperature.max(axis=1) > level)

    def chance(separation):
        given, _ = hot_extremes.chance_of_reaching(
            temperature.ravel(), time, 0.95, separation, level, time[::days], 50, rng
        )
        return float(np.mean(given))

    # the step inside is a day of 1 / 365.25 years, and a year here has 100
    scale = days / 365.25
    once = 1.0 - (1.0 - chance(1)) ** scale
    every = 1.0 - (1.0 - chance(None)) ** scale
    error = np.sqrt(reached * (1.0 - reached) / years)
    assert abs(once - reached) < 4.0 * error
    assert every - reached > 4.0 * error


# --- the runners, on a station whose answer is known ---


def test_a_station_whose_days_are_alike_is_held_as_often_as_promised(
    knowledge_base, record
):
    scenario = _scenario(knowledge_base, "madrid_next_day_interval_v1")
    baseline, each_season, _ = next_day.run_interval(knowledge_base, scenario, record)
    assert baseline.passed
    # the synthetic errors are as large in every season, so the promise holds in each
    assert each_season.passed


def test_rain_that_follows_the_curve_is_forecast_by_it(knowledge_base, record):
    scenario = _scenario(knowledge_base, "madrid_rain_tomorrow_v1")
    curve, binned, ends, _ = next_day.run_rain(knowledge_base, scenario, record)
    assert curve.passed
    assert binned.passed
    assert ends.passed
    assert curve.error < binned.error


def test_a_rain_strategy_selection_does_not_admit_is_refused(knowledge_base, record):
    scenario = _scenario(knowledge_base, "madrid_rain_tomorrow_v1")
    scenario["variants"] = [{**scenario["variants"][0], "strategy": "kriging"}]
    with pytest.raises(LookupError, match="does not admit"):
        next_day.run_rain(knowledge_base, scenario, record)


def test_a_station_that_warms_with_the_globe_is_forecast_by_it(knowledge_base):
    rng = np.random.default_rng(4)
    calendar = np.arange(1900, 1990)
    globe = np.linspace(0.0, 3.0, calendar.size)
    days = 365
    maxima = stats.genextreme.rvs(
        0.2, loc=36.0 + 2.0 * globe, scale=1.0, random_state=rng
    )
    highest = np.full((calendar.size, days), 10.0)
    highest[:, 200] = maxima
    years = np.repeat(calendar, days)
    flat = highest.ravel()
    record = station.StationRecord(years, np.ones_like(years), flat, flat, flat)
    # the smoothing reads the three years before the first
    calendar = np.arange(1897, 1990)
    globe = np.concatenate([np.zeros(3), globe])
    scenario = _scenario(knowledge_base, "madrid_hottest_day_v1")
    baseline, _ = hot_extremes.run_hottest_day(
        knowledge_base, scenario, record, calendar, globe
    )
    assert baseline.passed
    assert 1.0 < baseline.extra["slope_min"] < baseline.extra["slope_max"] < 3.0


def test_the_plan_a_runner_states_is_the_one_selection_puts_first(knowledge_base):
    scenario = knowledge_base["madrid_hot_years_v1"]
    with pytest.raises(KeyError, match="no notation"):
        held_out_years.require_plan(knowledge_base, scenario, ("l_moments_fit",))


def test_the_network_learns_a_bend_that_a_line_cannot(knowledge_base):
    pytest.importorskip("sklearn")
    # tomorrow is the size of today's departure from 20 °C, and noise
    rng = np.random.default_rng(5)
    values = np.zeros(6000)
    values[0] = 20.0
    for day in range(1, values.size):
        bend = 1.8 * abs(values[day - 1] - 20.0)
        values[day] = 30.0 - bend + rng.normal(scale=0.3)
    years = 1960 + np.arange(values.size) // 200
    record = station.StationRecord(years, years, values, values, values)
    scenario = _scenario(knowledge_base, "madrid_next_day_network_v1")
    scenario["variants"] = scenario["variants"][:1]
    (baseline,) = next_day.run_network(knowledge_base, scenario, record)
    assert baseline.skill > 0.5
