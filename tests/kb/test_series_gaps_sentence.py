"""The Florida Current sentence: the smoother against a dense Gaussian process, and the
fill of days withheld from a record."""

from __future__ import annotations

import numpy as np
import pytest

from geobench.kb.backends.numpy import series
from geobench.kb.runners import series_gaps
from geobench.worlds.observers.cable import read_dated_transport
from geobench.worlds.referees.linear_system import run_system


PRIOR = series.ExponentialCovariance(32.0, 9.0, 8.0, 1.0)
SEARCH = {
    "time_scale": (20.0, 0.1, 4000.0),
    "variance_share": (0.9, 0.01, 100.0),
    "noise_share": (0.1, 1e-5, 1.0),
}


def _autoregression(count: int, time_scale: float, rng) -> np.ndarray:
    # unit variance; the referee keeps modes in pairs, and one is enough here
    kept = np.exp(-1.0 / time_scale)
    modes = run_system(kept * np.eye(2), count, rng)
    return np.sqrt(1.0 - kept**2) * modes[:, 0]


def _record(count: int) -> tuple[np.ndarray, np.ndarray]:
    # an AR(1) with PRIOR's moments, a fifth of its days missing
    rng = np.random.default_rng(3)
    state = 3.0 * _autoregression(count, PRIOR.time_scale, rng)
    values = 32.0 + state + rng.normal(size=count)
    values[rng.random(count) < 0.2] = np.nan
    return np.arange(count, dtype=float), values


def test_the_smoother_is_the_gaussian_process_given_every_reading():
    days, values = _record(300)
    mean, variance = series.kalman_smoother(days, values, PRIOR)
    dense_mean, dense_variance = series.gaussian_process(days, values, PRIOR)
    np.testing.assert_allclose(mean, dense_mean, atol=1e-9)
    np.testing.assert_allclose(variance, dense_variance, atol=1e-9)


def test_the_paths_are_draws_of_the_gaussian_process():
    days, values = _record(60)
    # a gap of ten days, across which a path has to hold together
    values[20:30] = np.nan
    paths = series.smoother_paths(days, values, PRIOR, 20000, np.random.default_rng(0))
    mean, variance = series.kalman_smoother(days, values, PRIOR)
    np.testing.assert_allclose(paths.mean(axis=0), mean, atol=0.1)
    np.testing.assert_allclose(paths.var(axis=0), variance, rtol=0.06)
    # two days of one path: the covariance given the readings, by conditioning
    read = np.isfinite(values)
    kernel = PRIOR.variance * np.exp(-np.abs(np.subtract.outer(days, days)) / 8.0)
    noisy = kernel[np.ix_(read, read)] + PRIOR.noise_variance * np.eye(read.sum())
    given = kernel - kernel[:, read] @ np.linalg.solve(noisy, kernel[read])
    assert np.cov(paths[:, 23], paths[:, 26])[0, 1] == pytest.approx(
        given[23, 26], abs=0.15
    )


def test_the_filter_is_the_gaussian_process_given_the_past_alone():
    days, values = _record(300)
    passed = series.kalman_filter(days, values, PRIOR)
    past = np.where(days <= 200, values, np.nan)
    dense_mean, dense_variance = series.gaussian_process(days, past, PRIOR)
    assert np.isclose(PRIOR.mean + passed.mean[200], dense_mean[200])
    assert np.isclose(passed.variance[200], dense_variance[200])
    # and it is not the answer given every reading
    every_mean, _ = series.gaussian_process(days, values, PRIOR)
    assert not np.isclose(PRIOR.mean + passed.mean[200], every_mean[200])


def test_the_fit_finds_the_covariance_the_record_was_drawn_from():
    days, values = _record(4000)
    fitted = series.fit_covariance(days, values, **SEARCH)
    # τ's standard error over 4000 days is about τ √(2 τ / T) = 6 %
    assert abs(fitted.time_scale / PRIOR.time_scale - 1.0) < 0.25
    assert abs(fitted.variance / PRIOR.variance - 1.0) < 0.25


def test_the_fit_holds_when_the_readings_carry_no_noise():
    # the cable's daily means are filtered, so their noise is next to nothing; a search
    # without bounds ran off to a random walk there
    rng = np.random.default_rng(5)
    values = _autoregression(4000, 14.0, rng)
    fitted = series.fit_covariance(np.arange(4000.0), values, **SEARCH)
    assert abs(fitted.time_scale / 14.0 - 1.0) < 0.35
    assert fitted.noise_variance < 0.01


def test_withheld_blocks_are_whole_and_were_read():
    _, values = _record(1000)
    values[:500] = 32.0
    held = series_gaps.withhold_blocks(values, 0.1, 10, np.random.default_rng(0))
    assert np.isfinite(values[held]).all()
    assert set(held.reshape(-1, 10).sum(axis=1)) == {0, 10}


def test_the_yearly_files_make_one_series_with_every_day(tmp_path):
    (tmp_path / "1998.dat").write_text("% [Sv]\n 1998 12 30 NaN\n 1998 12 31 30.5\n")
    (tmp_path / "2000.dat").write_text("% [Sv]\n 2000 1 1 NaN 2\n 2000 1 2 31.0 1\n")
    dates, values = read_dated_transport(tmp_path.iterdir())
    # 31 December 1998 to 2 January 2000, the year without a file left empty
    assert dates[-1] - dates[0] == np.timedelta64(367, "D")
    assert (values[0], values[-1]) == (30.5, 31.0)
    assert np.isnan(values[1:-1]).all()
    with pytest.raises(ValueError, match="two readings"):
        read_dated_transport([tmp_path / "1998.dat"] * 2)


def test_a_record_drawn_from_the_covariance_is_held_as_often_as_the_interval_says(
    knowledge_base,
):
    days, values = _record(6000)
    scenario = {**knowledge_base["florida_current_gaps_v1"], "dense_check_days": 200}
    kept = {}
    baseline, too_long = series_gaps.run_scenario(
        knowledge_base, scenario, days, values, kept.__setitem__
    )
    assert baseline.passed
    assert not too_long.passed
    assert max(baseline.smoother_gap, baseline.filter_gap) < 1e-9
    # what was saved gives the same score, and keeps the readings that were given
    assert set(kept) == {"baseline", "time_scale_ten_times_too_long"}
    saved = kept["baseline"]
    errors = (saved.prediction - saved.reference)[saved.judged]
    assert np.sqrt(np.mean(errors**2)) == pytest.approx(baseline.error)
    np.testing.assert_array_equal(saved.rival[saved.seen], values[saved.seen])
    np.testing.assert_array_equal(saved.seen, np.isfinite(values) & ~saved.judged)
