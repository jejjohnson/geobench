"""The Spanish network's sentences: the reader, each step against a closed form, and
each runner on a synthetic network whose answer is known."""

from __future__ import annotations

import datetime
import gzip

import numpy as np
import pytest
from scipy import optimize

from geobench.kb.backends.numpy import kernels, scattered, search
from geobench.kb.runners import station_maps
from geobench.worlds.observers import station
from geobench.worlds.referees.random_field import matern32_covariance


def _network(seed: int = 0, count: int = 160) -> station.StationNetwork:
    # a smooth field on top of a lapse rate, and rain that follows the temperature
    rng = np.random.default_rng(seed)
    positions = rng.uniform(0.0, 1000.0, (count, 2))
    heights = rng.uniform(0.0, 2000.0, count)
    covariance = matern32_covariance(positions, positions, 400.0, 4.0)
    field = np.linalg.cholesky(covariance + 1e-6 * np.eye(count)) @ rng.normal(
        size=count
    )
    highest = 25.0 - 0.006 * heights + field + rng.normal(scale=0.3, size=count)
    log_rain = 6.5 - 0.1 * (highest - 20.0) + rng.normal(scale=0.1, size=count)
    names = tuple(f"S{index:03d}" for index in range(count))
    return station.StationNetwork(names, positions, heights, highest, np.exp(log_rain))


@pytest.fixture(scope="module")
def network() -> station.StationNetwork:
    return _network()


# --- the reader ---


def test_a_network_is_read_as_the_mean_of_its_months(tmp_path):
    # station A: 10 °C up to June, 20 °C after; B's longitude lost its sign, and its
    # rain was read on every day of the year but those of February
    rows = []
    for day in range(365):
        date = datetime.date(2010, 1, 1) + datetime.timedelta(days=day)
        value = 100 if date.month <= 6 else 200
        rows.append(f"AAAAAAAAAAA,{date:%Y%m%d},TMAX,{value},,,E,")
        rows.append(f"BBBBBBBBBBB,{date:%Y%m%d},TMAX,150,,,E,")
        rows.append(f"AAAAAAAAAAA,{date:%Y%m%d},PRCP,20,,,E,")
        if date.month != 2:
            rows.append(f"BBBBBBBBBBB,{date:%Y%m%d},PRCP,20,,,E,")
    readings, places = tmp_path / "stations.csv", tmp_path / "list.txt"
    readings.write_text("\n".join(rows) + "\n")
    places.write_text(
        "AAAAAAAAAAA  40.0000   -3.0000  600.0    A\n"
        "BBBBBBBBBBB  40.0000    1.0000   10.0    B\n"
    )

    def read_with(share):
        return station.read_network(
            readings,
            places,
            days_share=share,
            centre_latitude=40.0,
            west_not_east=["BBBBBBBBBBB"],
        )

    read = read_with(0.9)
    assert read.highest.tolist() == [15.0, 15.0]
    assert read.heights.tolist() == [600.0, 10.0]
    assert read.positions[1, 0] == pytest.approx(read.positions[0, 0] / 3.0)
    # nine days in ten are there, and still a month is missing
    assert read.yearly_rain[0] == pytest.approx(2.0 * 365.25)
    assert np.isnan(read.yearly_rain[1])


def _row(date: str, value: int, flag: str = "", station: str = "S") -> list[str]:
    return [station, date, "TMAX", str(value), "", flag, "E", ""]


def _true_dates(folder, rows: list[list[str]]) -> list[list[str]]:
    path = folder / "stations.csv"
    path.write_text("".join(",".join(row) + "\n" for row in rows))
    return list(station.rows_with_true_dates(path))


def test_swapped_days_and_months_are_put_right(tmp_path):
    # as in 2019: January to June hold days 1 to 6 alone, and 5 February is 2 May
    halves = [
        _row(f"2019{month:02d}{day:02d}", 10 * day + month, "I" if day == 3 else "")
        for month in range(1, 7)
        for day in range(1, 7)
    ]
    july = [_row("20190704", 300), _row("20190720", 310)]
    fixed = _true_dates(tmp_path, halves + july)
    assert len(fixed) == 38
    # each reading was written as 10 · true month + true day
    for row in fixed[:36]:
        assert int(row[3]) == 10 * int(row[1][4:6]) + int(row[1][6:])
        assert row[5] == ("I" if row[1][4:6] == "03" else "")
    assert fixed[36:] == july


def test_a_swapped_copy_of_a_reading_is_dropped(tmp_path):
    # as in 2016: days 7 to 12 of January to June repeat July to December
    true = [
        _row(f"2016{m:02d}{d:02d}", m + d) for m in range(7, 13) for d in range(1, 31)
    ]
    copies = [
        _row(f"2016{d:02d}{m:02d}", m + d) for m in range(7, 13) for d in range(1, 7)
    ]
    assert _true_dates(tmp_path, copies + true) == true


@pytest.mark.parametrize("extra", ["20190313", None])
def test_right_dates_are_left_alone(tmp_path, extra):
    # one reading after day 12, or a month without any, and nothing is moved; nor is
    # another station's year
    months = range(1, 7) if extra else range(1, 6)
    rows = [_row(f"2019{month:02d}02", month) for month in months]
    rows += [_row(extra, 9)] if extra else []
    other = [_row(f"2019{m:02d}03", m, station="T") for m in range(1, 7)]
    fixed = _true_dates(tmp_path, rows + other)
    assert fixed[: len(rows)] == rows
    assert [row[1] for row in fixed[len(rows) :]][:2] == ["20190301", "20190302"]


def test_a_network_is_read_with_its_true_dates(tmp_path):
    # 2019 as it should be read: 10 °C in January, 11 °C in February and so on
    rows = []
    for day in range(365):
        date = datetime.date(2019, 1, 1) + datetime.timedelta(days=day)
        value = 90 + 10 * date.month
        if date.month > 6:
            rows.append(f"AAAAAAAAAAA,{date:%Y%m%d},TMAX,{value},,,E,")
        elif date.day <= 6:
            rows.append(f"AAAAAAAAAAA,{date:%Y%d%m},TMAX,{value},,,E,")
    # with one flagged day, January's mean still has to be 10 °C
    rows[1] = rows[1].replace(",,,E,", ",,I,E,")
    readings, places = tmp_path / "stations.csv", tmp_path / "list.txt"
    readings.write_text("\n".join(rows) + "\n")
    places.write_text("AAAAAAAAAAA  40.0000   -3.0000  600.0    A\n")
    read = station.read_network(readings, places, days_share=0.9, centre_latitude=40.0)
    assert read.highest[0] == pytest.approx(np.mean(9.0 + np.arange(1, 13)))


def test_a_station_with_too_few_highs_is_refused(tmp_path):
    readings, places = tmp_path / "stations.csv", tmp_path / "list.txt"
    readings.write_text("AAAAAAAAAAA,20100101,PRCP,20,,,E,\n")
    places.write_text("AAAAAAAAAAA  40.0000   -3.0000  600.0    A\n")
    with pytest.raises(ValueError, match="too few daily highs"):
        station.read_network(readings, places, days_share=0.9, centre_latitude=40.0)


def test_the_rows_kept_start_at_a_day_too():
    rows = b"S,20091231,TMAX,1,,,E,\nS,20100101,TMAX,2,,,E,\n"
    day = datetime.date(2010, 1, 1)
    kept = station.kept_rows(gzip.compress(rows), ["TMAX"], day, day)
    assert kept == b"S,20100101,TMAX,2,,,E,\n"


# --- the steps ---


def test_distance_weights_keep_to_the_nearest_when_asked():
    where = np.array([[1.0], [2.0], [100.0]])
    values = np.array([0.0, 5.0, 1e6])
    cell = np.zeros((1, 1))
    near = scattered.inverse_distance_weighting(values, where, cell, 2.0, neighbours=2)
    # weights 1 and 1/4
    assert near[0] == pytest.approx(1.0)
    assert scattered.inverse_distance_weighting(values, where, cell, 2.0)[0] > 50.0


def test_the_correlation_is_that_of_the_covariance_the_map_uses():
    distance = np.linspace(0.0, 500.0, 11)
    k = matern32_covariance(distance[:, None], np.zeros((1, 1)), 150.0, 1.0)[:, 0]
    assert np.allclose(scattered._correlation(distance, 150.0), k)


def test_the_variogram_fit_gives_back_the_covariance_it_was_drawn_from():
    distance = np.linspace(10.0, 500.0, 25)
    truth = scattered.MaternCovariance(4.0, 150.0, 0.5)
    k = matern32_covariance(distance[:, None], np.zeros((1, 1)), 150.0, 4.0)[:, 0]
    fitted = scattered.fit_variogram(
        distance,
        4.5 - k,
        np.ones(25),
        variance=(1.0, 0.01, 100.0),
        length_scale=(100.0, 10.0, 5000.0),
        noise_variance=(0.1, 0.001, 10.0),
    )
    assert fitted.variance == pytest.approx(truth.variance, rel=0.02)
    assert fitted.length_scale == pytest.approx(truth.length_scale, rel=0.02)
    assert fitted.noise_variance == pytest.approx(truth.noise_variance, rel=0.05)


def test_the_likeliest_covariance_is_no_less_likely_than_the_truth():
    rng = np.random.default_rng(1)
    where = rng.uniform(0.0, 1000.0, (200, 2))
    covariance = matern32_covariance(where, where, 100.0, 4.0) + 0.5 * np.eye(200)
    values = np.linalg.cholesky(covariance) @ rng.normal(size=200)
    fitted = scattered.likeliest_covariance(
        where,
        values,
        variance=(1.0, 0.01, 100.0),
        length_scale=(200.0, 1.0, 5000.0),
        noise_variance=(0.1, 0.001, 10.0),
    )

    def cost(variance, length_scale, noise):
        k = matern32_covariance(where, where, length_scale, variance)
        k += noise * np.eye(200)
        return values @ np.linalg.solve(k, values) + np.linalg.slogdet(k)[1]

    found = cost(fitted.variance, fitted.length_scale, fitted.noise_variance)
    assert found <= cost(4.0, 100.0, 0.5)
    assert 50.0 < fitted.length_scale < 200.0


def test_the_process_is_the_dense_posterior():
    rng = np.random.default_rng(2)
    x, asked = rng.normal(size=(30, 3)), rng.normal(size=(5, 3))
    y = rng.normal(size=30)
    kernel = kernels.SquaredExponential(2.0, 1.5, 0.3)
    mean, variance = kernels.gaussian_process_regression(x, y, asked, kernel)

    def k(a, b):
        squared = np.sum((a[:, None] - b[None]) ** 2, axis=-1)
        return 2.0 * np.exp(-squared / (2.0 * 1.5**2))

    gain = k(asked, x) @ np.linalg.inv(k(x, x) + 0.3 * np.eye(30))
    assert np.allclose(mean, gain @ y)
    assert np.allclose(variance, 2.0 - np.sum(gain * k(asked, x), axis=1))


def test_the_kernel_fit_finds_the_noise_and_the_length_scale():
    rng = np.random.default_rng(3)
    # forty length scales, so that the record says how long one is
    x = rng.uniform(-20.0, 20.0, (300, 1))
    truth = kernels.SquaredExponential(1.0, 1.0, 0.04)
    y = truth.factor(x) @ rng.normal(size=300)
    fitted = kernels.likeliest_kernel(
        x,
        y,
        amplitude=(1.0, 0.01, 100.0),
        length_scale=(0.5, 0.1, 30.0),
        noise=(0.1, 0.001, 1.0),
    )
    assert fitted.noise == pytest.approx(0.04, rel=0.3)
    assert fitted.length_scale == pytest.approx(1.0, rel=0.3)


def test_the_estimates_go_back_to_the_stations_they_are_of():
    # the estimate of a station is its own number, whatever the order of the blocks
    numbers, blocks = np.arange(6.0), np.array([2, 0, 1, 0, 2, 1])
    found = station_maps._held_out(lambda held: numbers[held], blocks)
    assert found.tolist() == numbers.tolist()


def test_the_random_groups_are_of_nearly_equal_size():
    sizes = np.bincount(station_maps.random_blocks(23, 10, np.random.default_rng(0)))
    assert sorted(sizes) == [2] * 7 + [3] * 3


def test_a_search_that_stops_on_a_slope_is_refused(monkeypatch):
    def stopped(slope):
        return lambda *args, **options: optimize.OptimizeResult(
            x=np.zeros(1), jac=np.array([slope]), success=False, message="stopped"
        )

    monkeypatch.setattr(optimize, "minimize", stopped(1e-4))
    assert search.least_in_logs(np.sum, [(1.0, 0.1, 10.0)]).tolist() == [1.0]
    monkeypatch.setattr(optimize, "minimize", stopped(1.0))
    with pytest.raises(RuntimeError, match="did not converge"):
        search.least_in_logs(np.sum, [(1.0, 0.1, 10.0)])


# --- the runners, on a network whose answer is known ---


def test_a_field_of_known_kind_is_mapped_better_than_by_distance(
    knowledge_base, network
):
    scenario = dict(knowledge_base["spain_mean_high_map_v1"])
    scenario["grid_shifts_km"] = [[0, 0]]
    outcomes = {
        o.variant: o for o in station_maps.run_map(knowledge_base, scenario, network)
    }
    assert outcomes["baseline"].passed
    assert outcomes["far_from_the_line"].extra["stations"] == 16
    # a lapse rate of 6 °C a kilometre is most of the spread
    assert outcomes["height_left_in"].error > 3.0 * outcomes["baseline"].error
    assert outcomes["range_ten_times_too_short"].error > outcomes["baseline"].error


def test_the_held_out_temperatures_are_never_read(knowledge_base, network):
    settings = knowledge_base["spain_mean_high_map_v1"]["variogram"]
    held = np.arange(network.highest.size) < 20
    hidden = np.where(held, 1e6, network.highest)
    changed = station.StationNetwork(
        network.names, network.positions, network.heights, hidden, network.yearly_rain
    )
    assert np.array_equal(
        station_maps.map_highs(network, held, settings),
        station_maps.map_highs(changed, held, settings),
    )


def test_a_random_split_claims_too_little_where_stations_come_in_clusters(
    knowledge_base,
):
    # tight clusters of stations: a random station keeps a twin beside it
    base = _network(seed=4, count=40)
    rng = np.random.default_rng(5)
    twins = np.repeat(np.arange(40), 4)
    positions = base.positions[twins] + rng.normal(scale=3.0, size=(160, 2))
    highest = base.highest[twins] + rng.normal(scale=0.1, size=160)
    clustered = station.StationNetwork(
        tuple(f"S{index:03d}" for index in range(160)),
        positions,
        base.heights[twins],
        highest,
        base.yearly_rain[twins],
    )
    scenario = dict(knowledge_base["spain_error_on_unseen_regions_v1"])
    scenario["random_split"] = {"parts": 10, "draws": 2}
    scenario["grid_shifts_km"] = [[0, 0]]
    scenario["variants"] = scenario["variants"][:1]
    (blocked,) = station_maps.run_split(knowledge_base, scenario, clustered)
    assert blocked.extra["random_claim_over_truth"] < 0.5
    assert blocked.skill > 0.0


def test_rain_that_follows_a_line_is_held_as_often_as_promised(knowledge_base, network):
    scenario = dict(knowledge_base["spain_yearly_rain_v1"])
    scenario["variants"] = scenario["variants"][:2]
    scenario["grid_shifts_km"] = [[0, 0]]
    process, interval = station_maps.run_yearly_rain(knowledge_base, scenario, network)
    assert interval.extra["coverage"] == pytest.approx(0.9, abs=0.05)
    # the line is the truth here, so the process can at best come close to it
    assert process.skill == pytest.approx(0.0, abs=0.1)
