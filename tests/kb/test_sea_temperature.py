"""The temperature box's sentences: the reader, each step against a closed form, and
each runner on synthetic maps whose answer is known."""

from __future__ import annotations

import datetime
from pathlib import Path

import numpy as np
import pytest
import yaml

from geobench.kb import knowledge
from geobench.kb.backends.numpy import fields, gaps
from geobench.kb.runners import sea_temperature
from geobench.worlds.observers import gridded


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "references" / "geoknowledge" / "kb"
SCENARIOS = ROOT / "configs" / "scenarios"
needs_the_knowledge_base = pytest.mark.skipif(
    not KNOWLEDGE_BASE.exists(), reason="the geoknowledge submodule is not checked out"
)


def _dods(start: datetime.date, values: np.ndarray, latitudes: np.ndarray) -> bytes:
    # one variable on a grid, as ERDDAP writes it
    days, rows, columns = values.shape
    first = (start - datetime.date(1970, 1, 1)).days + 0.5
    arrays = [
        (values, ">f4"),
        (86400.0 * (first + np.arange(days)), ">f8"),
        (latitudes, ">f4"),
        (np.arange(columns, dtype=float), ">f4"),
    ]
    header = (
        "Dataset {\n  GRID {\n    ARRAY:\n"
        f"      Float32 sst[time = {days}][latitude = {rows}][longitude = {columns}];\n"
        f"    MAPS:\n      Float64 time[time = {days}];\n"
        f"      Float32 latitude[latitude = {rows}];\n"
        f"      Float32 longitude[longitude = {columns}];\n  }} sst;\n}} box;\nData:\n"
    )
    body = b"".join(
        np.array([array.size] * 2, ">i4").tobytes() + array.astype(kind).tobytes()
        for array, kind in arrays
    )
    return header.encode() + body


# --- the reader ---


def test_files_are_read_as_one_record_from_south_to_north(tmp_path):
    values = np.arange(24.0).reshape(4, 2, 3)
    values[3, 0, 0] = -999.0
    north_first = np.array([41.0, 40.0])
    late, early = tmp_path / "a.dods", tmp_path / "b.dods"
    early.write_bytes(_dods(datetime.date(2018, 12, 30), values[:2], north_first))
    late.write_bytes(_dods(datetime.date(2019, 1, 1), values[2:], north_first))
    maps = gridded.read_daily_maps([late, early], "sst", lowest=-5.0)
    assert maps.latitudes.tolist() == [40.0, 41.0]
    assert datetime.date.fromordinal(int(maps.dates[-1])) == datetime.date(2019, 1, 2)
    np.testing.assert_array_equal(maps.values[0], values[0, ::-1])
    assert np.isnan(maps.values[3, 1, 0])
    assert np.isnan(maps.values).sum() == 1
    assert maps.years.tolist() == [2018, 2018, 2019, 2019]


def test_a_missing_day_and_another_grid_are_refused(tmp_path):
    values, latitudes = np.zeros((2, 2, 2)), np.array([40.0, 41.0])
    first, second = tmp_path / "a.dods", tmp_path / "b.dods"
    first.write_bytes(_dods(datetime.date(2018, 1, 1), values, latitudes))
    second.write_bytes(_dods(datetime.date(2018, 1, 4), values, latitudes))
    with pytest.raises(ValueError, match="a day is missing"):
        gridded.read_daily_maps([first, second], "sst", lowest=-5.0)
    # every n-th map of an archive that lacks days may step unevenly, but not twice
    uneven = gridded.read_daily_maps([first, second], "sst", -5.0, days_apart=None)
    assert np.diff(uneven.dates).tolist() == [1, 2, 1]
    with pytest.raises(ValueError, match="there twice"):
        gridded.read_daily_maps([first, first], "sst", -5.0, days_apart=None)
    second.write_bytes(_dods(datetime.date(2018, 1, 3), values, latitudes + 1.0))
    with pytest.raises(ValueError, match="do not share one latitude"):
        gridded.read_daily_maps([first, second], "sst", lowest=-5.0)


# --- the steps ---


def test_steepness_is_the_slope_of_a_plane():
    # 1 K per degree north and 2 K per degree east, at 60° N where a degree of longitude
    # is half as long
    latitudes, longitudes = np.array([59.9, 60.0, 60.1]), np.array([0.0, 0.1, 0.2])
    plane = latitudes[:, None] + 2.0 * longitudes
    found = fields.steepness(plane[None], latitudes, longitudes)[0, 1, 1]
    assert found == pytest.approx(np.hypot(1.0, 4.0) / 1.11195, rel=1e-6)


def test_a_cell_never_seen_stays_unknown():
    seen = np.array([[True, False], [False, False]])
    filled = fields.line_in_time(np.ones((2, 2)), seen)
    assert np.isnan(filled[:, 1]).all()
    assert filled[:, 0].tolist() == [1.0, 1.0]


# --- the runners ---


def _maps(values: np.ndarray, start: datetime.date) -> gridded.DailyMaps:
    days, rows, columns = values.shape
    return gridded.DailyMaps(
        start.toordinal() + np.arange(days),
        33.0 + 0.25 * np.arange(rows),
        -65.0 + 0.25 * np.arange(columns),
        values,
    )


def _two_patterns(days: int, periods: tuple[float, float]) -> np.ndarray:
    # two patterns, each with its own rhythm: rank 2, and wrong between two clear days
    rng = np.random.default_rng(0)
    time = np.arange(days)
    beats = np.column_stack([np.sin(2 * np.pi * time / period) for period in periods])
    return 15.0 + (beats @ rng.standard_normal((2, 64))).reshape(days, 8, 8)


def _scenario(name: str, **changes: object) -> dict:
    return yaml.safe_load((SCENARIOS / f"{name}.yaml").read_text()) | changes


def test_two_patterns_are_filled_exactly_and_enough_are_chosen():
    values = _two_patterns(60, (7.0, 11.0)).reshape(60, -1)
    rng = np.random.default_rng(1)
    observed = rng.random(values.shape) > 0.3
    hidden = np.where(observed, values, 1e6)
    filled, chosen = gaps.fill_by_patterns(
        hidden, observed, [1, 3], 500, 1e-7, 0.1, 1, rng
    )
    # the third holds what the mean of the clear days missed of the true mean
    assert chosen == 3
    # the hidden values, a million here, are never read
    np.testing.assert_allclose(filled, values, atol=0.05)


@needs_the_knowledge_base
def test_the_clouds_runner_tells_the_patterns_from_the_line():
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    scenario = _scenario(
        "gulf_stream_cloud_gaps_v1", seasons=2, modes=[2], iterations=300
    )
    # these clouds are scattered cells, and none stays for ten days
    scenario["variants"] = [v for v in scenario["variants"] if "gap_days" not in v]
    values = _two_patterns(120, (7.0, 11.0))
    clear = np.where(
        np.random.default_rng(2).random(values.shape) > 0.4, values, np.nan
    )
    start = datetime.date(2018, 1, 1)
    # the maps begin before the satellite's record does, and say what the season is
    early = np.concatenate([np.full((800, 8, 8), 15.0), values])
    kept = {}
    outcomes = sea_temperature.run_clouds(
        knowledge_base,
        scenario,
        _maps(early, start - datetime.timedelta(days=800)),
        _maps(clear, start),
        kept.__setitem__,
    )
    found = {outcome.variant: outcome for outcome in outcomes}
    assert found["baseline"].skill > 0.95
    assert found["baseline"].extra["front_kept"] == pytest.approx(1.0, abs=0.05)
    # the satellite reads the same maps here, so hiding its own readings says the same
    assert found["satellite_readings"].skill > 0.9
    assert found["one_pattern"].skill < found["baseline"].skill
    assert found["season_taken_out"].skill > 0.95
    assert len(found["baseline"].split_skills) == 2
    # the maps kept score as the run does
    assert set(kept) == {
        v["id"] for v in scenario["variants"] if v.get("save_fields", False)
    }
    for variant, saved in kept.items():
        assert saved.prediction.shape == saved.judged.shape
        assert np.unique(saved.splits).tolist() == [1, 2]
        assert not (saved.seen & saved.judged).any()
        for name, maps_of in (("rmse", "prediction"), ("baseline_rmse", "rival")):
            errors = (getattr(saved, maps_of) - saved.reference)[saved.judged]
            rmse = np.sqrt(np.mean(errors**2))
            assert rmse == pytest.approx(found[variant].extra[name])


@needs_the_knowledge_base
def test_the_forecast_runner_finds_a_rhythm_that_persistence_misses():
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    days = (datetime.date(2020, 1, 1) - datetime.date(2012, 1, 1)).days
    rng = np.random.default_rng(3)
    patterns = rng.standard_normal((2, 64))
    phase = 2 * np.pi * np.arange(days) / 40.0
    # a pattern that turns into the other and back in forty days
    values = np.column_stack([np.cos(phase), np.sin(phase)]) @ patterns
    values += 0.01 * rng.standard_normal(values.shape)
    maps = _maps(values.reshape(days, 8, 8), datetime.date(2012, 1, 1))
    scenario = _scenario("gulf_stream_temperature_forecast_v1")
    kept = {}
    outcomes = sea_temperature.run_forecast(
        knowledge_base, scenario, maps, kept.__setitem__
    )
    found = {outcome.variant: outcome for outcome in outcomes}
    assert found["baseline"].skill > 0.95
    assert len(found["baseline"].split_skills) == 4
    # a quarter of a turn later the pattern is uncorrelated with today's: ρ = 0, and the
    # rival's squared error is half that of keeping it
    ratio = found["against_a_fading_departure"].baseline_error
    assert ratio / found["baseline"].baseline_error == pytest.approx(0.5, abs=0.02)
    # the maps kept are the temperature itself, and score as the run does
    assert "along_the_front" not in kept
    saved = kept["against_a_fading_departure"]
    np.testing.assert_allclose(
        saved.reference, maps.values[saved.targets - maps.dates[0]], atol=1e-12
    )
    assert set(saved.targets - saved.starts) == {10}
    assert np.unique(saved.splits).tolist() == [1, 2, 3, 4]
    for name, maps_of in (("rmse", "prediction"), ("baseline_rmse", "rival")):
        errors = getattr(saved, maps_of) - saved.reference
        rmse = np.sqrt(np.mean(errors**2))
        assert rmse == pytest.approx(found["against_a_fading_departure"].extra[name])
