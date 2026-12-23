"""The height box's sentences: the buoys' reader, each step against a closed form, and
each runner on synthetic maps whose answer is known."""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from geobench.kb import knowledge
from geobench.kb.backends.numpy import ocean
from geobench.kb.runners import sea_height
from geobench.worlds.observers import drifters
from geobench.worlds.observers.gridded import DailyMaps


ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_BASE = ROOT / "references" / "geoknowledge" / "kb"
SCENARIOS = ROOT / "configs" / "scenarios"
needs_the_knowledge_base = pytest.mark.skipif(
    not KNOWLEDGE_BASE.exists(), reason="the geoknowledge submodule is not checked out"
)
START = datetime.date(2018, 1, 1).toordinal()
MIDNIGHT = 1514764800  # 1 January 2018, in seconds since 1970


def _scenario(name: str, keep: tuple[str, ...] = (), **changes) -> dict:
    scenario = yaml.safe_load((SCENARIOS / f"{name}.yaml").read_text())
    if keep:
        scenario["variants"] = [v for v in scenario["variants"] if v["id"] in keep]
    return scenario | changes


def _maps(values: np.ndarray, start: int = START, apart: int = 1) -> DailyMaps:
    days, rows, columns = values.shape
    return DailyMaps(
        start + apart * np.arange(days),
        36.0 + 0.25 * np.arange(rows),
        -60.0 + 0.25 * np.arange(columns),
        values,
    )


def _box(height: np.ndarray, mean: tuple[float, float] = (0.0, 0.0)):
    # the product's full current of every seventh day: the mean and the height's own
    maps = _maps(height)
    own = ocean.slope_currents(height, maps.latitudes, 9.81)[:, ::7]
    east, north = (_maps(own[i] + mean[i], apart=7) for i in range(2))
    return sea_height.HeightBox(maps, east, north)


def _eddies(days: int, side: int, rng: np.random.Generator) -> np.ndarray:
    # smooth height that changes from one week to the next   [m]
    rows, columns = np.indices((side, side)) / side
    height = np.zeros((days, side, side))
    for _ in range(6):
        k, m, turn, speed = rng.uniform((2, 2, 0, 0.2), (6, 6, 6.28, 0.5))
        phase = k * rows + m * columns + turn + speed * np.arange(days)[:, None, None]
        height += 0.1 * np.sin(phase)
    return height


# --- the buoys ---


def test_only_the_fixes_in_the_box_are_kept_with_their_buoy(monkeypatch):
    # two chunks of three fixes; the drogue's column is one chunk of six
    columns = {
        "rowsize": ([np.array([4, 2])], 2),
        "id": ([np.array([7, 9])], 2),
        "time": (
            [MIDNIGHT + 21600.0 * np.arange(3), MIDNIGHT + 21600.0 * np.arange(3)]
        ),
        "lat": ([np.array([36.0, 36.1, 50.0]), np.array([36.3, 36.4, 36.5])]),
        "lon": ([np.array([-60.0, -60.1, -60.2]), np.array([-60.3, 10.0, -60.5])]),
        "drogue_status": ([np.array([1, 1, 1, 0, 0, 1])], 6),
    }
    columns = {k: v if isinstance(v, tuple) else (v, 3) for k, v in columns.items()}

    def download(address: str) -> bytes:
        _, name, part = address.rsplit("/", 2)
        chunks, size = columns[name]
        if part == ".zarray":
            kind = chunks[0].dtype.str
            array = {"chunks": [size], "dtype": kind, "compressor": {"id": "none"}}
            return json.dumps(array).encode()
        return chunks[int(part)].tobytes()

    # numcodecs is only in the environment records, so its part is stated here
    codec = SimpleNamespace(decode=lambda content: content)
    monkeypatch.setitem(
        sys.modules, "numcodecs", SimpleNamespace(get_codec=lambda config: codec)
    )
    kept = drifters.kept_fixes(
        download,
        "https://store",
        chunks=[0, 1],
        box={"lat": [35.0, 40.0], "lon": [-65.0, -55.0]},
        days=["2018-01-01", "2018-01-02"],
    )
    assert kept.decode().splitlines() == [
        "buoy,seconds,latitude,longitude,drogued",
        f"7,{MIDNIGHT},36.00000,-60.00000,1",
        f"7,{MIDNIGHT},36.30000,-60.30000,0",
        f"7,{MIDNIGHT + 21600},36.10000,-60.10000,1",
        f"9,{MIDNIGHT + 43200},36.50000,-60.50000,1",
    ]


def test_a_day_counts_only_with_a_fix_at_both_ends(tmp_path):
    # one buoy goes north by a tenth of a degree a fix; its second day has no last fix
    fixes = [(7, i, 36.0 + 0.1 * i, i < 3) for i in range(8)]
    # another starts where the first stopped
    fixes += [(9, i, 40.0, True) for i in range(5)]
    # a third misses a fix in the middle of its day, which changes neither end
    fixes += [(11, i, 38.0, True) for i in (0, 1, 3, 4)]
    lines = ["buoy,seconds,latitude,longitude,drogued"]
    lines += [
        f"{b},{MIDNIGHT + 21600 * i},{y},{-60.0},{int(d)}" for b, i, y, d in fixes
    ]
    path = tmp_path / "drifters.csv"
    path.write_text("\n".join(lines))
    day = drifters.read_drift(path, 24)
    assert day.buoys.tolist() == [7, 9, 11]
    assert day.dates.tolist() == [START, START, START]
    assert day.latitudes.tolist() == pytest.approx([36.2, 40.0, 38.0])
    # 0.4° of latitude are 44.48 km
    np.testing.assert_allclose(day.currents[0], [0.0, 44478.0 / 86400.0], rtol=1e-3)
    # the drogue has to be on at both ends
    assert day.drogued.tolist() == [False, True, True]
    assert drifters.read_drift(path, 6).dates.size == 7 + 4 + 2


# --- the steps ---


def test_a_plane_slope_gives_the_current_of_its_latitude():
    latitudes = 36.0 + 0.25 * np.arange(5)
    # a centimetre up for every cell to the north, and two for every cell to the east
    rows, columns = np.indices((5, 5))
    height = 0.01 * rows + 0.02 * columns
    east, north = ocean.slope_currents(height[None], latitudes, 9.81)[:, 0]
    f = 2.0 * 7.2921e-5 * np.sin(np.deg2rad(latitudes))[:, None]
    cell = 0.25 * 111_195.0
    np.testing.assert_allclose(east, np.broadcast_to(-9.81 / f * 0.01 / cell, (5, 5)))
    across = cell * np.cos(np.deg2rad(latitudes))[:, None]
    np.testing.assert_allclose(north, np.broadcast_to(9.81 / f * 0.02 / across, (5, 5)))


def test_the_mean_current_is_what_the_full_one_adds():
    height = _eddies(30, 8, np.random.default_rng(0))
    box = _box(height, mean=(0.3, -0.1))
    own = ocean.slope_currents(height, box.height.latitudes, 9.81)
    mean = sea_height.mean_current(box, own)
    np.testing.assert_allclose(mean[0], 0.3)
    np.testing.assert_allclose(mean[1], -0.1)


def test_a_field_moves_with_the_current_of_each_day():
    latitudes = 36.0 + 0.25 * np.arange(12)
    field = np.exp(-((np.indices((12, 12)) - 5.0) ** 2).sum(axis=0) / 4.0)
    # northward by a cell on the first day, and by a cell back on the second
    speed = 0.25 * 111_195.0 / 86400.0
    currents = np.zeros((2, 2, 12, 12))
    currents[1, 0], currents[1, 1] = speed, -speed
    one = ocean.carried(field, currents[:, :1], latitudes, 1, 24)
    np.testing.assert_allclose(one[1:], field[:-1], atol=1e-10)
    back = ocean.carried(field, currents, latitudes, 2, 24)
    np.testing.assert_allclose(back[1:-1], field[1:-1], atol=1e-10)
    # one day's current goes on for as long as it is asked to
    three = ocean.carried(field, currents[:, :1], latitudes, 3, 24)
    np.testing.assert_allclose(three[3:], field[:-3], atol=1e-10)


# --- the runners ---


@needs_the_knowledge_base
def test_the_buoys_tell_todays_height_from_an_old_one():
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    rng = np.random.default_rng(1)
    height = _eddies(160, 12, rng)
    box = _box(height, mean=(0.2, 0.0))
    own = ocean.slope_currents(height, box.height.latitudes, 9.81)
    # buoys at the centres of cells, which go exactly as the height says
    count = 2000
    days, rows, columns = (rng.integers(size, size=count) for size in height.shape)
    drift = drifters.Drift(
        buoys=rng.integers(20, size=count),
        dates=START + days,
        latitudes=box.height.latitudes[rows],
        longitudes=box.height.longitudes[columns],
        currents=own[:, days, rows, columns].T + np.array([0.2, 0.0]),
        drogued=rng.random(count) < 0.5,
    )
    scenario = _scenario("currents_seen_by_buoys_v1")
    outcomes = sea_height.run_buoys(
        knowledge_base, scenario, box, {24: drift, 6: drift}
    )
    found = {outcome.variant: outcome for outcome in outcomes}
    assert found["baseline"].error == pytest.approx(0.0, abs=1e-12)
    assert found["baseline"].extra["buoy_over_height"] == pytest.approx(1.0)
    # without the mean current, what is missed is the mean current
    assert found["without_the_mean_current"].error == pytest.approx(0.04)
    assert found["height_of_thirty_days_before"].skill < 0.5
    drogued = found["buoys_with_their_drogue"].extra["cases"]
    assert drogued == drift.drogued.sum()
    # the buoys go as the height says, so both ways find the same days
    by_height = found["where_the_height_says_fast"].extra["cases"]
    assert by_height == found["the_fastest_tenth"].extra["cases"]
    assert found["the_fastest_tenth"].extra["cases"] == pytest.approx(200, abs=2)


@needs_the_knowledge_base
def test_temperature_that_drifts_is_carried_and_a_part_of_the_move_is_learned():
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    rng = np.random.default_rng(2)
    days, side = 48, 24
    latitudes = 36.0 + 0.25 * np.arange(side)
    # the mean current goes north by half a cell a day, and the height adds nothing
    speed = 0.5 * 0.25 * 111_195.0 / 86400.0
    box = _box(np.zeros((days, side, side)), mean=(0.0, speed))
    rows, columns = np.indices((side, side)).astype(float)
    turns = rng.uniform(0.0, 6.28, 3)

    def warmth(day: float) -> np.ndarray:
        back = rows - 0.5 * day
        return sum(
            np.sin(0.5 * back + 0.3 * i * columns + t) for i, t in enumerate(turns)
        )

    values = np.stack([15.0 + warmth(day) for day in range(days)])
    years_before = 15.0 + rng.standard_normal((800, side, side))
    temperature = _maps(np.concatenate([years_before, values]), START - 800)
    np.testing.assert_allclose(temperature.latitudes, latitudes)
    names = (
        "baseline",
        "currents_reversed",
        "a_share_of_the_move",
        "satellite_readings",
    )
    scenario = _scenario("temperature_carried_three_days_v1", names, seasons=2)
    outcomes = sea_height.run_carried(
        knowledge_base, scenario, box, temperature, _maps(values)
    )
    found = {outcome.variant: outcome for outcome in outcomes}
    assert found["baseline"].skill > 0.99
    assert found["baseline"].extra["front_kept"] == pytest.approx(1.0, abs=0.02)
    assert found["currents_reversed"].skill < -1.0
    assert found["a_share_of_the_move"].extra["share_of_the_move"] == pytest.approx(
        1.0, abs=0.02
    )
    # the whole move is right, so the share learned is all of it
    assert found["a_share_of_the_move"].skill == pytest.approx(
        found["baseline"].skill, abs=0.01
    )
    # here the satellite reads the same maps
    assert found["satellite_readings"].error == found["baseline"].error


@needs_the_knowledge_base
def test_temperature_helps_only_when_it_shares_the_heights_patterns():
    knowledge_base = knowledge.load(KNOWLEDGE_BASE, SCENARIOS)
    rng = np.random.default_rng(3)
    days, side = 120, 16
    # two patterns whose strength jumps from day to day, so that no line in time helps
    strength = rng.standard_normal((days, 2))
    height, warmth = (
        (strength @ rng.standard_normal((2, side * side))).reshape(days, side, side)
        for _ in range(2)
    )
    years_before = rng.standard_normal((800, side, side))
    temperature = _maps(np.concatenate([years_before, warmth]), START - 800)
    names = (
        "baseline",
        "against_a_line_in_time",
        "against_the_temperature_of_another_day",
    )
    scenario = _scenario(
        "height_helped_by_temperature_v1",
        names,
        seasons=2,
        # holes as wide as the box: the height of a hidden day says nothing at all
        holes={"count": 1, "side": 8, "days": 10, "repeats": 1},
        modes=[2],
    )
    outcomes = sea_height.run_shared_patterns(
        knowledge_base, scenario, _box(height), temperature
    )
    found = {outcome.variant: outcome for outcome in outcomes}
    for outcome in found.values():
        assert outcome.skill > 0.9, outcome.variant
    assert len(found["baseline"].split_skills) == 2
