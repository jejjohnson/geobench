"""BFN-QG on a small box: QG held to maps, the two pulls, the blend of the windows, and
an eddy that a first guess misplaces.
It needs sesmax, which the `mapping` environment has."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_ocean", reason="needs sesmax")
jax = pytest.importorskip("jax")

import jax.numpy as jnp
from sesmax_ocean.qg import SeaLevelQGState

from geobench.kb.backends.geostack.altimeter_maps import (
    OptimalInterpolation,
    as_observations,
)
from geobench.kb.backends.geostack.nudged_maps import (
    BLOCKS,
    GainPull,
    NudgedQG,
    SpreadPull,
    blended,
    held_to,
    nudge_window,
)
from geobench.kb.backends.geostack.sea_level_qg import DAY, flat_grid, sea_level_qg


@pytest.fixture(autouse=True)
def _double():
    with jax.enable_x64(True):
        yield


START = np.datetime64("2017-01-01", "ns")
GRID = flat_grid({"lon": [298.0, 303.0], "lat": [36.0, 40.0]}, START, 25.0)
NORTH, EAST = np.meshgrid(GRID.y, GRID.x, indexing="ij")
PHYSICS = {"wave_speed": 2.7, "beta": True, "substeps": 4}


def _eddy(x: float, height: float = 0.4) -> np.ndarray:
    return height * np.exp(-((EAST - x) ** 2 + NORTH**2) / 80.0**2)


def _passes(maps: np.ndarray, count: int) -> xr.Dataset:
    """Daily maps read at random places and times."""
    rng = np.random.default_rng(0)
    days = xr.DataArray(
        maps, {"day": np.arange(len(maps)), "lat": GRID.lat, "lon": GRID.lon}
    )
    when = np.sort(rng.uniform(0.3, len(maps) - 1, count))
    lat, lon = rng.uniform(36.5, 39.5, count), rng.uniform(298.5, 302.5, count)
    place = {"day": when, "lat": lat, "lon": lon}
    level = days.interp({name: ("points", at) for name, at in place.items()})
    time = START + (1e9 * DAY * when).astype("m8[ns]")
    return xr.Dataset(
        {"level": ("points", level.values)},
        {"time": ("points", time), "lat": ("points", lat), "lon": ("points", lon)},
    )


def _rms(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error[:, 2:-3, 2:-3] ** 2)))


def test_qg_that_is_held_all_the_way_stays_on_the_maps():
    # an eddy that jumps east faster than QG would carry it
    maps = np.stack([_eddy(20.0 * day) for day in range(3)])
    model = held_to(sea_level_qg(GRID, maps, **PHYSICS), 2 * BLOCKS, 1.0)
    state = SeaLevelQGState(sea_level=jnp.asarray(maps[0]))
    for block in range(2 * BLOCKS):
        state = model.step(state, DAY / BLOCKS, t0=block * DAY / BLOCKS)
    np.testing.assert_allclose(state.sea_level, maps[2], atol=1e-10)


@pytest.mark.parametrize("both_ways", [False, True])
@pytest.mark.parametrize("pull", [GainPull(0.7, 1.0), SpreadPull(60.0, 0.1)])
def test_a_window_finds_an_eddy_that_its_first_map_misplaces(pull, both_ways):
    model = sea_level_qg(GRID, np.stack([_eddy(0.0)] * 5), **PHYSICS)
    state, truth = SeaLevelQGState(sea_level=jnp.asarray(_eddy(0.0))), [_eddy(0.0)]
    for block in range(4 * BLOCKS):
        state = model.step(state, DAY / BLOCKS, t0=block * DAY / BLOCKS)
        if block % BLOCKS == BLOCKS - 1:
            truth.append(np.asarray(state.sea_level))
    truth = np.stack(truth)
    guess = np.stack([_eddy(-40.0, 0.3)] * 5)
    found = nudge_window(
        sea_level_qg(GRID, guess, **PHYSICS),
        as_observations(_passes(truth, 600), GRID.plane, 1.0),
        GRID,
        pull,
        days=4,
        sweeps=2,
        both_ways=both_ways,
    )

    assert found.shape == truth.shape
    assert _rms(found - truth) < 0.5 * _rms(guess - truth)


def test_room_for_more_points_changes_nothing():
    maps = np.stack([_eddy(0.0)] * 3)
    seen = as_observations(_passes(maps + 0.1, 30), GRID.plane, 1.0)
    one, less, more = (
        nudge_window(
            sea_level_qg(GRID, maps, **PHYSICS),
            seen,
            GRID,
            SpreadPull(60.0, 0.1),
            days=2,
            sweeps=1,
            both_ways=False,
            most=most,
        )
        for most in (None, 1, 25)
    )
    # 32 bits can put more points in a block than were counted in 64
    np.testing.assert_allclose(less, one, atol=1e-12)
    np.testing.assert_allclose(more, one, atol=1e-12)


def test_a_map_near_the_end_of_a_window_counts_least():
    firsts = []

    def maps_of(first: int) -> np.ndarray:
        firsts.append(first)
        return np.full((4, 1, 1), float(first))

    maps = blended(np.zeros((7, 1, 1)), 3, 2, maps_of)[:, 0, 0]
    assert firsts == [0, 2, 3]
    # day 3 ends the first window, is second in the next, and starts the last
    np.testing.assert_allclose(maps[3], (1 * 0 + 2 * 2 + 1 * 3) / 4)
    np.testing.assert_allclose(maps[[0, 6]], [0.0, 3.0])
    with pytest.raises(ValueError, match="do not cover"):
        blended(np.zeros((3, 1, 1)), 3, 1, maps_of)


@pytest.mark.slow
def test_the_maps_of_a_period_are_nearer_the_truth_than_the_first_guess():
    level = np.stack([_eddy(6.0 * day) for day in range(9)])
    passes = _passes(level, 600)
    zero = xr.DataArray(
        np.zeros((2, 2)), {"lat": [35.0, 41.0], "lon": [297.0, 304.0]}, ("lat", "lon")
    )
    around = OptimalInterpolation(
        scales=[{"std": 0.2, "days": 3.0, "north": 120.0, "east": 120.0}],
        noise=0.05,
        reach=5.0,
        days=("2017-01-01", "2017-01-09"),
        lon=(298.0, 303.0, 0.25),
        lat=(36.0, 40.0, 0.25),
    )
    maps = NudgedQG(
        around=around,
        topography=zero,
        pull={"length": 60.0, "noise": 0.1},
        average={"around": 1, "pull": 1},
        window=4,
        every=2,
        sweeps=2,
        both_ways=True,
        follow=[0.5, 0.7],
        left=[{"std": 0.05, "days": 3.0, "north": 60.0, "east": 60.0}],
        noise=0.02,
        reach=5.0,
        spacing=25.0,
        days=("2017-01-02", "2017-01-08"),
        lon=(299.0, 302.0, 0.5),
        lat=(37.0, 39.0, 0.5),
        **PHYSICS,
    )(passes)

    assert maps.sizes == {"time": 7, "lat": 5, "lon": 7}
    truth = xr.DataArray(
        level,
        {"time": np.arange(9) * np.timedelta64(1, "D") + START}
        | {"lat": GRID.lat, "lon": GRID.lon},
        ("time", "lat", "lon"),
    ).interp(time=maps["time"], lat=maps["lat"], lon=maps["lon"])
    guess = around(passes).interp(time=maps["time"], lat=maps["lat"], lon=maps["lon"])
    error, before = (
        float(np.sqrt(((each - truth) ** 2).mean())) for each in (maps, guess)
    )
    assert error < 0.7 * before
