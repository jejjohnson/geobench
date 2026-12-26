"""4DVarQG on a small box: what QG does without corrections, and what the fit recovers.
It needs sesmax and geopatcher, which the `mapping` environment has."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_ocean", reason="needs sesmax")
pytest.importorskip("geopatcher", reason="needs geopatcher")
jax = pytest.importorskip("jax")

import jax.numpy as jnp
from sesmax_ocean.qg import SeaLevelQGState

from geobench.kb.backends.geostack.altimeter_maps import OptimalInterpolation
from geobench.kb.backends.geostack.qg_assimilation import (
    PacketPrior,
    ReducedOrderQG,
    covered_days,
    solve_window,
    window_problem,
)
from geobench.kb.backends.geostack.sea_level_qg import DAY, flat_grid, sea_level_qg


@pytest.fixture(autouse=True)
def _double():
    with jax.enable_x64(True):
        yield


BOX = {"lon": [298.0, 303.0], "lat": [36.0, 40.0]}
START = np.datetime64("2017-01-01", "ns")
GRID = flat_grid(BOX, START, 25.0)
PRIOR = PacketPrior(km=(150.0, 300.0), flux=0.02, days=5.0, start=0.05, slope=1.5)
PHYSICS = {"noise": 0.01, "wave_speed": 2.7, "beta": True, "substeps": 4}


def _eddy(x: float, height: float = 0.4) -> np.ndarray:
    north, east = np.meshgrid(GRID.y, GRID.x, indexing="ij")
    return height * np.exp(-((east - x) ** 2 + north**2) / 80.0**2)


def _passes(maps: np.ndarray, count: int = 300) -> xr.Dataset:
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


@pytest.mark.parametrize("follow", [0.0, 1.0])
def test_without_corrections_qg_runs_free_or_follows_the_maps(follow):
    # an eddy that jumps east faster than QG would carry it
    maps = np.stack([_eddy(20.0 * day) for day in range(4)])
    problem = window_problem(GRID, maps, _passes(maps), PRIOR, follow=follow, **PHYSICS)
    path = problem.run(jnp.zeros(problem.size)).sea_level[3::4]

    if follow:
        np.testing.assert_allclose(path, maps[1:], atol=1e-10)
    else:
        model = sea_level_qg(GRID, maps, wave_speed=2.7, beta=True, substeps=4)
        state = SeaLevelQGState(sea_level=jnp.asarray(maps[0]))
        for block in range(4):
            state = model.step(state, DAY / 4, t0=block * DAY / 4)
        np.testing.assert_allclose(path[0], state.sea_level, atol=1e-10)


def test_the_fit_finds_an_eddy_that_the_first_guess_misplaces():
    truth = np.stack([_eddy(6.0 * day) for day in range(5)])
    guess = np.stack([_eddy(6.0 * day - 40.0, 0.3) for day in range(5)])
    problem = window_problem(GRID, guess, _passes(truth), PRIOR, follow=0.5, **PHYSICS)
    found = solve_window(problem, steps=3, cg_steps=20)

    assert found.shape == truth.shape
    assert _rms(found - truth) < 0.25 * _rms(guess - truth)


def test_points_outside_the_window_do_not_count():
    maps = np.stack([_eddy(0.0)] * 3)
    passes = _passes(maps, 20)
    late = passes.assign_coords(time=passes["time"] + np.timedelta64(5, "D"))
    both = xr.concat([passes, late.assign(level=late["level"] + 1.0)], "points")
    one, two = (
        window_problem(GRID, maps, each, PRIOR, follow=0.0, **PHYSICS)
        for each in (passes, both)
    )
    white = jnp.zeros(one.size)
    np.testing.assert_allclose(one.cost(white), two.cost(white), rtol=1e-10)


@pytest.mark.parametrize("last", ["2017-01-01", "2017-01-28", "2017-02-14"])
def test_whole_windows_cover_the_days_and_their_margin(last):
    days = ("2017-01-01", last)
    first, end = covered_days(days, window=15, overlap=5, pad=3)
    before = np.datetime64(days[0]) - np.datetime64(first)
    after = np.datetime64(end) - np.datetime64(last)
    count = (np.datetime64(end) - np.datetime64(first)).astype(int) + 1
    assert min(before, after) >= np.timedelta64(3, "D")
    assert count >= 16
    assert (count - 16) % 11 == 0


@pytest.mark.slow
def test_blended_windows_give_a_map_of_every_day_near_the_passes():
    level = np.stack([_eddy(6.0 * day) for day in range(11)])
    passes = _passes(level, 600)
    zero = xr.DataArray(
        np.zeros((2, 2)), {"lat": [35.0, 41.0], "lon": [297.0, 304.0]}, ("lat", "lon")
    )
    days = ("2017-01-02", "2017-01-10")
    around = OptimalInterpolation(
        scales=[{"std": 0.2, "days": 5.0, "north": 60.0, "east": 60.0}],
        noise=0.02,
        reach=5.0,
        days=covered_days(days, window=4, overlap=2, pad=1),
        lon=(298.0, 303.0, 0.25),
        lat=(36.0, 40.0, 0.25),
    )
    method = ReducedOrderQG(
        around=around,
        topography=zero,
        prior={
            "km": (150.0, 300.0),
            "flux": 0.02,
            "days": 5,
            "start": 0.05,
            "slope": 1,
        },
        follow=0.5,
        spacing=25.0,
        window=4,
        overlap=2,
        steps=2,
        cg_steps=10,
        days=days,
        lon=(299.0, 302.0, 0.5),
        lat=(37.0, 39.0, 0.5),
        **PHYSICS,
    )
    maps = method(passes)

    assert maps.sizes == {"time": 9, "lat": 5, "lon": 7}
    truth = xr.DataArray(
        level,
        {"time": np.arange(11) * np.timedelta64(1, "D") + START}
        | {"lat": GRID.lat, "lon": GRID.lon},
        ("time", "lat", "lon"),
    ).interp(time=maps["time"], lat=maps["lat"], lon=maps["lon"])
    guess = around(passes).interp(time=maps["time"], lat=maps["lat"], lon=maps["lon"])
    error, before = (
        float(np.sqrt(((each - truth) ** 2).mean())) for each in (maps, guess)
    )
    assert error < 0.7 * before
