"""4DVarQG on a small box: what QG does without corrections, and what the fit recovers.
It needs sesmax and geopatcher, which the `mapping` environment has."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_ocean", reason="needs sesmax")
pytest.importorskip("geopatcher", reason="needs geopatcher")
jax = pytest.importorskip("jax")

import jax.numpy as jnp
from argminax.solve import GaussNewtonCG
from sesmax_experiment.problem import LeastSquares, estimate
from sesmax_ocean.qg import SeaLevelQGState

from geobench.kb.backends.geostack.altimeter_maps import OptimalInterpolation
from geobench.kb.backends.geostack.qg_assimilation import (
    PacketPrior,
    ReducedOrderQG,
    covered_days,
    fit_window,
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


def test_the_fit_is_that_of_the_library_without_its_last_look():
    maps = np.stack([_eddy(6.0 * day - 40.0, 0.3) for day in range(3)])
    problem = window_problem(
        GRID, maps, _passes(maps + 0.05, 50), PRIOR, follow=0.5, **PHYSICS
    )
    solver = GaussNewtonCG(
        rtol=1e-3, atol=1e-3, max_cg_steps=4, cg_rtol=1e-3, cg_atol=1e-3
    )
    method = LeastSquares(solver, max_steps=3, posterior=False)
    white = estimate(problem, method=method).white

    found = fit_window(problem, steps=2, cg_steps=4)
    assert float(jnp.abs(white).max()) > 0.1
    np.testing.assert_allclose(found, white, atol=1e-10)


@pytest.mark.slow
def test_a_fit_on_a_coarser_grid_is_a_start_worth_most_of_the_steps():
    truth = np.stack([_eddy(6.0 * day) for day in range(5)])
    guess = np.stack([_eddy(6.0 * day - 40.0, 0.3) for day in range(5)])
    passes = _passes(truth)
    problem = window_problem(GRID, guess, passes, PRIOR, follow=0.5, **PHYSICS)
    small = flat_grid(BOX, START, 40.0)
    days = START + np.arange(5) * np.timedelta64(1, "D")
    level = xr.DataArray(
        guess, {"time": days, "lat": GRID.lat, "lon": GRID.lon}, ("time", "lat", "lon")
    )
    coarse = window_problem(
        small,
        small.onto(level),
        passes,
        PRIOR,
        follow=0.5,
        packets_of=problem,
        **PHYSICS,
    )
    assert coarse.size == problem.size
    begin = fit_window(coarse, steps=3, cg_steps=20)
    warm = fit_window(problem, steps=1, cg_steps=5, start=begin)
    cold = fit_window(problem, steps=1, cg_steps=5)
    full = fit_window(problem, steps=3, cg_steps=20)

    # cost above that of the whole fit, against the same steps from zero
    left, without = (float(problem.cost(w) - problem.cost(full)) for w in (warm, cold))
    assert left < 0.2 * without


def test_packets_of_another_grid_keep_the_unknowns_in_step():
    # the centres are 240 km apart. At 25 km the box and its ghost node are 469 km by
    # 462 km and hold 3 rows of them; at 50 km they are 494 km by 487 km and
    # hold 4
    prior = dataclasses.replace(PRIOR, km=(240.0 / 1.75,))
    maps = np.stack([_eddy(0.0)] * 3)
    passes = _passes(maps, 20)
    fine = window_problem(GRID, maps, passes, prior, follow=0.0, **PHYSICS)
    small = flat_grid(BOX, START, 50.0)
    level = np.zeros((3, small.y.size, small.x.size))
    own, shared = (
        window_problem(
            small, level, passes, prior, follow=0.0, packets_of=each, **PHYSICS
        )
        for each in (None, fine)
    )
    assert own.size != fine.size
    assert shared.size == fine.size


def test_windows_of_one_size_share_their_compiled_code():
    maps = np.stack([_eddy(0.0)] * 3)
    one, two = (
        window_problem(GRID, level, _passes(maps, 20), PRIOR, follow=0.5, **PHYSICS)
        for level in (maps, 2.0 * maps)
    )
    # what JAX looks its compiled code up by, but for the shapes
    assert jax.tree.structure(one) == jax.tree.structure(two)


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
@pytest.mark.parametrize(
    "descent",
    [
        {"steps": 2, "cg_steps": 10},
        {
            "steps": 1,
            "cg_steps": 8,
            "coarse": {"spacing": 40.0, "substeps": 4, "steps": 2, "cg_steps": 10},
        },
    ],
    ids=["one grid", "coarse first"],
)
def test_blended_windows_give_a_map_of_every_day_near_the_passes(descent):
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
        **descent,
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
    assert ("coarse" in method.get_config()) == ("coarse" in descent)
