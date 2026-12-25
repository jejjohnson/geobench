"""DYMOST on a small box: the sines, the blocks of QG, the fit of a period against the
dense solve it stands for, and an eddy found from its passes.
It needs sesmax, which the `mapping` environment has."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_ocean", reason="needs sesmax")
jax = pytest.importorskip("jax")

import jax.numpy as jnp
from sesmax_ocean.qg import SeaLevelQGState

from geobench.kb.backends.geostack.altimeter_maps import OptimalInterpolation
from geobench.kb.backends.geostack.dynamic_maps import (
    BLOCKS,
    Chain,
    DynamicInterpolation,
    FlowSmoother,
    day_blocks,
    edges_only,
    sines,
    smooth_chain,
    third_order,
    third_order_variance,
)
from geobench.kb.backends.geostack.sea_level_qg import DAY, flat_grid, sea_level_qg


@pytest.fixture(autouse=True)
def _double():
    with jax.enable_x64(True):
        yield


START = np.datetime64("2017-01-01", "ns")
GRID = flat_grid({"lon": [298.0, 303.0], "lat": [36.0, 40.0]}, START, 25.0)
WIDE = flat_grid({"lon": [292.0, 309.0], "lat": [31.0, 45.0]}, START, 100.0)
NORTH, EAST = np.meshgrid(GRID.y, GRID.x, indexing="ij")


def _eddy(x: float, height: float = 0.4) -> np.ndarray:
    return height * np.exp(-((EAST - x) ** 2 + NORTH**2) / 80.0**2)


@pytest.mark.parametrize("kind", ["gaussian", "third order"])
def test_the_variances_of_the_sines_give_the_covariance_far_from_the_edges(kind):
    modes = sines(WIDE, 90.0)
    places = np.column_stack([np.linspace(0.0, 200.0, 6), np.linspace(0.0, 100.0, 6)])
    lag = np.hypot(*places.T)
    if kind == "gaussian":
        variance = modes.variance(std=0.2, north=100.0, east=100.0)
        expected = 0.04 * np.exp(-0.5 * (lag / 100.0) ** 2)
    else:
        variance = third_order_variance(modes, std=0.2, length=80.0)
        expected = 0.04 * third_order(lag / 80.0)
    phi = modes.at(places)
    np.testing.assert_allclose(phi @ (variance * phi[0]), expected, atol=8e-4)


def test_a_map_is_its_edges_and_its_sines():
    modes = sines(GRID, 60.0)
    amplitudes = np.random.default_rng(0).normal(size=modes.north.size)
    np.testing.assert_allclose(
        (modes.on_nodes() @ amplitudes) @ modes.dual(), amplitudes, atol=1e-12
    )

    # what fades over 80 km from an edge keeps its shape, and the inside is forgotten
    fading = np.exp((GRID.x - GRID.x[-2]) / 80.0) * np.ones(EAST.shape)
    inside = np.zeros(EAST.shape)
    inside[4:-5, 4:-5] = 1.0
    found = edges_only(GRID, np.stack([fading, fading + inside]))
    np.testing.assert_allclose(found[0], fading, atol=0.02)
    np.testing.assert_allclose(found[1], found[0], atol=1e-12)


@pytest.mark.parametrize("back", [False, True])
def test_a_block_moves_the_sines_as_qg_does(back):
    maps = np.stack([_eddy(0.0)] * 2)
    modes = sines(GRID, 150.0)
    physics = {"wave_speed": 2.7, "beta": True}
    slow = sea_level_qg(GRID, maps, substeps=1, **physics)
    block = day_blocks(slow, modes, 1, back=back)[0]

    model = sea_level_qg(GRID, maps, substeps=6, **physics)
    run = model.step_back if back else model.step
    small = 1e-4

    def moved(level):
        state = SeaLevelQGState(sea_level=jnp.asarray(level))
        return np.asarray(run(state, DAY / BLOCKS, t0=0.5 * DAY).sea_level)

    still = np.eye(modes.north.size)
    for mode in (0, 5):
        sine = modes.on_nodes()[:, mode].reshape(EAST.shape)
        change = (moved(maps[0] + small * sine) - moved(maps[0])) / small
        expected = change.ravel() @ modes.dual()
        far = np.linalg.norm(expected - still[mode])
        assert np.linalg.norm(block[:, mode] - expected) < 0.1 * far


def _dense(chain: Chain, points, noise: float) -> np.ndarray:
    """The mean of the amplitudes, from the covariance of all the blocks at once."""
    delta, size = 1.0 / BLOCKS, chain.variance.size
    zero, one = np.zeros((size, size)), np.eye(size)
    keep = np.diag(np.exp(-chain.rate * delta))
    rate = np.diag(chain.rate)
    rest = np.kron([[1.0, 0.0], [0.0, 0.0]], np.diag(chain.variance))
    rest += np.kron([[0.0, 1.0], [1.0, 0.0]], rate @ np.diag(chain.variance))
    rest += np.kron([[0.0, 0.0], [0.0, 2.0]], rate**2 @ np.diag(chain.variance))
    still = np.block([[keep, delta * keep], [zero, keep]])
    added = rest - still @ rest @ still.T

    mean, cov = [np.zeros(2 * size)], {(0, 0): rest}
    for t in range(1, len(points)):
        carry = chain.carry[(t - 1) // BLOCKS]
        step = np.block([[keep @ carry, delta * keep], [zero, keep]])
        shift = np.concatenate([keep @ chain.shift[t - 1], np.zeros(size)])
        mean.append(step @ mean[-1] + shift)
        for s in range(t):
            cov[t, s] = step @ cov[t - 1, s]
            cov[s, t] = cov[t, s].T
        cov[t, t] = step @ cov[t - 1, t - 1] @ step.T + added
    level = np.hstack([one, zero])
    count = range(len(points))
    prior = np.block([[level @ cov[t, s] @ level.T for s in count] for t in count])
    first = np.concatenate([level @ each for each in mean])
    seen = np.zeros((sum(len(y) for _, y in points), first.size))
    row = 0
    for t, (at, y) in enumerate(points):
        seen[row : row + len(y), t * size : (t + 1) * size] = at
        row += len(y)
    inner = seen @ prior @ seen.T + noise**2 * np.eye(row)
    missed = np.concatenate([y for _, y in points]) - seen @ first
    found = first + prior @ seen.T @ np.linalg.solve(inner, missed)
    return found.reshape(len(points), size)


def test_the_smoother_is_the_dense_solve_of_the_whole_period():
    rng = np.random.default_rng(1)
    size, blocks = 3, 2 * BLOCKS
    chain = Chain(
        carry=np.eye(size) + 0.3 * rng.normal(size=(2, size, size)),
        shift=0.1 * rng.normal(size=(blocks, size)),
        variance=np.array([1.0, 0.5, 0.2]),
        rate=np.array([0.2, 0.5, 1.0]),
    )
    # some blocks have no points
    counts = [2, 0, 1, 3, 0, 0, 2, 1, 1]
    points = [(rng.normal(size=(n, size)), rng.normal(size=n)) for n in counts]
    found = smooth_chain(chain, points, 0.3)
    np.testing.assert_allclose(found, _dense(chain, points, 0.3), atol=2e-5)


@pytest.mark.parametrize("kind", ["one fit a day", "one fit"])
def test_an_eddy_is_found_from_its_passes(kind):
    # QG moves an eddy on a slope whose edges rise, and a few points see it
    slope = 0.3 * NORTH / GRID.y[-2]
    rising = slope + 0.01 * np.arange(11)[:, None, None]
    model = sea_level_qg(GRID, rising, wave_speed=2.7, beta=True, substeps=6)
    state, days = SeaLevelQGState(sea_level=jnp.asarray(slope + _eddy(20.0))), []
    for block in range(10 * BLOCKS + 1):
        if block % BLOCKS == 0:
            days.append(np.asarray(state.sea_level))
        state = model.step(state, DAY / BLOCKS, t0=block * DAY / BLOCKS)
    level = np.stack(days) - slope
    truth = xr.DataArray(
        level,
        {"time": np.arange(11), "lat": GRID.lat, "lon": GRID.lon},
        ("time", "lat", "lon"),
    )
    rng = np.random.default_rng(0)
    when = np.sort(rng.uniform(0.0, 10.0, 80))
    place = {
        "lat": ("points", rng.uniform(36.5, 39.5, 80)),
        "lon": ("points", rng.uniform(298.5, 302.5, 80)),
    }
    seen = truth.interp({**place, "time": ("points", when)})
    time = START + (1e9 * DAY * when).astype("m8[ns]")
    passes = xr.Dataset(
        {"level": ("points", seen.values)}, {"time": ("points", time), **place}
    )
    # the passes hold the anomaly, and QG adds the slope to it
    topography = xr.DataArray(slope, {"lat": GRID.lat, "lon": GRID.lon}, ("lat", "lon"))
    # a first guess that is too short and too rough
    around = OptimalInterpolation(
        scales=[{"std": 0.2, "days": 2.0, "north": 40.0, "east": 40.0}],
        noise=0.1,
        reach=2.0,
        days=("2017-01-01", "2017-01-11"),
        lon=(298.0, 303.0, 0.25),
        lat=(36.0, 40.0, 0.25),
    )
    settings = {
        "around": around,
        "topography": topography,
        "wave_speed": 2.7,
        "beta": True,
        "spacing": 25.0,
        "shortest": 100.0,
        "noise": 0.01,
        "days": ("2017-01-04", "2017-01-08"),
        "lon": (299.0, 302.0, 0.5),
        "lat": (37.0, 39.0, 0.5),
    }
    if kind == "one fit":
        scales = [{"std": 0.2, "days": 10.0, "north": 70.0, "east": 70.0}]
        method = FlowSmoother(scales=scales, repeats=1, **settings)
    else:
        method = DynamicInterpolation(
            std=0.2, length=70.0, trust=14.0, lasting=15.0, reach=3, **settings
        )
    maps = method(passes)

    assert maps.sizes == {"time": 5, "lat": 5, "lon": 7}
    truth = truth.sel(time=slice(3, 7)).interp(lat=maps["lat"], lon=maps["lon"])
    error, first = (
        float(np.sqrt(np.mean((each.values - truth.values) ** 2)))
        for each in (
            maps,
            around(passes).sel(time=maps["time"]).interp(lat=maps.lat, lon=maps.lon),
        )
    )
    assert error < 0.1 * float(truth.std())
    assert error < 0.5 * first
    assert method.get_config()["around"] == around.get_config()


def test_a_daily_fit_asks_for_the_days_of_its_points():
    method = DynamicInterpolation(
        std=0.2,
        length=70.0,
        trust=14.0,
        lasting=15.0,
        reach=3,
        around=OptimalInterpolation(
            scales=[{"std": 0.2, "days": 2.0, "north": 40.0, "east": 40.0}],
            noise=0.1,
            reach=2.0,
            days=("2017-01-01", "2017-01-11"),
            lon=(298.0, 303.0, 1.0),
            lat=(36.0, 40.0, 1.0),
        ),
        topography=xr.DataArray(
            np.zeros((2, 2)), {"lat": [35.0, 41.0], "lon": [297.0, 304.0]}
        ),
        wave_speed=2.7,
        beta=True,
        spacing=50.0,
        shortest=200.0,
        noise=0.01,
        days=("2017-01-03", "2017-01-08"),
        lon=(299.0, 302.0, 0.5),
        lat=(37.0, 39.0, 0.5),
    )
    time = START + np.arange(1, 4) * np.timedelta64(1, "D")
    passes = xr.Dataset(
        {"level": ("points", np.zeros(3))},
        {
            "time": ("points", time),
            "lat": ("points", np.full(3, 38.0)),
            "lon": ("points", np.full(3, 300.0)),
        },
    )
    with pytest.raises(ValueError, match="must cover 3 days"):
        method(passes)


def test_a_coast_takes_nothing_from_a_sine():
    # in water at rest, without beta, QG moves nothing
    maps = np.zeros((2, *EAST.shape))
    modes = sines(GRID, 150.0)
    land = NORTH > 100.0
    still = {"wave_speed": 2.7, "beta": False, "substeps": 1}
    sea = sea_level_qg(GRID, maps, **still)
    coast = sea_level_qg(GRID, maps, land=land, **still)
    np.testing.assert_allclose(
        day_blocks(coast, modes, 1, without_land=sea), day_blocks(sea, modes, 1)
    )
    with pytest.raises(ValueError, match="without it"):
        day_blocks(coast, modes, 1)


def test_days_that_share_a_block_take_that_of_the_middle_one():
    modes = sines(GRID, 150.0)
    maps = np.stack([_eddy(0.0), _eddy(20.0), _eddy(40.0), _eddy(60.0)])
    slow = sea_level_qg(GRID, maps, substeps=1, wave_speed=2.7, beta=True)
    each, shared = (day_blocks(slow, modes, 3, every=every) for every in (1, 3))
    np.testing.assert_array_equal(shared, np.stack([each[1]] * 3))
