"""QG on a box of sea level: the nodes, the maps on them, and a step."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_ocean", reason="needs sesmax")
jax = pytest.importorskip("jax")

from geobench.kb.backends.geostack.sea_level_qg import (
    DAY,
    at_sea,
    flat_grid,
    sea_level_qg,
)


@pytest.fixture(autouse=True)
def _double():
    with jax.enable_x64(True):
        yield


BOX = {"lon": [296.0, 304.0], "lat": [34.0, 42.0]}
START = np.datetime64("2017-01-01", "ns")


def test_the_nodes_span_the_box_and_a_ghost_lies_outside():
    grid = flat_grid(BOX, START, 30.0)
    assert grid.lat[0] == pytest.approx(34.0)
    assert grid.lat[-2] == pytest.approx(42.0)
    assert grid.lon[-2] == pytest.approx(304.0)
    # the nearest spacing that fits a whole number of times
    assert np.diff(grid.x) == pytest.approx(30.0, rel=0.05)
    corner = np.array([[grid.y[0], grid.x[2]]])
    assert grid.nodes_of(corner)[0] == pytest.approx([0.0, 2.0])


def test_a_map_arrives_on_the_nodes():
    grid = flat_grid(BOX, START, 30.0)
    lat, lon = np.linspace(34.0, 42.0, 41), np.linspace(296.0, 304.0, 41)
    wave = np.sin(lon)[None, None, :] * np.cos(lat)[None, :, None]
    maps = xr.DataArray(
        wave, {"time": [START], "lat": lat, "lon": lon}, ("time", "lat", "lon")
    )
    found = grid.onto(maps)[0, :-1, :-1]
    expected = np.cos(grid.lat)[:-1, None] * np.sin(grid.lon)[None, :-1]
    np.testing.assert_allclose(found, expected, atol=1e-4)


def test_an_eddy_drifts_west_at_the_speed_of_a_long_rossby_wave():
    from sesmax_ocean.qg import SeaLevelQGState

    grid = flat_grid(BOX, START, 30.0)
    y, x = np.meshgrid(grid.y, grid.x, indexing="ij")
    # broad and faint, so that beta alone moves it
    eddy = 1e-4 * np.exp(-(x**2 + y**2) / 2 / 120.0**2)
    speed = 2.7
    model = sea_level_qg(
        grid, np.zeros((2, *eddy.shape)), wave_speed=speed, beta=True, substeps=6
    )
    state = SeaLevelQGState(sea_level=eddy)
    step = jax.jit(lambda state: model.step(state, DAY / 4))
    for _ in range(80):
        state = step(state)
    after = np.asarray(state.sea_level)
    moved = np.sum(after * x) / np.sum(after)
    f0 = float(model.box.consts.coriolis_parameter)
    beta = float(model.box.consts.coriolis_gradient)
    # −β (c/f₀)², in km over 20 days
    expected = -beta * (speed / f0) ** 2 * 20 * DAY / 1e3
    assert moved == pytest.approx(expected, rel=0.2)


def test_a_deep_current_carries_an_eddy_at_its_speed():
    from sesmax_ocean.qg import SeaLevelQGState

    grid = flat_grid(BOX, START, 30.0)
    y, x = np.meshgrid(grid.y, grid.x, indexing="ij")
    eddy = 1e-4 * np.exp(-(x**2 + y**2) / 2 / 80.0**2)
    model = sea_level_qg(
        grid,
        np.zeros((2, *eddy.shape)),
        wave_speed=2.7,
        beta=False,
        substeps=6,
        deep_current=[0.05, -0.02],
    )
    state = SeaLevelQGState(sea_level=eddy)
    step = jax.jit(lambda state: model.step(state, DAY / 4))
    for _ in range(40):
        state = step(state)
    after = np.asarray(state.sea_level)
    moved = [np.sum(after * axis) / np.sum(after) for axis in (x, y)]
    # U t, in km over 10 days, less a little where the edges hold the maps
    expected = np.array([0.05, -0.02]) * 10 * DAY / 1e3
    assert moved == pytest.approx(expected, rel=0.05)


def _coast() -> xr.DataArray:
    """Land north of 40° N."""
    lat, lon = np.linspace(33.0, 43.0, 41), np.linspace(295.0, 305.0, 41)
    return xr.DataArray(
        np.repeat(lat[:, None] > 40.0, lon.size, axis=1),
        {"lat": lat, "lon": lon},
        ("lat", "lon"),
    )


def test_maps_have_no_value_on_land():
    lat, lon = np.array([39.9, 40.2, 45.0]), np.array([290.0, 300.0])
    maps = xr.DataArray(np.ones((3, 2)), {"lat": lat, "lon": lon}, ("lat", "lon"))
    np.testing.assert_array_equal(
        at_sea(maps, _coast()).isnull(), [[False] * 2, [True] * 2, [True] * 2]
    )


def test_on_land_the_sea_level_stays_that_of_the_maps():
    from sesmax_ocean.qg import SeaLevelQGState

    grid = flat_grid(BOX, START, 30.0)
    land = grid.land(_coast())
    y, x = np.meshgrid(grid.y, grid.x, indexing="ij")
    maps = np.stack([1e-3 * x / 30.0] * 2)
    eddy = 0.3 * np.exp(-((x - 60.0) ** 2 + (y - 200.0) ** 2) / 90.0**2)
    after = [
        np.asarray(
            sea_level_qg(grid, maps, wave_speed=2.7, beta=True, substeps=6, land=each)
            .step(SeaLevelQGState(sea_level=maps[0] + eddy), DAY / 4)
            .sea_level
        )
        for each in (land, None)
    ]
    np.testing.assert_allclose(after[0][land], maps[0][land], atol=1e-12)
    # the eddy crosses the coast, so open water keeps some of it there
    assert np.abs(after[1] - maps[0])[land].max() > 0.05
