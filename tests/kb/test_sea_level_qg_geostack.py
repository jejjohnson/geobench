"""QG on a box of sea level: the nodes, the maps on them, and a step."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_ocean", reason="needs sesmax")
jax = pytest.importorskip("jax")

from geobench.kb.backends.geostack.sea_level_qg import DAY, flat_grid, sea_level_qg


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
