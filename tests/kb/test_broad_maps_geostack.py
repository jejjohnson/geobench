"""A made-up sea with a coast, an eddy and a rise of the whole basin, through each
method around QG. It needs sesmax, which the `mapping` environment has."""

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
from geobench.kb.backends.geostack.broad_maps import BesideBroad
from geobench.kb.backends.geostack.dynamic_maps import FlowSmoother
from geobench.kb.backends.geostack.nudged_maps import NudgedQG
from geobench.kb.backends.geostack.qg_assimilation import ReducedOrderQG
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


START = np.datetime64("2017-01-01", "ns")
DAYS = 11
BOX = {"lon": [298.0, 303.0], "lat": [36.0, 40.0]}
GRID = flat_grid(BOX, START, 25.0)
#: Land in the north-east corner, on the box and a little around it.
LAND = xr.DataArray(
    np.zeros((25, 29), dtype=bool),
    {"lat": np.linspace(35.0, 41.0, 25), "lon": np.linspace(297.0, 304.0, 29)},
    ("lat", "lon"),
)
LAND = LAND | ((LAND["lat"] > 38.6) & (LAND["lon"] > 300.6))
AROUND = {
    "scales": [{"std": 0.2, "days": 2.0, "north": 40.0, "east": 40.0}],
    "noise": 0.05,
    "reach": 2.0,
    "days": ("2017-01-01", "2017-01-11"),
    "lon": (298.0, 303.0, 0.25),
    "lat": (36.0, 40.0, 0.25),
}
BROAD = OptimalInterpolation(
    **AROUND
    | {
        "scales": [{"std": 0.2, "days": 3.0, "north": 5000.0, "east": 5000.0}],
        "noise": 0.2,
        "reach": 6.0,
    }
)


def _sea() -> tuple[xr.DataArray, xr.DataArray]:
    """The eddy that QG moves along the coast, and the rise of the basin, day by day."""
    north, east = np.meshgrid(GRID.y, GRID.x, indexing="ij")
    eddy = 0.3 * np.exp(-((east - 20.0) ** 2 + (north + 20.0) ** 2) / 70.0**2)
    model = sea_level_qg(
        GRID,
        np.zeros((2, *eddy.shape)),
        wave_speed=2.7,
        beta=True,
        substeps=4,
        land=GRID.land(LAND),
    )
    step = jax.jit(lambda level: model.step(SeaLevelQGState(level), DAY / 4).sea_level)
    level, days = jnp.asarray(eddy), []
    for _ in range(DAYS):
        days.append(np.asarray(level))
        for _ in range(4):
            level = step(level)
    time = START + np.arange(DAYS) * np.timedelta64(1, "D")
    eddies = xr.DataArray(
        np.stack(days),
        {"time": time, "lat": GRID.lat, "lon": GRID.lon},
        ("time", "lat", "lon"),
    )
    rise = xr.DataArray(
        0.15 * np.sin(2.0 * np.pi * np.arange(DAYS) / 10.0), {"time": time}, ("time",)
    )
    return eddies, rise


def _passes(level: xr.DataArray, count: int = 600) -> xr.Dataset:
    """Points at sea, at random places and times."""
    rng = np.random.default_rng(0)
    time = START + (np.sort(rng.uniform(0.0, DAYS - 1, count)) * 1e9 * DAY).astype("m8")
    lat, lon = rng.uniform(36.1, 39.9, count), rng.uniform(298.1, 302.9, count)
    place = {
        "time": ("points", time.astype("M8[ns]")),
        "lat": ("points", lat),
        "lon": ("points", lon),
    }
    dry = LAND.sel(
        lat=xr.DataArray(lat, dims="points"),
        lon=xr.DataArray(lon, dims="points"),
        method="nearest",
    )
    passes = xr.Dataset({"level": ("points", level.interp(place).values)}, place)
    return passes.isel(points=~dry.values)


def _method(kind: str):
    shared = {
        "around": OptimalInterpolation(**AROUND),
        "topography": xr.zeros_like(LAND, dtype=float),
        "land": LAND,
        "wave_speed": 2.7,
        "beta": True,
        "spacing": 25.0,
        "days": ("2017-01-04", "2017-01-08"),
        "lon": (298.5, 302.5, 0.25),
        "lat": (36.5, 39.5, 0.25),
    }
    if kind == "DYMOST":
        scales = [{"std": 0.2, "days": 10.0, "north": 50.0, "east": 50.0}]
        return FlowSmoother(
            scales=scales, repeats=1, shortest=80.0, noise=0.01, **shared
        )
    if kind == "BFN-QG":
        return NudgedQG(
            pull={"length": 50.0, "noise": 0.1},
            average={"around": 1, "pull": 1},
            window=4,
            every=3,
            sweeps=2,
            both_ways=True,
            follow=[0.5],
            substeps=4,
            **shared,
        )
    return ReducedOrderQG(
        prior={
            "km": (150.0, 300.0),
            "flux": 0.02,
            "days": 5,
            "start": 0.05,
            "slope": 1,
        },
        noise=0.01,
        follow=0.5,
        substeps=4,
        window=4,
        overlap=2,
        steps=2,
        cg_steps=10,
        **shared,
    )


def _rms(error: xr.DataArray) -> float:
    return float(np.sqrt((error**2).mean()))


@pytest.mark.parametrize(
    "kind",
    [
        "DYMOST",
        pytest.param("BFN-QG", marks=pytest.mark.slow),
        pytest.param("4DVarQG", marks=pytest.mark.slow),
    ],
)
def test_a_sea_that_rises_beside_a_coast_is_mapped(kind):
    eddies, rise = _sea()
    passes = _passes(eddies + rise)
    method = _method(kind)
    maps = at_sea(BesideBroad(broad=BROAD, method=method)(passes), LAND)

    truth = (eddies + rise).interp({k: maps[k] for k in ("time", "lat", "lon")})
    dry = maps.isnull()
    assert dry.any()
    np.testing.assert_array_equal(dry, at_sea(xr.ones_like(maps), LAND).isnull())
    assert _rms(maps - truth) < 0.1 * float(truth.std())
    if kind == "DYMOST":
        # a rise that the method takes for flow
        assert _rms(maps - truth) < 0.5 * _rms(at_sea(method(passes), LAND) - truth)


def test_the_method_sees_the_passes_without_the_broad_part():
    _, rise = _sea()
    level = rise.expand_dims(lat=[36.0, 40.0], lon=[298.0, 303.0], axis=(1, 2))
    # a point after the last map of the broad part is left out
    passes = _passes(level)
    late = passes.isel(points=[0]).assign_coords(
        time=("points", [START + np.timedelta64(DAYS, "D")])
    )
    seen = []

    def method(rest: xr.Dataset) -> xr.DataArray:
        seen.append(rest)
        return xr.zeros_like(BROAD(rest)) + 1.0

    maps = BesideBroad(broad=BROAD, method=method, average=2)(
        xr.concat([passes, late], "points")
    )
    assert seen[0].sizes == passes.sizes
    assert _rms(seen[0]["level"]) < 0.1 * _rms(rise)
    assert _rms(maps - 1.0 - rise) < 0.1 * _rms(rise)
