"""Optimal interpolation of altimeter passes against its formula written out. It needs
sesmax and kernellib, which the `mapping` environment has."""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_experiment.mapping", reason="needs sesmax")
jax = pytest.importorskip("jax")

from geobench.kb.backends.geostack.altimeter_maps import (
    Blend,
    OptimalInterpolation,
    Plane,
    amplitude_map,
    by_rows,
    fit_scales,
    scale_table,
    sea_level_covariance,
)


@pytest.fixture(autouse=True)
def _double():
    with jax.enable_x64(True):
        yield


#: A degree of latitude [km].
DEGREE = np.radians(6371.0)
SCALES = [
    {"std": 0.3, "days": 7.0, "north": 80.0, "east": 60.0},
    {"std": 0.1, "days": 40.0, "north": 400.0, "east": 500.0},
]
DRIFT = [[1.0, -4.0], [0.0, 0.0]]
GRID = {"lon": (299.0, 301.0, 0.5), "lat": (37.0, 39.0, 0.5)}


def _amplitude() -> xr.DataArray:
    # linear in place, so that reading it between cells is exact
    lat, lon = np.linspace(36.0, 40.0, 9), np.linspace(298.0, 302.0, 9)
    values = 1.0 + 0.1 * (lat[:, None] - 38) + 0.05 * (lon - 300)
    return xr.DataArray(values, {"lat": lat, "lon": lon}, ("lat", "lon"))


def _formula(a: np.ndarray, b: np.ndarray, size) -> np.ndarray:
    """The covariance of points (days, lat, lon), as the docstring writes it."""
    lag = a[:, None] - b[None]
    days = lag[..., 0]
    north, east = DEGREE * lag[..., 1], DEGREE * np.cos(np.radians(38)) * lag[..., 2]
    total = 0.0
    for scale, (v, u) in zip(SCALES, DRIFT, strict=True):
        square = (days / scale["days"]) ** 2
        square += ((north - v * days) / scale["north"]) ** 2
        square += ((east - u * days) / scale["east"]) ** 2
        total += scale["std"] ** 2 * np.exp(-0.5 * square)
    return size(a)[:, None] * size(b)[None] * total


def _passes(rng, count: int, days: float) -> xr.Dataset:
    since = np.sort(rng.uniform(-3, days, count))
    time = np.datetime64("2017-01-10", "ns") + (since * 86400e9).astype("m8[ns]")
    lat, lon = rng.uniform(36.5, 39.5, count), rng.uniform(298.5, 301.5, count)
    return xr.Dataset(
        {"level": ("points", rng.normal(size=count))},
        {"time": ("points", time), "lat": ("points", lat), "lon": ("points", lon)},
    )


def test_the_maps_are_the_formula():
    passes = _passes(np.random.default_rng(0), 60, 5.0)
    level = _amplitude()
    maps = OptimalInterpolation(
        scales=SCALES,
        noise=0.05,
        reach=2.0,
        drift=DRIFT,
        amplitude=level,
        days=("2017-01-10", "2017-01-11"),
        **GRID,
    )(passes)

    def size(points):
        return 1.0 + 0.1 * (points[:, 1] - 38) + 0.05 * (points[:, 2] - 300)

    epoch = np.datetime64("2017-01-10", "ns")
    since = (passes["time"].values - epoch) / np.timedelta64(1, "D")
    seen = np.stack([since, passes["lat"].values, passes["lon"].values], axis=-1)
    lat, lon = np.meshgrid(maps["lat"].values, maps["lon"].values, indexing="ij")
    for day in (0, 1):
        near = np.abs(since - day) <= 2.0
        cells = np.stack([np.full(lat.size, day), lat.ravel(), lon.ravel()], axis=-1)
        within = _formula(seen[near], seen[near], size) + 0.05**2 * np.eye(near.sum())
        weights = np.linalg.solve(within, passes["level"].values[near])
        expected = _formula(cells, seen[near], size) @ weights
        got = maps.isel(time=day).values.ravel()
        np.testing.assert_allclose(got, expected, atol=1e-9)


def test_land_has_no_value_and_moves_no_other_cell():
    passes = _passes(np.random.default_rng(0), 60, 5.0)
    settings = {"scales": SCALES, "noise": 0.05, "reach": 2.0, **GRID}
    days = ("2017-01-10", "2017-01-11")
    whole = OptimalInterpolation(**settings, days=days)(passes)
    land = (whole.isel(time=0, drop=True) * 0).astype(bool)
    land[1:3, 0] = True
    maps = OptimalInterpolation(**settings, days=days, land=land)(passes)
    assert np.isnan(maps.values[:, land.values]).all()
    np.testing.assert_allclose(
        maps.values[:, ~land.values], whole.values[:, ~land.values], atol=1e-12
    )


@pytest.mark.parametrize("part", [None, [1]])
def test_the_maps_do_not_depend_on_how_the_grid_is_read(monkeypatch, part):
    passes = _passes(np.random.default_rng(0), 60, 5.0)
    settings = {"scales": SCALES, "noise": 0.05, "reach": 2.0, "part": part, **GRID}
    maps = OptimalInterpolation(**settings, days=("2017-01-10", "2017-01-12"))
    assert maps.is_product
    along_axes = maps(passes)
    monkeypatch.setattr(OptimalInterpolation, "is_product", False)
    np.testing.assert_allclose(along_axes, maps(passes), atol=1e-12)


def test_a_covariance_needs_a_scale():
    with pytest.raises(ValueError, match="at least one scale"):
        sea_level_covariance(np.zeros((0, 4)))


def test_a_fit_moves_towards_the_scales_that_made_the_passes():
    rng = np.random.default_rng(1)
    truth = {"std": 0.3, "days": 7.0, "north": 80.0, "east": 80.0}
    windows = []
    for _ in range(3):
        passes = _passes(rng, 150, 12.0)
        since = (passes["time"].values - passes["time"].values[0]) / np.timedelta64(
            1, "D"
        )
        north = DEGREE * passes["lat"].values
        east = DEGREE * np.cos(np.radians(38)) * passes["lon"].values
        square = sum(
            ((axis[:, None] - axis) / width) ** 2
            for axis, width in ((since, 7.0), (north, 80.0), (east, 80.0))
        )
        covariance = 0.09 * np.exp(-0.5 * square) + 0.03**2 * np.eye(150)
        level = np.linalg.cholesky(covariance) @ rng.normal(size=150)
        windows.append(passes.assign(level=("points", level)))
    plane = OptimalInterpolation(
        scales=[truth], noise=0.03, reach=2.0, days=("2017-01-10",) * 2, **GRID
    ).plane()
    start = {"std": 0.2, "days": 14.0, "north": 150.0, "east": 150.0}
    (found,), drift, noise, _ = fit_scales(
        windows, plane, scales=[start], noise=0.06, spread=1.0, max_steps=100
    )
    assert drift is None
    # 450 points of some tens of eddies tell a scale to about 15 %, taken twice
    for name, value in truth.items():
        assert found[name] == pytest.approx(value, rel=0.3)
    assert noise == pytest.approx(0.03, rel=0.3)


def test_a_scale_with_a_narrow_prior_stays_at_its_start():
    rng = np.random.default_rng(2)
    passes = _passes(rng, 60, 12.0).assign(level=("points", 5 * rng.normal(size=60)))
    plane = OptimalInterpolation(
        scales=SCALES, noise=0.03, reach=2.0, days=("2017-01-10",) * 2, **GRID
    ).plane()
    start = {"std": 0.2, "days": 14.0, "north": 150.0, "east": 150.0}
    (free, held), *_ = fit_scales(
        [passes],
        plane,
        scales=[start, start],
        noise=0.3,
        spread=[1.0, 1e-4],
        max_steps=50,
    )
    assert held["std"] == pytest.approx(0.2, rel=1e-2)
    assert abs(np.log(free["std"] / 0.2)) > 10 * abs(np.log(held["std"] / 0.2))


def test_a_fit_moves_the_waves_it_starts_from():
    rng = np.random.default_rng(3)
    grid = {"lon": (299.0, 301.0, 0.5), "lat": (-1.0, 1.0, 0.5)}
    passes = _passes(rng, 60, 12.0)
    passes = passes.assign_coords(lat=passes["lat"] - 38.0)
    # one level for all points, as a wave far longer than the box makes it
    passes = passes.assign(level=("points", 0.2 + 0.01 * rng.normal(size=60)))
    settings = {"scales": SCALES[1:], "noise": 0.01, "reach": 2.0}
    plane = OptimalInterpolation(**settings, days=("2017-01-10",) * 2, **grid).plane()
    waves = {"speed": 2.6, "std": [0.03], "length": [1000.0], "lifetime": [30.0]}
    *_, found = fit_scales(
        [passes],
        plane,
        scales=[{"std": 0.01, "days": 40.0, "north": 400.0, "east": 500.0}],
        noise=0.01,
        spread=1e-3,
        waves=waves,
        max_steps=50,
    )
    told = found.scales["log_waves"]
    assert set(told) == set(waves)
    assert float(np.exp(told["std"][0])) > 0.04


@pytest.fixture
def script(tmp_path, monkeypatch):
    """`map_altimeters.py` on an experiment of three days whose maps are zero."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "map_altimeters.py"
    spec = importlib.util.spec_from_file_location("map_altimeters", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = {"days": ["2017-01-30", "2017-02-01"], "runs": {"one": {"noise": 1.0}}}
    settings["task"] = "reanalysis"
    monkeypatch.setattr(module, "MAPS", tmp_path)
    monkeypatch.setattr(module, "experiment", lambda _: settings)
    (tmp_path / "test" / "one").mkdir(parents=True)
    days = np.array(["2017-01-30", "2017-01-31"], dtype="datetime64[ns]")
    level = xr.Dataset({"ssh": ("time", [0.0, 0.0])}, {"time": days})
    level.to_netcdf(tmp_path / "test" / "one" / "2017-01.nc")
    return module


def test_a_run_with_missing_days_gets_no_score(script):
    with pytest.raises(ValueError, match="2 of 3 days"):
        script.score("test", "one")


def test_a_run_never_mixes_settings(script):
    folder = script.MAPS / "test" / "one"
    before = {"runs": {"one": {"noise": 1.0}}, "labels": "a"}
    (folder / "resolved.yaml").write_text(str(before))
    script._check_settings(folder, {**before, "labels": "b"})
    with pytest.raises(ValueError, match="other runs"):
        script._check_settings(folder, {"runs": {"one": {"noise": 2.0}}})


def test_nudging_needs_the_passes_of_the_run_it_is_around(script):
    shared = {"level": "l3", "average": 1}
    runs = {"oi": {**shared, "missions": ["j3"]}}
    run = {**shared, "nudging": {}, "around": "oi"}
    with pytest.raises(ValueError, match="same missions"):
        script.method_of({"runs": runs}, run, ("2017-01-30", "2017-02-01"))


def test_a_skipped_day_does_not_score(script, tmp_path, monkeypatch):
    time = np.array(["2017-01-30T06", "2017-01-31T06"], dtype="datetime64[ns]")
    columns = {"longitude": 300.0, "latitude": 38.0, "sla": 0.1, "mdt": 0.0}
    (tmp_path / "raw").mkdir()
    xr.Dataset(
        {name: ("time", np.full(2, value)) for name, value in columns.items()},
        {"time": time},
    ).to_netcdf(tmp_path / "raw" / "c2.nc")
    monkeypatch.setattr(script, "RAW", tmp_path)
    settings = {
        "record": "raw",
        "passes": "{mission}.nc",
        "days": ["2017-01-30", "2017-01-31"],
        "score": {
            "mission": "c2",
            "box": {"lon": [299.0, 301.0], "lat": [37.0, 39.0]},
            "level": {"sla": 1},
            "skip": ["2017-01-30"],
        },
    }
    track = script.left_out(settings)
    assert track["time"].values.tolist() == [time[1].astype(int)]


def test_a_broad_part_covers_every_point_that_its_run_reads(script):
    scale = {"std": 0.1, "days": 5.0, "north": 60.0, "east": 60.0}
    shared = {"level": "l3", "average": 5, "noise": 0.02, "scales": [scale]}
    settings = {
        "box": {"lon": [294.0, 306.0], "lat": [32.0, 44.0]},
        "grid": {"lon": [295.0, 305.0, 0.2], "lat": [33.0, 43.0, 0.2]},
        "runs": {"wide": {**shared, "reach": 30.0}, "oi": {**shared, "reach": 10.0}},
    }
    run, days = {**settings["runs"]["oi"], "broad": "wide"}, ("2017-02-10",) * 2
    method = script.method_of(settings, run, days)
    # ten days to each side for the method, one to close the last, 30 for the broad part
    assert method.broad.days == ("2017-01-30", "2017-02-21")
    assert method.broad.lon == (294.0, 306.0, 0.2)
    assert script.passes_span(settings, run, days) == ("2017-01-01", "2017-03-22")

    settings["runs"]["oi"]["broad"] = "wide"
    with pytest.raises(ValueError, match="builds on no other"):
        script.method_of(settings, {**run, "broad": "oi"}, days)
    with pytest.raises(ValueError, match="to the run itself"):
        script.passes_span(settings, {**shared, "around": "oi"}, days)


def test_the_coast_of_an_experiment(script, tmp_path, monkeypatch):
    # sea in the west with a mean of 0.1 m, land in the east, 5 cm above the passes
    lat, lon = np.arange(30.0, 33.1, 0.5), np.arange(0.0, 4.1, 0.5)
    mean = np.where(lon < 2.2, 0.15, np.nan) * np.ones((lat.size, 1))
    (tmp_path / "raw").mkdir()
    xr.Dataset({"mdt": (("lat", "lon"), mean)}, {"lat": lat, "lon": lon}).to_netcdf(
        tmp_path / "raw" / "mdt.nc"
    )
    settings = {
        "record": "raw",
        "topography": {"file": "mdt.nc", "level": {"mdt": 1}, "offset": -0.05},
        "box": {"lon": [0.0, 4.0], "lat": [30.0, 33.0]},
        "grid": {"lon": [1.0, 3.0, 1.0], "lat": [31.0, 32.0, 1.0]},
    }
    monkeypatch.setattr(script, "RAW", tmp_path)
    monkeypatch.setattr(script, "REPOSITORY", tmp_path)
    monkeypatch.setattr(script, "experiment", lambda _: settings)
    script.coast("test", "mean.nc", "land.nc")
    np.testing.assert_allclose(xr.load_dataarray(tmp_path / "mean.nc"), 0.1)
    settings["land"] = "land.nc"
    land = script._land(settings, {})
    assert land.sel(lat=31.0).values.tolist() == [False, False, False, True, True]
    # a run may leave the land out
    assert script._land(settings, {"land": None}) is None


def test_a_map_without_land_is_scored_up_to_the_shore(script):
    day = [[1.0, 2.0, np.nan], [np.nan, np.nan, np.nan], [np.nan, np.nan, 5.0]]
    level = xr.DataArray(
        [day, day],
        {"time": [0, 1], "lat": [30.0, 31.0, 32.0], "lon": [1.0, 2.0, 3.0]},
        ("time", "lat", "lon"),
    )
    found = script.to_the_shore(level).values
    assert np.isfinite(found).all()
    # the sea keeps its values, and land beside one cell of sea alone takes that
    assert found[1][0].tolist() == [1.0, 2.0, 2.0]
    assert found[1][2, 1:].tolist() == [5.0, 5.0]


def _between(kernel, a: np.ndarray, b: np.ndarray) -> float:
    return float(kernel(a[None], b[None])[0, 0])


def test_a_curved_plane_keeps_the_distances_to_its_middle():
    plane = Plane(np.datetime64("2020-01-01"), 301.0, 35.0, curved=True)
    lon, lat = np.array([301.0, 301.0, 312.0]), np.array([35.0, 44.0, 26.0])
    y, x = plane.places(lon, lat).T
    np.testing.assert_allclose([y[1], x[1]], [9 * DEGREE, 0.0], atol=1e-9)
    # the law of cosines on the sphere, from the middle to the corner
    a, b, turn = np.radians([35.0, 26.0, 11.0])
    cosine = np.sin(a) * np.sin(b) + np.cos(a) * np.cos(b) * np.cos(turn)
    assert np.hypot(y[2], x[2]) == pytest.approx(6371.0 * np.arccos(cosine))


def test_a_map_of_sizes_is_read_on_a_curved_plane():
    plane = Plane(np.datetime64("2020-01-01"), 300.0, 38.0, curved=True, cell_km=25.0)
    level = _amplitude()
    lat, lon = np.array([36.7, 38.2, 39.1]), np.array([298.6, 300.4, 301.2])
    places = plane.places(lon, lat)
    points = np.column_stack([np.zeros(3), places])
    read = jax.vmap(amplitude_map(level, plane))(points)
    exact = 1.0 + 0.1 * (lat - 38) + 0.05 * (lon - 300)
    np.testing.assert_allclose(read, exact, atol=2e-3)
    turned = jax.vmap(amplitude_map(level.transpose("lon", "lat"), plane))(points)
    np.testing.assert_allclose(turned, read)
    with pytest.raises(ValueError, match="size of its cells"):
        amplitude_map(level, dataclasses.replace(plane, cell_km=None))


def test_a_blend_is_each_covariance_in_its_own_water():
    level = _amplitude()
    variance = xr.where(level.lon < 300.0, 0.001, 0.1 * level)
    blend = Blend(
        variance,
        0.01,
        0.05,
        quiet={"scales": SCALES[1:]},
        strong={"scales": SCALES[:1], "drift": DRIFT[:1]},
    )
    with pytest.raises(ValueError, match="give none beside it"):
        OptimalInterpolation(
            scales=SCALES,
            blend=blend,
            noise=0.03,
            reach=2.0,
            days=("2017-01-10",) * 2,
            **GRID,
        )
    assert float(blend.share().sel(lon=298.5, lat=38.0, method="nearest")) == 0.0
    plane = Plane(np.datetime64("2020-01-01"), 300.0, 38.0)
    west, east = np.array([0.0, 0.0, -150.0]), np.array([0.0, 0.0, 150.0])
    later = np.array([2.0, 5.0, -8.0])
    kernel = blend.kernel(plane)
    quiet = sea_level_covariance(scale_table(SCALES[1:]))
    strong = sea_level_covariance(scale_table(SCALES[:1]), np.array(DRIFT[:1]))
    for alone, at in ((quiet, west), (strong, east)):
        told = _between(kernel, at, at + later)
        assert told == pytest.approx(_between(alone, at, at + later))


def test_waves_are_added_and_trapped_at_the_equator():
    waves = {
        "speed": 2.6,
        "std": [0.03, 0.02],
        "length": [1000.0, 700.0],
        "lifetime": [30.0, 40.0],
    }
    settings = {
        "scales": SCALES[1:],
        "noise": 0.01,
        "reach": 15.0,
        "days": ("2020-01-10", "2020-01-10"),
        "lon": (219.0, 221.0, 0.5),
        "lat": (1.0, 3.0, 0.5),
    }
    plain, waved = (
        OptimalInterpolation(**settings, **more) for more in ({}, {"waves": waves})
    )
    assert plain.is_product
    assert not waved.is_product
    assert "waves" not in plain.get_config()
    at = waved.plane().places(np.array([220.0, 220.0]), np.array([0.0, 30.0]))
    near, far = np.column_stack([np.zeros(2), at])
    more = [
        _between(waved.kernel(), p, p) - _between(plain.kernel(), p, p)
        for p in (near, far)
    ]
    assert more[0] > 0.02**2
    assert more[1] == pytest.approx(0.0, abs=1e-9)
    # a Kelvin wave of 2.6 m/s is 225 km further east a day later
    ahead, behind = (near + np.array([1.0, 0.0, x]) for x in (225.0, -225.0))
    only = {**waves, "std": [0.03, 1e-6]}
    kelvin = OptimalInterpolation(**settings, waves=only).kernel()
    assert _between(kelvin, near, ahead) > _between(kelvin, near, behind)


def test_a_kernel_by_rows_is_the_same_kernel():
    kernel = sea_level_covariance(scale_table(SCALES))
    points = np.random.default_rng(4).normal(size=(7, 3)) * [5.0, 100.0, 100.0]
    rowwise = by_rows(kernel, rows=3)
    np.testing.assert_allclose(rowwise.gram(points), kernel.gram(points), rtol=1e-6)
    np.testing.assert_allclose(rowwise(points[:2], points), kernel(points[:2], points))
    assert rowwise.is_stationary == kernel.is_stationary


def test_the_maps_of_the_parts_add_up():
    passes = _passes(np.random.default_rng(5), 40, 12.0)
    shared = {
        "scales": SCALES,
        "noise": 0.03,
        "reach": 9.0,
        "days": ("2017-01-10", "2017-01-11"),
        **GRID,
    }
    whole, *parts = (
        OptimalInterpolation(part=part, **shared)(passes) for part in (None, [0], [1])
    )
    np.testing.assert_allclose(parts[0] + parts[1], whole, atol=1e-7)
    assert np.abs(parts[1]).max() > 1e-3


def test_a_run_never_mixes_tasks(script):
    folder = script.MAPS / "test" / "one"
    # maps from before the setting existed
    (folder / "resolved.yaml").write_text(str({"runs": {}}))
    script._check_settings(folder, {"runs": {}, "task": "reanalysis"})
    with pytest.raises(ValueError, match="other task"):
        script._check_settings(folder, {"runs": {}, "task": "analysis"})


def test_runs_of_different_tasks_do_not_compare(script):
    runs = script.experiment("test")["runs"]
    runs["late"] = {**runs["one"], "task": "forecast", "lead_days": 3}
    with pytest.raises(ValueError, match="a forecast, 3 days ahead"):
        script.compare("test", "one", "late")


#: What every run of the made-up experiment has.
OI = {
    "level": "l3",
    "average": 1,
    "reach": 6.0,
    "noise": 0.02,
    "scales": [{"std": 0.2, "days": 6.0, "north": 80.0, "east": 80.0}],
}
FLOW = {"wave_speed": 2.7, "beta": True, "spacing": 40.0, "shortest": 200.0}
RUNS = {
    "scales": OI,
    "packets": {
        **{key: value for key, value in OI.items() if key != "scales"},
        "packets": [{"km": 300.0, "std": 0.05, "days": 6.0}],
    },
    "beside a broad part": {**OI, "broad": "oi"},
    "4D-Var": {
        **{key: OI[key] for key in ("level", "average", "noise")},
        "around": "oi",
        "windows": {"window": 5, "overlap": 2, "pad": 1},
        "prior": {
            "km": [300.0],
            "flux": 0.02,
            "days": 5.0,
            "start": 0.01,
            "slope": 1.0,
        },
        "physics": {
            "follow": 0.5,
            "wave_speed": 2.7,
            "beta": True,
            "spacing": 40.0,
            "substeps": 2,
        },
        "descent": {"steps": 1, "cg_steps": 3},
    },
    "one fit that the flow carries": {
        **OI,
        "around": "oi",
        "pad": 2,
        "repeats": 0,
        "flow": FLOW,
    },
    "a fit a day that the flow carries": {
        **{key: OI[key] for key in ("level", "average", "noise")},
        "around": "oi",
        "pad": 2,
        "flow": FLOW,
        "error": {
            "std": 0.2,
            "length": 80.0,
            "trust": 10.0,
            "lasting": 10.0,
            "reach": 2,
        },
    },
    "nudging": {
        "level": "l3",
        "average": 1,
        "points": 1,
        "around": "oi",
        "pad": 3,
        "nudging": {
            "pull": {"length": 60.0, "noise": 0.3},
            "window": 4,
            "every": 2,
            "sweeps": 1,
            "follow": [0.5],
            "wave_speed": 2.7,
            "beta": True,
            "spacing": 40.0,
            "substeps": 2,
        },
    },
}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=pytest.mark.slow if "around" in run else ())
        for name, run in RUNS.items()
    ],
)
@pytest.mark.parametrize("lead", [None, 2])
def test_no_map_knows_a_pass_that_its_task_leaves_out(
    script, monkeypatch, tmp_path, name, lead
):
    if name not in ("scales", "4D-Var") and lead:
        pytest.skip("the cut is the same for every method")
    lon, lat = np.linspace(297.0, 303.0, 25), np.linspace(35.0, 41.0, 25)
    zero = xr.DataArray(np.zeros((25, 25)), {"lat": lat, "lon": lon}, ("lat", "lon"))
    zero.to_netcdf(tmp_path / "mdt.nc")
    wide = {
        "lon": [297.5, 302.5, 0.25],
        "lat": [35.5, 40.5, 0.25],
        "topography": str(tmp_path / "mdt.nc"),
    }
    day = np.datetime64("2017-02-10")
    end = day - np.timedelta64(lead or 0, "D")
    rng = np.random.default_rng(0)
    # some points are a few hours after the last that the task allows
    hours = np.sort(np.append(rng.uniform(-240, 240, 300), [1.0, 5.0, 11.0]))
    time = end.astype("M8[ns]") + (3.6e12 * hours).astype("m8[ns]")
    level = 0.1 * rng.normal(size=303)
    place = {
        "lat": ("points", rng.uniform(36.0, 40.0, 303)),
        "lon": ("points", rng.uniform(298.0, 302.0, 303)),
    }
    settings = {
        "box": {"lon": [297.5, 302.5], "lat": [35.5, 40.5]},
        "grid": {"lon": [299.0, 301.0, 0.5], "lat": [37.0, 39.0, 0.5]},
        "runs": {"oi": OI},
        "task": "forecast" if lead else "analysis",
        "lead_days": lead,
    }
    run = RUNS[name] if "around" not in RUNS[name] else {**RUNS[name], "wide": wide}

    def maps_with(change: float) -> np.ndarray:
        moved = level + change * (hours > 0)

        def passes_of(settings, run, days):
            first, last = (np.datetime64(each) for each in days)
            held = (time >= first) & (time < last + np.timedelta64(1, "D"))
            seen = xr.Dataset({"level": ("points", moved)}, {"time": ("points", time)})
            return seen.assign_coords(place).isel(points=held)

        monkeypatch.setattr(script, "passes_of", passes_of)
        return script.anomaly_maps(settings, run, (str(day),) * 2)

    maps = maps_with(0.0)
    assert maps.sizes["time"] == 1 and maps["time"].values[0] == day
    assert np.std(maps.values) > 1e-3
    np.testing.assert_array_equal(maps_with(0.5), maps)
    if name == "scales" and not lead:
        settings["task"] = "reanalysis"
        assert np.max(np.abs(maps_with(0.5) - maps)) > 0.1


@pytest.mark.parametrize(
    ("name", "block", "module"),
    [
        ("one fit that the flow carries", "flow", "dynamic_maps"),
        ("a fit a day that the flow carries", "flow", "dynamic_maps"),
        ("4D-Var", "physics", "qg_assimilation"),
        ("nudging", "nudging", "nudged_maps"),
    ],
)
def test_the_deep_current_of_a_run_reaches_qg(
    made_up, monkeypatch, tmp_path, name, block, module
):
    script, settings = made_up
    lon, lat = np.linspace(297.0, 303.0, 25), np.linspace(35.0, 41.0, 25)
    zero = xr.DataArray(np.zeros((25, 25)), {"lat": lat, "lon": lon}, ("lat", "lon"))
    zero.to_netcdf(tmp_path / "mdt.nc")
    wide = {
        "lon": [298.0, 302.0, 0.25],
        "lat": [36.0, 40.0, 0.25],
        "topography": str(tmp_path / "mdt.nc"),
    }
    run = {**RUNS[name], "wide": wide}
    on = {**run, block: {**run[block], "deep_current": [0.025, 0.01]}}
    methods = importlib.import_module(f"geobench.kb.backends.geostack.{module}")
    build, seen = methods.sea_level_qg, []

    class Built(Exception):
        pass

    def stops(*args, **settings):
        seen.append(build(*args, **settings).deep_current)
        raise Built

    monkeypatch.setattr(methods, "sea_level_qg", stops)
    # off unless a run says so. Nudging builds more than one window at once
    with pytest.raises(Built):
        script.anomaly_maps(settings, run, ("2017-01-31",) * 2)
    assert seen and all(current is None for current in seen)
    seen.clear()
    with pytest.raises(Built):
        script.anomaly_maps(settings, on, ("2017-01-31",) * 2)
    for current in seen:
        np.testing.assert_allclose(current, [0.025, 0.01])


@pytest.fixture
def made_up(script, monkeypatch, tmp_path):
    """The script on three days, or two windows, of passes over a tilted sea."""
    rng = np.random.default_rng(0)
    settings = {
        "record": "none",
        "task": "reanalysis",
        "days": ["2017-01-30", "2017-02-01"],
        "box": {"lon": [298.0, 302.0], "lat": [36.0, 40.0]},
        "grid": {"lon": [299.0, 301.0, 0.25], "lat": [37.0, 39.0, 0.25]},
        "score": {},
        "runs": {"oi": OI},
    }
    time = np.datetime64("2017-01-20", "ns") + (
        8.64e13 * np.sort(rng.uniform(0.0, 26.0, 400))
    ).astype("m8[ns]")
    place = {
        "time": ("points", time),
        "lat": ("points", rng.uniform(37.0, 39.0, 400)),
        "lon": ("points", rng.uniform(299.0, 301.0, 400)),
    }
    level = ("points", 0.2 * (place["lat"][1] - 38.0))
    seen = xr.Dataset({"level": level}, place)
    monkeypatch.setattr(script, "METRICS", tmp_path / "metrics")
    monkeypatch.setattr(script, "experiment", lambda _: settings)
    monkeypatch.setattr(script, "passes_of", lambda *_: seen)
    monkeypatch.setattr(script, "topography", lambda *_: 0.0)

    def score(maps, track, spectrum=None):
        error = maps.interp({k: seen[k] for k in ("time", "lat", "lon")}) - level[1]
        return {
            "mu": 1.0 - float(error.std()),
            "sigma": 0.1,
            "wavelength": 100.0,
            "rmse": 1.0,
        }

    monkeypatch.setattr(script, "left_out", lambda *_: None)
    from geobench.kb.backends.geostack import published_maps

    monkeypatch.setattr(published_maps, "score_along_track", score)
    return script, settings


def test_three_days_go_through_the_stages_and_are_made_once(made_up, monkeypatch):
    script, settings = made_up
    script.maps("made_up", "oi")
    script.score("made_up", "oi")
    script.table("made_up", "oi")
    row = json.loads((script.METRICS / "made_up.json").read_text())["oi"]
    assert (row["task"], row["days"], row["git_commit"]) == (
        "reanalysis",
        3.0,
        script.commit(),
    )
    assert row["mu"] > 0.98

    # nothing is made again, and what an older version wrote down stays
    monkeypatch.setattr(script, "anomaly_maps", None)
    folder = script.MAPS / "made_up" / "oi"
    (folder / "manifest.json").write_text(json.dumps({"git_commit": "old"}))
    script.maps("made_up", "oi")
    assert script.commits_of(folder) == ["old"]
    # a month of other days, and maps from elsewhere, never mix with those of today
    with pytest.raises(ValueError, match="move it away to fetch"):
        script.maps("made_up", "oi", fetch=True)
    settings["days"] = ["2017-01-29", "2017-02-01"]
    with pytest.raises(ValueError, match="2017-01-30 to 2017-01-31, not 2017-01-29"):
        script.maps("made_up", "oi")


def test_a_run_that_makes_no_map_leaves_no_settings_behind(made_up, monkeypatch):
    script, _ = made_up

    def stops(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(script, "anomaly_maps", stops)
    with pytest.raises(KeyboardInterrupt):
        script.maps("made_up", "oi")
    assert not list((script.MAPS / "made_up" / "oi").iterdir())


def test_fetched_maps_arrive_whole_or_not_at_all(made_up, monkeypatch):
    script, _ = made_up

    def fetch(study, folder):
        folder.mkdir(parents=True)
        (folder / "2017-01.nc").touch()
        raise OSError("not fetched in full")

    monkeypatch.setattr(script, "fetch_folder", fetch)
    with pytest.raises(OSError, match="in full"):
        script.maps("made_up", "oi", fetch=True)
    assert not (script.MAPS / "made_up" / "oi").exists()


def test_a_sweep_that_stops_makes_only_the_rest(made_up, monkeypatch):
    script, settings = made_up
    with pytest.raises(ValueError, match="not made for tuning"):
        script.sweep("made_up", "sizes")

    settings["windows"] = {"winter": settings["days"]}
    grid = {"noise": [0.01, 0.02, 0.05], "reach": [4.0]}
    settings["sweeps"] = {"sizes": {"run": "oi", "grid": grid}}
    make, tried = script.anomaly_maps, []

    def stops(settings, run, days):
        if len(tried) == 2:
            raise KeyboardInterrupt
        tried.append(run["noise"])
        return make(settings, run, days)

    monkeypatch.setattr(script, "anomaly_maps", stops)
    with pytest.raises(KeyboardInterrupt):
        script.sweep("made_up", "sizes")
    assert tried == [0.01, 0.02]
    tried.clear()
    script.sweep("made_up", "sizes")
    assert tried == [0.05]
    path = script.MAPS / "made_up" / "sweeps" / "sizes" / "table.json"
    rows = json.loads(path.read_text())
    assert [row["settings"]["noise"] for row in rows] == [0.01, 0.02, 0.05]
    assert all(row["winter.mu"] > 0.9 for row in rows)

    # a window more is scored for the settings that were done, too
    monkeypatch.setattr(script, "anomaly_maps", make)
    settings["windows"]["spring"] = ["2017-02-03", "2017-02-04"]
    script.sweep("made_up", "sizes")
    assert all(row["spring.mu"] > 0.9 for row in json.loads(path.read_text()))


def test_a_sweep_refuses_a_setting_that_the_run_does_not_have(script):
    run = {"prior": {"days": 10.0}, "noise": 0.02}
    found = script.with_values(run, {"prior.days": 20.0})
    assert found == {"prior": {"days": 20.0}, "noise": 0.02}
    assert run["prior"]["days"] == 10.0
    with pytest.raises(KeyError, match=r"prior\.day"):
        script.with_values(run, {"prior.day": 20.0})


def test_kept_maps_are_made_once_and_do_not_depend_on_who_asks(script, monkeypatch):
    settings = {
        "task": "reanalysis",
        "record": "tracks",
        "passes": "{mission}.nc",
        "missions": ["alg"],
        "kept_days": 10,
        "grid": {"lon": [0.0, 1.0, 0.5], "lat": [40.0, 41.0, 0.5]},
    }
    run = {"reach": 3.0, "noise": 0.1}
    made = []

    def passes_of(settings, run, days):
        # the passes start in 2017
        points = 0 if days[1] < "2017" else 1
        return xr.Dataset({"level": ("points", np.zeros(points))})

    def method_of(settings, run, days):
        def maps(passes):
            made.append(days)
            time = np.arange(np.datetime64(days[0]), np.datetime64(days[1]) + 1).astype(
                "M8[ns]"
            )
            level = np.broadcast_to(
                time.astype(float)[:, None, None], (time.size, 3, 3)
            )
            cells = {"lat": [40.0, 40.5, 41.0], "lon": [0.0, 0.5, 1.0]}
            return xr.DataArray(level, {"time": time, **cells}, ("time", "lat", "lon"))

        return maps

    monkeypatch.setattr(script, "passes_of", passes_of)
    monkeypatch.setattr(script, "method_of", method_of)
    monkeypatch.setattr(script, "RAW", script.MAPS / "raw")
    tracks = script.RAW / "tracks" / "alg.nc"
    tracks.parent.mkdir(parents=True, exist_ok=True)
    tracks.write_bytes(b"tracks")
    first = script._KeptMaps(settings, run, ("2016-11-20", "2017-01-20"))(None)
    count = len(made)
    second = script._KeptMaps(settings, run, ("2017-01-05", "2017-01-09"))(None)
    assert len(made) == count
    assert second.sizes["time"] == 5
    np.testing.assert_array_equal(second[:, 0, 0], second["time"].astype(float))
    assert first.sizes["time"] == 62
    # there is no pass to map from
    assert (first.sel(time="2016-11-20") == 0.0).all()

    other = {**run, "noise": 0.2}
    script._KeptMaps(settings, other, ("2017-01-05", "2017-01-09"))(None)
    assert len(made) > count
    # nor are they the maps of other tracks
    before = script._KeptMaps(settings, run, ("2017-01-05",) * 2).digest()
    tracks.write_bytes(b"more tracks")
    assert script._KeptMaps(settings, run, ("2017-01-05",) * 2).digest() != before
    with pytest.raises(ValueError, match="reanalysis only"):
        script._KeptMaps({**settings, "task": "analysis"}, run, ("2017-01-05",) * 2)
    # a run that may not see every pass makes its own maps
    days = ("2017-01-05",) * 2
    first = script._first_maps(settings, run, days, {"task": "analysis"})
    assert not isinstance(first, script._KeptMaps)
    assert isinstance(script._first_maps(settings, run, days, {}), script._KeptMaps)


def test_what_follows_a_broad_part_starts_from_no_kept_maps(script, monkeypatch):
    # it sees the passes without the broad part, and kept maps are of the whole passes
    asked = {}

    def method_of(settings, run, days):
        asked.update(settings)
        return None

    monkeypatch.setattr(script, "method_of", method_of)
    settings = {
        "task": "reanalysis",
        "kept_days": 10,
        "box": {"lon": [0.0, 1.0], "lat": [40.0, 41.0]},
        "grid": {"lon": [0.0, 1.0, 0.5], "lat": [40.0, 41.0, 0.5]},
        "runs": {"wide": {"level": {}, "average": 5, "reach": 3.0}},
    }
    run = {"level": {}, "average": 5, "reach": 3.0, "broad": "wide"}
    made = script._beside_broad(settings, run, ("2017-01-05",) * 2)
    assert isinstance(made.broad, script._KeptMaps)
    assert "kept_days" not in asked


def test_an_experiment_says_which_days_share_a_solve(script):
    settings = {"group": 10, "grid": GRID, "runs": {}}
    run = {"scales": SCALES, "noise": 0.05, "reach": 2.0}
    days = ("2017-01-10",) * 2
    assert script.method_of(settings, run, days).group == 10
    assert script.method_of(settings, {**run, "group": 2}, days).group == 2
