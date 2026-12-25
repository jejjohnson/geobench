"""Optimal interpolation of altimeter passes against its formula written out. It needs
sesmax and kernellib, which the `mapping` environment has."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_experiment.mapping", reason="needs sesmax")
jax = pytest.importorskip("jax")

from geobench.kb.backends.geostack.altimeter_maps import (
    OptimalInterpolation,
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


@pytest.fixture
def script(tmp_path, monkeypatch):
    """`map_altimeters.py` on an experiment of three days whose maps are zero."""
    path = Path(__file__).resolve().parents[2] / "scripts" / "map_altimeters.py"
    spec = importlib.util.spec_from_file_location("map_altimeters", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = {"days": ["2017-01-30", "2017-02-01"], "runs": {"one": {"noise": 1.0}}}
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
    land = script._land({"land": "land.nc"}, {})
    assert land.sel(lat=31.0).values.tolist() == [False, False, False, True, True]
    # a run may leave the land out
    assert script._land({"land": "land.nc"}, {"land": None}) is None


def test_a_map_without_land_is_scored_up_to_the_shore(script):
    level = xr.DataArray([[[1.0, 2.0, np.nan]]] * 2, dims=("time", "lat", "lon"))
    assert script.to_the_shore(level).values.tolist() == [[[1.0, 2.0, 2.0]]] * 2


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
