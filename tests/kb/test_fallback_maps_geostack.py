"""Where a map says no anomaly: under ice, far from tracks, and where a satellite that
was left out finds it worse than zero. They need the `mapping` environment."""

from __future__ import annotations

import json

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("sesmax_experiment.mapping", reason="needs sesmax")
pytest.importorskip("xrops.mask", reason="needs xrops")
jax = pytest.importorskip("jax")

from geobench.kb.backends.geostack.fallback_maps import (
    Shrink,
    away_from_ice,
    fit_shrink,
    ice_share,
    near_tracks,
    refuse_judge,
    shrunk,
)
from geobench.kb.backends.geostack.published_maps import score_by_regime


@pytest.fixture(autouse=True)
def _double():
    with jax.enable_x64(True):
        yield


DRAWS = {"block_days": 7.0, "draws": 50, "seed": 0}
OI = {
    "level": {"sla": 1},
    "average": 1,
    "reach": 5.0,
    "noise": 0.01,
    "scales": [{"std": 0.1, "days": 10.0, "north": 150.0, "east": 150.0}],
}


def _truth(count: int = 4000) -> tuple[np.ndarray, np.ndarray]:
    days = np.linspace(0.0, 70.0, count)
    time = np.datetime64("2020-01-01", "ns") + (8.64e13 * days).astype("m8[ns]")
    return np.random.default_rng(0).normal(size=count), time


# --- the shrink ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("of", "factor"),
    [(lambda y: y, 1.0), (lambda y: 2.0 * y, 0.5), (lambda y: -y, 0.0)],
)
def test_the_factor_of_the_truth_and_of_twice_it(of, factor):
    truth, time = _truth()
    # a level that is off by a constant is still the same map
    fit = fit_shrink(of(truth) + 0.3, truth - 0.1, time, **DRAWS)
    assert fit.factor == pytest.approx(factor)
    # ten weeks, and the last moment
    assert (fit.points, fit.blocks) == (4000, 11)
    assert fit.spread == pytest.approx(0.0, abs=1e-12)


def test_noise_gets_a_factor_of_zero():
    truth, time = _truth()
    noise = np.random.default_rng(1).normal(size=truth.size)
    fit = fit_shrink(noise, truth, time, **DRAWS)
    # one of N points is off zero by about 1/√N, which its spread says
    assert fit.factor < 3.0 / np.sqrt(truth.size)
    assert 0.0 < fit.spread < 3.0 / np.sqrt(truth.size)
    assert Shrink(0.2, 0.3, 100, 8).told(1.0) == 0.0
    # nor does a factor whose spread is not known stand out
    assert Shrink(0.9, np.nan, 100, 1).told(1.0) == 0.0


@pytest.mark.parametrize("seed", range(5))
def test_after_the_shrink_the_error_is_never_larger(seed):
    rng = np.random.default_rng(seed)
    truth, time = _truth(200)
    mapped = rng.normal() * truth + rng.uniform(0.0, 3.0) * rng.normal(size=200) + 0.5
    factor = fit_shrink(mapped, truth, time, **DRAWS).factor
    error = np.var(factor * mapped - truth)
    assert error <= min(np.var(mapped - truth), np.var(truth)) + 1e-12
    # and no other factor does better
    others = [np.var(a * mapped - truth) for a in np.linspace(0.0, 1.0, 101)]
    assert error <= min(others) + 1e-12


def test_the_spread_is_that_of_redrawn_weeks():
    # ten weeks, of which one is unlike the rest
    truth, time = _truth(7000)
    mapped = truth.copy()
    mapped[:700] *= -1.0
    spread = fit_shrink(mapped, truth, time, block_days=7.0, draws=4000, seed=1).spread
    # α = 1 − 2 k/n with k the times it is drawn: 2 √(n (1/n) (1 − 1/n)) / n, n = 11
    # (the last moment begins an eleventh block)
    assert spread == pytest.approx(0.2, rel=0.12)
    assert np.isnan(
        fit_shrink(mapped, truth, time, block_days=99, draws=9, seed=0).spread
    )


def test_points_that_are_missing_do_not_count():
    truth, time = _truth(100)
    mapped = 2.0 * truth
    mapped[:10], truth[20:30] = np.nan, np.nan
    fit = fit_shrink(mapped, truth, time, **DRAWS)
    assert (fit.factor, fit.points) == (pytest.approx(0.5), 80)
    with pytest.raises(ValueError, match="no point"):
        fit_shrink(np.full(100, np.nan), truth, time, **DRAWS)


def test_the_judge_and_the_makers_are_refused():
    with pytest.raises(ValueError, match="scores this experiment"):
        refuse_judge("alg", judge="alg", mapped=["j3"])
    with pytest.raises(ValueError, match="made the maps"):
        refuse_judge("j3", judge="alg", mapped=["j3"])
    refuse_judge("c2", judge="alg", mapped=["j3"])
    # the same satellite in another orbit
    with pytest.raises(ValueError, match="scores this experiment"):
        refuse_judge("c2n", judge="c2", mapped=["j3"])
    with pytest.raises(ValueError, match="made the maps"):
        refuse_judge("h2g", judge="alg", mapped=["j3", "h2ag"])
    # and two of one series are two
    refuse_judge("s3b", judge="alg", mapped=["s3a"])


def test_every_class_needs_a_factor():
    shares = xr.DataArray(
        [[[1.0, 0.5]], [[0.0, 0.5]]], {"class": ["a", "b"]}, ("class", "lat", "lon")
    )
    np.testing.assert_allclose(shrunk(shares, {"a": 0.8, "b": 0.2}), [[0.8, 0.5]])
    with pytest.raises(ValueError, match="no factor for b"):
        shrunk(shares, {"a": 0.8})


# --- the masks ----------------------------------------------------------------

LAT, LON = np.arange(-65.0, -54.9, 0.25), np.arange(0.0, 8.1, 0.25)
DAYS = np.array(["2020-01-10", "2020-01-11"], "M8[ns]")


def _ice(edge=(-61.0, -60.0), units: str = "%") -> xr.DataArray:
    """Ice south of a latitude that moves north, on a grid of its own."""
    lat, lon = np.arange(-70.0, -49.9, 0.5), np.arange(-180.0, 180.0, 1.0)
    south = lat[None, :, None] <= np.array(edge)[:, None, None]
    values = np.where(south, 80.0, 5.0) * np.ones(lon.size)
    if units != "%":
        values = 0.01 * values
    return xr.DataArray(
        values,
        {"time": DAYS, "lat": lat, "lon": lon},
        ("time", "lat", "lon"),
        attrs={"units": units},
        name="ice_conc",
    )


def test_a_cell_under_ice_is_zero_and_the_edge_has_no_step():
    limits = {"above": 0.15, "over_km": 100.0, "within_days": 1}
    kept = away_from_ice(ice_share(_ice()), DAYS, LAT, LON, **limits)
    # on the first day the ice ends at 61° S, and on the second at 60° S
    np.testing.assert_array_equal(kept[0].sel(lat=slice(None, -61.0)), 0.0)
    np.testing.assert_array_equal(kept[1].sel(lat=slice(None, -60.0)), 0.0)
    assert float(kept[0].sel(lat=-60.0).min()) > 0.5
    np.testing.assert_array_equal(kept[1].sel(lat=slice(-58.75, None)), 1.0)
    # a cell of 27.8 km on the way over 100 km, and the half of the cell of the ice
    assert float(np.abs(kept.diff("lat")).max()) < 0.29

    with pytest.raises(ValueError, match="no ice within 1 days"):
        away_from_ice(
            ice_share(_ice()), DAYS + np.timedelta64(5, "D"), LAT, LON, **limits
        )


def test_ice_is_read_in_percent_and_as_a_share():
    np.testing.assert_allclose(ice_share(_ice()), ice_share(_ice(units="1")))
    with pytest.raises(ValueError, match="do not say percent"):
        ice_share(_ice().assign_attrs(units="1"))


def test_a_map_fades_out_far_from_the_tracks():
    # one pass along 2° E, on the first day only
    lat = np.arange(-65.0, -55.0, 0.05)
    time = np.full(lat.size, DAYS[0])
    passes = xr.Dataset(
        coords={
            "time": ("points", time),
            "lat": ("points", lat),
            "lon": ("points", np.full(lat.size, 2.0)),
        }
    )
    limits = {"km": 300.0, "over_km": 100.0, "within_days": 0.5}
    kept = near_tracks(passes, DAYS, LAT, LON, **limits)
    row = kept[0].sel(lat=-60.0)
    distance = 111.19 * np.cos(np.radians(60.0)) * np.abs(LON - 2.0)
    np.testing.assert_allclose(
        row, np.clip((300.0 - distance) / 100.0, 0, 1), atol=0.02
    )
    # and no pass is near enough in time on the second
    np.testing.assert_array_equal(kept[1], 0.0)
    # a forecast does not know of a pass that comes after its last day
    limits["within_days"] = 5
    lead = np.timedelta64(2, "D")
    np.testing.assert_array_equal(
        near_tracks(passes, DAYS, LAT, LON, lead=lead, **limits), 0
    )


# --- the scores by regime -----------------------------------------------------


def test_zeros_count_in_the_scores_by_regime_and_holes_do_not():
    lat, lon = np.arange(-70.0, -39.9, 1.0), np.arange(0.0, 30.1, 1.0)
    axes = {"lat": lat, "lon": lon}
    quiet = xr.DataArray(np.full((lat.size, lon.size), 1e-3), axes, ("lat", "lon"))
    coast = xr.full_like(quiet, 1000.0)
    rng = np.random.default_rng(0)
    time = DAYS[0] + (8.64e13 * np.sort(rng.uniform(0, 1, 2000))).astype("m8[ns]")
    track = xr.Dataset(
        {"ssh": ("points", rng.normal(size=2000))},
        {
            "time": ("points", time),
            "lat": ("points", rng.uniform(-70, -40, 2000)),
            "lon": ("points", rng.uniform(0, 30, 2000)),
        },
    )
    zeros = xr.DataArray(
        np.zeros((2, lat.size, lon.size)),
        {"time": DAYS, **axes},
        ("time", "lat", "lon"),
    )
    fields = {"distance_km": coast, "variance": quiet}
    scores = score_by_regime(zeros, track, **fields)
    # a map of zeros scores zero, over every point
    assert scores["all.count"] == 2000
    assert scores["all.mu"] == pytest.approx(0.0, abs=1e-9)
    assert scores["all.rmse"] == pytest.approx(
        float(np.sqrt((track["ssh"] ** 2).mean()))
    )
    # the regimes share the points among them
    counts = {k: v for k, v in scores.items() if k.endswith(".count")}
    assert len(counts) > 1
    holes = zeros.where(zeros["lat"] > -55.0)
    fewer = score_by_regime(holes, track, **fields)
    assert fewer["all.count"] == np.sum(track["lat"].values >= -54.0)


# --- the rule in the maps of the script ---------------------------------------


@pytest.fixture
def south(ocean):
    """An experiment of 65° to 56° S whose last degrees lie under ice."""
    ocean.fly([0.0, 12.0], [-66.0, -55.0], 1500)
    _ice().to_netcdf(ocean.folder / "ice.nc")
    ocean.settings |= {
        "grid": {"lon": [1.0, 11.0, 0.5], "lat": [-65.0, -56.0, 0.5]},
        "runs": {"oi": OI, "loud": OI},
        "fallback": {
            "ice": {
                "file": str(ocean.folder / "ice.nc"),
                "above": 0.15,
                "over_km": 100.0,
                "within_days": 1,
            },
            "far_from_tracks": {"km": 400.0, "over_km": 100.0, "within_days": 5},
            "shrink": {"all": 0.5},
            "fit": {
                "mission": "other",
                "box": ocean.settings["box"],
                "level": {"sla": 1},
                "block_days": 0.2,
                "draws": 20,
                "seed": 0,
                "spreads": 1.0,
            },
        },
    }
    return ocean


def test_the_maps_say_no_anomaly_under_ice(south, monkeypatch):
    made = south.make(south.settings, "oi")
    np.testing.assert_array_equal(made["sla"][0].sel(lat=slice(None, -61.0)), 0.0)
    np.testing.assert_array_equal(made["sla"][1].sel(lat=slice(None, -60.0)), 0.0)
    # not a hole: the sea level there is the mean topography
    under = made["ssh"][1].sel(lat=slice(None, -60.0))
    np.testing.assert_allclose(under, 0.01 * under["lat"] + 0.0 * under, atol=1e-6)
    assert np.isfinite(made["ssh"]).all()
    # and the shrunk map in open water, with tracks all around
    open_water = made.sel(lat=slice(-58.5, None))
    np.testing.assert_allclose(open_water["sla"], 0.5 * open_water["mapped"], atol=1e-7)
    assert float(open_water["mapped"].std()) > 0.03
    assert float(np.abs(made["kept"].diff("lat")).max()) < 0.6

    # without the rule the map is that of today
    plain = {k: v for k, v in south.settings.items() if k != "fallback"}
    today = south.make(plain, "loud")
    assert set(today) == {"ssh", "sla"}
    np.testing.assert_array_equal(today["sla"], made["mapped"])

    # another factor is applied to the maps that are there, without the method
    monkeypatch.setattr(south.script, "anomaly_maps", None)
    south.settings["fallback"]["shrink"]["all"] = 1.0
    with pytest.raises(ValueError, match="another fallback"):
        south.script.score_maps(south.settings, "oi", south.folder / "oi")
    # the files on Azure are replaced too, and the commit is known
    stored = []
    monkeypatch.setattr(south.script, "store_folder", lambda *to: stored.append(to))
    monkeypatch.setattr(south.script, "commit", lambda: "later")
    folder = south.folder / "oi"
    south.script.make_maps(south.settings, "oi", folder, study="there")
    assert stored == [(folder, "there")]
    assert south.script.commits_of(folder) == ["later", "made up"]
    again = south.make(south.settings, "oi").sel(lat=slice(-58.5, None))
    np.testing.assert_allclose(again["sla"], again["mapped"], atol=1e-7)
    # and no rule at all gives today's map back
    off = south.make(plain, "oi")
    xr.testing.assert_equal(off["sla"], today["sla"])
    xr.testing.assert_allclose(off, today, rtol=1e-6)


def test_shrink_fits_the_maps_on_the_satellite_left_out(south, monkeypatch):
    script, settings = south.script, south.settings
    monkeypatch.setattr(script, "experiment", lambda _: settings)
    monkeypatch.setattr(script, "MAPS", south.folder.parent)
    name = south.folder.name
    south.make(settings, "oi")
    # maps that are twice the sea
    path = south.folder / "oi" / "2020-01.nc"
    twice = xr.load_dataset(path)
    days, lat, lon = (twice[name].values for name in ("time", "lat", "lon"))
    level = south.level(days[:, None, None], lat[:, None], lon)
    twice["mapped"] = twice["mapped"].copy(data=2.0 * level)
    twice["kept"] = xr.ones_like(twice["kept"])
    twice.to_netcdf(path)
    monkeypatch.setattr(script, "with_fallback", None)
    script.shrink(name, "oi")
    told = json.loads((south.folder / "oi" / "shrink.json").read_text())
    assert told["mission"] == "other"
    # ½, over what the line between two cells leaves of a wave: sinc²(½ / 4) = 0.95 east
    # and sinc²(½ / 6) = 0.98 north
    assert told["shrink"]["all"] == pytest.approx(0.54, abs=0.015)
    row = told["fits"]["all"]
    assert row["points"] > 50 and row["factor"] == pytest.approx(
        told["shrink"]["all"], abs=1e-3
    )

    # another factor changes nothing, but another mask and missing days are refused
    settings["fallback"]["shrink"]["all"] = 1.0
    script.shrink(name, "oi")
    settings["fallback"]["far_from_tracks"]["km"] = 500.0
    with pytest.raises(ValueError, match="another fallback"):
        script.shrink(name, "oi")
    settings["fallback"]["far_from_tracks"]["km"] = 400.0
    twice.isel(time=[0]).to_netcdf(path)
    with pytest.raises(ValueError, match="1 of 2 days"):
        script.shrink(name, "oi")

    settings["fallback"]["fit"]["mission"] = "judge"
    with pytest.raises(ValueError, match="scores this experiment"):
        script.shrink(name, "oi")
    settings["fallback"]["fit"]["mission"] = "two"
    with pytest.raises(ValueError, match="made the maps"):
        script.shrink(name, "oi")


def test_the_scores_by_regime_with_and_without_the_rule(south, monkeypatch):
    script, settings = south.script, south.settings
    lat, lon = np.arange(-70.0, -50.0, 0.5), np.arange(-5.0, 20.0, 0.5)
    for name, value in (("distance", 1000.0), ("variance", 1e-3)):
        field = np.full((lat.size, lon.size), value)
        xr.DataArray(field, {"lat": lat, "lon": lon}, ("lat", "lon")).to_netcdf(
            south.folder / f"{name}.nc"
        )
    settings["score"]["regimes"] = {
        "distance_km": str(south.folder / "distance.nc"),
        "variance": str(south.folder / "variance.nc"),
        "level": {"sla": 1},
    }
    monkeypatch.setattr(
        "geobench.kb.backends.geostack.published_maps.score_along_track",
        lambda *_: {"mu": 0.0},
    )
    south.make(settings, "oi")
    scores = script.score_maps(settings, "oi", south.folder / "oi")
    # the sea of the test has no ice, so the rule costs here, and the scores show it
    assert scores["mapped.all.mu"] > 0.6 > scores["all.mu"] > 0.0
    assert scores["mapped.all.count"] == scores["all.count"] > 50


def test_each_class_of_patches_gets_its_factor(south):
    settings = south.settings
    settings["fallback"] = {"shrink": {"ice": 0.0, "open": 1.0}}
    settings["patches"] = {"size_km": 700.0, "overlap_km": 200.0, "margin_km": 200.0}
    settings["classes"] = {
        "ice": {"run": "oi", "poleward_of": 61.0},
        "open": {"run": "loud"},
    }
    made = south.make(settings, "classes")
    np.testing.assert_array_equal(made["sla"].sel(lat=slice(None, -64.0)), 0.0)
    north = made.sel(lat=slice(-57.0, None))
    np.testing.assert_allclose(north["sla"], north["mapped"], atol=1e-7)
    # between them the factor goes from 0 to 1 over the strip, without a step
    alpha = (made["sla"] / made["mapped"].where(np.abs(made["mapped"]) > 0.02)).mean(
        ("time", "lon")
    )
    assert float(alpha.min("lat") + alpha.max("lat")) > 0.0
    assert float(np.abs(alpha.diff("lat")).max()) < 0.45
    del settings["fallback"]["shrink"]["ice"]
    with pytest.raises(ValueError, match="no factor for ice"):
        south.make(settings, "classes")


def test_a_patch_that_no_satellite_saw_has_no_anomaly(south):
    south.fly([0.0, 12.0], [-66.0, -55.0], 1500, unseen=lambda lat: lat < -58.0)
    settings = {k: v for k, v in south.settings.items() if k != "fallback"} | {
        "grid": {"lon": [1.0, 11.0, 0.5], "lat": [-65.0, -56.0, 0.5]},
        "runs": {"oi": OI},
        "patches": {"size_km": 500.0, "overlap_km": 50.0, "margin_km": 60.0},
    }
    made = south.make(settings, "oi")
    np.testing.assert_array_equal(made["sla"].sel(lat=slice(None, -64.0)), 0.0)
    assert float(made["sla"].sel(lat=slice(-57.5, None)).std()) > 0.03
