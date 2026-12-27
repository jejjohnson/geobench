"""Maps of a wide ocean in patches: the fade of QG, the class of a patch, and the loop
of the script over a made-up sea. They need the `mapping` environment."""

from __future__ import annotations

import copy
import json
import shutil
from itertools import groupby
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml


pytest.importorskip("sesmax_experiment.mapping", reason="needs sesmax")
pytest.importorskip("geopatcher", reason="needs geopatcher")
jax = pytest.importorskip("jax")

from geobench.kb.backends.geostack import patch_maps, published_maps
from geobench.kb.backends.geostack.patch_maps import (
    Fade,
    Frame,
    facing,
    faded,
    false_current,
    map_patch,
    on_cells,
    patch_classes,
    patch_frame,
    patched_grid,
    qg_frames,
    shared_strip,
)


@pytest.fixture(autouse=True)
def _double():
    with jax.enable_x64(True):
        yield


REPOSITORY = Path(__file__).resolve().parents[2]
FADE = Fade((10.0, 15.0))
OI = {
    "level": {"sla": 1},
    "average": 1,
    "reach": 5.0,
    "noise": 0.01,
    "scales": [{"std": 0.1, "days": 10.0, "north": 150.0, "east": 150.0}],
}
#: One fit that the flow carries, the quickest run on QG.
QG = {
    **OI,
    "around": "oi",
    "pad": 2,
    "repeats": 0,
    "flow": {"wave_speed": 2.7, "beta": True, "spacing": 60.0, "shortest": 200.0},
}


# --- the fade -----------------------------------------------------------------


@pytest.mark.parametrize("side", [1.0, -1.0])
def test_the_weight_of_qg_rises_from_10_to_15_degrees(side):
    lat = side * np.array([0.0, 5.0, 10.0, 12.5, 15.0, 40.0])
    np.testing.assert_allclose(FADE.by_latitude(lat), [0, 0, 0, 0.5, 1, 1], atol=1e-15)


def test_the_weight_falls_towards_the_pole_and_over_the_shelf():
    grid = patched_grid(
        [0.0, 4.0, 1.0], [50.0, 60.0, 1.0], size_km=3000.0, overlap_km=10
    )
    (cells,) = grid.boxes().values()
    near = np.ones((11, 5))
    near[:, 0] = 0.25
    weight = Fade((10.0, 15.0), (55.0, 60.0), near).of_patch(grid, cells)
    np.testing.assert_allclose(weight[:, 1], [1] * 6 + [0.8, 0.6, 0.4, 0.2, 0.0])
    # the smallest of the weights holds
    np.testing.assert_allclose(weight[:, 0], [0.25] * 9 + [0.2, 0.0])


@pytest.mark.parametrize("limits", [(15.0, 10.0), (-10.0, 10.0)])
def test_a_fade_goes_up_in_latitude(limits):
    with pytest.raises(ValueError, match="to a higher"):
        Fade(limits)


def test_two_equal_maps_give_the_same_map_back():
    rng = np.random.default_rng(0)
    level, weight = rng.normal(size=(3, 20, 5)), rng.uniform(size=(20, 5))
    np.testing.assert_array_equal(faded(level, level, weight), level)


def test_a_fade_is_the_weighted_mean_of_its_maps():
    flow, into = np.full((1, 3, 1), 2.0), np.zeros((1, 3, 1))
    # a map that is missing where it does not count leaves no hole
    flow[0, 0] = np.nan
    weight = np.array([[0.0], [0.25], [1.0]])
    np.testing.assert_allclose(faded(flow, into, weight)[0, :, 0], [0.0, 0.5, 2.0])


def test_the_false_current_of_two_centimetres_at_12_5_degrees():
    lat, lon = np.arange(8.0, 18.01, 0.25), np.array([0.0, 0.25])
    weight = np.repeat(FADE.by_latitude(lat)[:, None], 2, axis=1)
    into = np.zeros((1, lat.size, 2))
    speed = false_current(into + 0.02, into, weight, lat, lon)[0, :, 0]
    # (g/f) Δx̂ ∂w/∂s, with f = 2Ω sin φ and 5° of 111.2 km each, by hand
    by_hand = 9.80665 / (2 * 7.2921e-5 * np.sin(np.radians(12.5))) * 0.02 / (5 * 111195)
    assert speed[lat == 12.5] == pytest.approx(by_hand, rel=2e-3)
    assert by_hand == pytest.approx(0.011, abs=5e-4)
    # no weight changes there, so no current is made
    np.testing.assert_array_equal(speed[(lat < 9.9) | (lat > 15.3)], 0.0)


# --- what QG maps in a patch --------------------------------------------------


def _patch(lat, size_km=3000.0):
    grid = patched_grid([0.0, 4.0, 1.0], lat, size_km=size_km, overlap_km=10.0)
    (cells,) = grid.boxes().values()
    box = {"lon": [-1.0, 5.0], "lat": [lat[0] - 1.0, lat[1] + 1.0]}
    frame = patch_frame(grid, cells, box, 200.0)
    weight = FADE.of_patch(grid, cells)
    return frame, weight, qg_frames(frame, weight, FADE, box, size_km)


def _maps_of(calls):
    def maps_of(frame: Frame, by_method: bool) -> np.ndarray:
        calls.append((frame, by_method))
        shape = [round((e - s) / d) + 1 for s, e, d in (frame.lat, frame.lon)]
        return np.full((2, *shape), 1.0 if by_method else 0.0)

    return maps_of


def test_qg_is_not_called_within_10_degrees():
    calls = []
    frame, weight, parts = _patch([-8.0, 8.0, 1.0])
    maps, report = map_patch(frame, _maps_of(calls), fade=(weight, parts))
    assert [by for _, by in calls] == [False] and not report
    np.testing.assert_array_equal(maps, 0.0)


@pytest.mark.parametrize("side", [1, -1])
def test_qg_ends_at_10_degrees_in_a_patch_that_crosses_them(side):
    lat = [5.0, 20.0, 1.0] if side > 0 else [-20.0, -5.0, 1.0]
    calls = []
    frame, weight, parts = _patch(lat)
    maps, report = map_patch(frame, _maps_of(calls), fade=(weight, parts))
    (qg,) = [part for part, by in calls if by]
    assert np.min(np.abs(qg.lat[:2])) == 11.0
    assert np.min(np.abs(qg.box["lat"])) == 10.0
    # one where QG holds and zero where the other does
    np.testing.assert_allclose(maps[0, :, 0], weight[:, 0])
    assert report["false_current_max"] >= report["false_current_rms"] > 0.0


def test_qg_runs_on_both_sides_of_the_equator_in_a_tall_patch():
    calls = []
    frame, weight, parts = _patch([-13.0, 14.0, 1.0], size_km=4000.0)
    maps, _ = map_patch(frame, _maps_of(calls), fade=(weight, parts))
    lats = sorted(part.lat[:2] for part, by in calls if by)
    assert lats == [[-13.0, -11.0], [11.0, 14.0]]
    np.testing.assert_allclose(maps[0, :, 0], weight[:, 0])


def test_a_patch_beyond_the_fade_is_its_method_alone():
    calls = []
    frame, weight, parts = _patch([20.0, 30.0, 1.0])
    maps, report = map_patch(frame, _maps_of(calls), fade=(weight, parts))
    assert [by for _, by in calls] == [True] and not report
    np.testing.assert_array_equal(maps, 1.0)


# --- the patches and their classes --------------------------------------------


def test_the_strip_is_eight_deformation_radii_between_its_limits():
    width = shared_strip(
        overlap_km=280.0, overlap_radii=8.0, wave_speed=2.7, overlap_most_km=800.0
    )
    # 8 × 2.7 m/s over f at 20°
    by_hand = 8 * 2.7 / (2 * 7.2921e-5 * np.sin(np.radians(20.0))) / 1e3
    assert width(20.0, 0.0) == pytest.approx(by_hand, rel=1e-4)
    assert (width(0.0, 0.0), width(60.0, 0.0)) == (800.0, 280.0)
    with pytest.raises(ValueError, match="needs a wave_speed"):
        shared_strip(overlap_km=280.0, overlap_radii=8.0)


def test_the_patches_of_one_smooth_field_give_it_back_across_the_date_line():
    grid = patched_grid(
        [170.0, 200.0, 0.5], [0.0, 20.0, 0.5], size_km=1100.0, overlap_km=280.0
    )
    boxes = grid.boxes()
    assert len(boxes) > 4
    field = np.sin(grid.lat)[:, None] + np.cos(grid.lon)
    parts = [(b, field[b["lat"]][:, b["lon"]][None]) for b in boxes.values()]
    np.testing.assert_allclose(grid.join(parts, days=1)[0], field, atol=1e-12)
    # patches that agree have no variance, and a cell of one patch has none to tell
    spread = grid.variance(parts, days=1)[0]
    assert np.isnan(spread).any() and np.nanmax(spread) < 1e-20
    off = [(b, data + 0.1 * (i == 0)) for i, (b, data) in enumerate(parts)]
    assert np.nanmax(grid.variance(off, days=1)) == pytest.approx(0.1**2 / 2)
    # and the shares of the classes add up, without a step from one to the next
    classes = {n: "warm" if b.centre[0] < 10.0 else "cold" for n, b in boxes.items()}
    shares = grid.shares(classes)
    np.testing.assert_allclose(shares.sum("class"), 1.0)
    assert float(np.abs(shares.diff("lat")).max()) < 0.3
    assert float(shares.sel({"class": "warm"})[0].min()) == 1.0


def test_a_grid_holds_no_meridian_twice():
    with pytest.raises(ValueError, match="twice"):
        patched_grid([0.0, 360.0, 1.0], [0.0, 9.0, 1.0], size_km=900.0, overlap_km=99.0)


def test_a_patch_takes_the_first_class_whose_rules_hold():
    grid = patched_grid(
        [0.0, 10.0, 0.5], [0.0, 80.0, 0.5], size_km=1100.0, overlap_km=280.0
    )
    boxes = grid.boxes()
    lat = np.repeat(grid.lat[:, None], grid.lon.size, axis=1)
    variance = np.where(np.abs(lat - 35.0) < 8.0, 0.05, 0.001)
    # not known on land, which does not count
    variance[:, 0] = np.nan
    to_land = np.where(lat > 57.0, 50.0, 500.0)
    rules = {
        "band": {"run": "a", "lat": [-10.0, 10.0]},
        "strong": {"run": "b", "variance_above": 0.02},
        "ice": {"run": "d", "poleward_of": 72.0},
        "coast": {"run": "c", "coast_km": 200.0},
        "quiet": {"run": "e"},
    }
    found = patch_classes(boxes, rules, variance=variance, to_land=to_land)
    by_lat = {}
    for name, box in boxes.items():
        by_lat.setdefault(box.centre[0], set()).add(found[name])
    assert all(len(each) == 1 for each in by_lat.values())
    of = [next(iter(by_lat[lat])) for lat in sorted(by_lat)]
    # from the equator to the pole
    assert [name for name, _ in groupby(of)] == [
        "band",
        "quiet",
        "strong",
        "quiet",
        "coast",
        "ice",
    ]

    with pytest.raises(ValueError, match="no class takes"):
        patch_classes(boxes, {"band": rules["band"]})
    with pytest.raises(ValueError, match="no rule depth"):
        patch_classes(boxes, {"deep": {"run": "a", "depth": 1.0}})
    with pytest.raises(ValueError, match="map of the variance"):
        patch_classes(boxes, rules)


def test_a_field_is_read_on_both_sides_of_the_date_line():
    lon = np.arange(-180.0, 180.0, 1.0)
    field = xr.DataArray(lon[None] % 360.0, {"lat": [0.0], "lon": lon}, ("lat", "lon"))
    cells = np.array([178.0, 181.0, 190.0])
    np.testing.assert_array_equal(on_cells(field, np.array([0.0]), cells)[0], cells)
    # one that needs no change is the same object, so today's maps cannot move
    assert facing(field, [-10.0, 10.0]) is field


def test_the_wide_grid_of_a_patch_keeps_its_cells():
    frame = Frame(
        [2.0, 4.0, 0.5],
        [1.0, 3.0, 0.5],
        {"lon": [1.1, 5.1], "lat": [0, 4]},
        slice(0, 5),
    )
    wide = {"lon": [0.0, 10.0, 0.2], "lat": [0.0, 10.0, 0.2], "topography": "mdt.nc"}
    cut = frame.cut(wide)
    np.testing.assert_allclose(cut["lon"], [1.2, 5.0, 0.2])
    np.testing.assert_allclose(cut["lat"], [0.0, 4.0, 0.2])
    assert cut["topography"] == "mdt.nc"
    with pytest.raises(ValueError, match="finer step or more margin"):
        frame.cut({**wide, "lon": [0.0, 10.0, 2.5]})


# --- the loop of the script ---------------------------------------------------


def _band(ocean, east: float = 182.0) -> dict:
    """An experiment from 5° to 20° N over the date line, by OI and by QG."""
    ocean.fly([176.0, 188.0], [4.0, 21.0], 1500)
    settings = copy.deepcopy(ocean.settings)
    mean = xr.open_dataset(ocean.folder / "mdt.nc")["mdt"]
    mean.to_netcdf(ocean.folder / "wide.nc")
    wide = {
        "lon": [176.0, 188.0, 0.25],
        "lat": [4.0, 21.0, 0.25],
        "topography": str(ocean.folder / "wide.nc"),
    }
    return {
        **settings,
        "grid": {"lon": [177.0, east, 0.5], "lat": [5.0, 20.0, 0.5]},
        "patches": {"size_km": 700.0, "overlap_km": 200.0, "margin_km": 110.0},
        "fade": {"qg": [10.0, 15.0], "into": "oi"},
        "runs": {"oi": OI, "qg": {**QG, "wide": wide}},
    }


@pytest.mark.slow
def test_a_band_from_5_to_20_degrees_runs_through_both_methods(ocean, monkeypatch):
    script, settings = ocean.script, _band(ocean)
    settings["classes"] = {
        "band": {"run": "oi", "lat": [-8.0, 8.0]},
        "rest": {"run": "qg"},
    }
    boxes, carried = [], script._carried
    monkeypatch.setattr(
        script, "_carried", lambda s, *rest: boxes.append(s) or carried(s, *rest)
    )
    made = ocean.make(settings, "classes")
    notes = script._patch_notes(ocean.folder / "classes")
    assert {note["class"] for note in notes} == {"band", "rest"}

    # QG ran, and never on a cell or in a box within 10° of the equator
    assert boxes
    assert min(each["grid"]["lat"][0] for each in boxes) > 10.0
    assert min(each["box"]["lat"][0] for each in boxes) >= 10.0
    # once for each patch of its class
    assert len(boxes) == sum(note["class"] == "rest" for note in notes)

    # the maps are the sea, across the patches, the fade and the date line
    days = made["time"].values
    lat, lon = made["lat"].values, made["lon"].values
    truth = ocean.level(days[:, None, None], lat[:, None], lon)
    inner = (slice(None), slice(2, -2), slice(2, -2))
    error = np.std((made["sla"].values - truth)[inner])
    assert error < 0.25 * np.std(truth)
    np.testing.assert_allclose(
        made["ssh"] - made["sla"],
        np.broadcast_to(0.01 * lat[:, None], truth.shape),
        atol=1e-6,
    )

    # the scores say what the fade did, and which commit made the patches
    monkeypatch.setattr(
        "geobench.kb.backends.geostack.published_maps.score_along_track",
        lambda *_: {"mu": 0.0},
    )
    scores = script.score_maps(settings, "classes", ocean.folder / "classes")
    assert 0.0 < scores["false_current_rms"] < scores["false_current_max"] < 1.0
    assert script.commits_of(ocean.folder / "classes") == ["made up"]


def test_one_patch_gives_the_maps_of_today(ocean):
    ocean.fly([176.0, 184.0], [28.0, 36.0], 800)
    grid = {"lon": [177.0, 183.0, 0.5], "lat": [29.0, 35.0, 0.5]}
    today = {**ocean.settings, "grid": grid, "runs": {"oi": OI}}
    before = ocean.make(today, "oi")
    # a box as wide as the passes, so that both see the same
    patches = {"size_km": 5000.0, "overlap_km": 100.0, "margin_km": 1000.0}
    (ocean.folder / "oi").rename(ocean.folder / "today")
    after = ocean.make({**today, "patches": patches}, "oi")
    assert len(list((ocean.folder / "oi/patches").rglob("*.nc"))) == 1
    assert float(before["sla"].std()) > 0.03
    # a patch is stored in single precision
    np.testing.assert_allclose(after["sla"], before["sla"], atol=2e-8)
    np.testing.assert_allclose(after["ssh"], before["ssh"], atol=1e-7)


def test_a_run_that_stops_after_two_patches_makes_only_the_rest(ocean, monkeypatch):
    script, settings = ocean.script, _band(ocean, east=187.0)
    monkeypatch.setattr(script, "anomaly_maps", ocean.true_maps)
    made, whole = [], script.map_patch

    def stops(frame, *rest, **more):
        if len(made) == 2:
            raise KeyboardInterrupt
        made.append(frame.box)
        return whole(frame, *rest, **more)

    monkeypatch.setattr(script, "map_patch", stops)
    with pytest.raises(KeyboardInterrupt):
        ocean.make(settings, "oi")
    folder = ocean.folder / "oi"
    assert not list(folder.glob("*.nc"))
    first = {p.name: p.stat().st_mtime_ns for p in folder.rglob("*.nc")}
    assert len(first) == 2

    # other settings do not go on with them
    with pytest.raises(ValueError, match="other patches"):
        other = {**settings, "patches": {**settings["patches"], "size_km": 800.0}}
        ocean.make(other, "oi")

    again = []

    def counts(frame, *rest, **more):
        again.append(frame.box)
        return whole(frame, *rest, **more)

    monkeypatch.setattr(script, "map_patch", counts)
    ocean.make(settings, "oi")
    count = len(script.patch_plan(settings, "oi").boxes)
    assert count > 4 and len(again) == count - 2
    assert not any(box in made for box in again)
    after = {p.name: p.stat().st_mtime_ns for p in folder.glob("patches/*/*.nc")}
    assert len(after) == count and first.items() <= after.items()
    # a patch of other days is not joined, though its month has the same name
    (folder / "2020-01.nc").unlink()
    with pytest.raises(ValueError, match="not 2020-01-11 to 2020-01-12"):
        ocean.make({**settings, "days": ["2020-01-11", "2020-01-12"]}, "oi")
    ocean.make(settings, "oi")
    # and nothing at all a third time
    monkeypatch.setattr(script, "map_patch", None)
    ocean.make(settings, "oi")


def test_the_example_of_the_docs_runs(ocean, monkeypatch):
    script = ocean.script
    page = (REPOSITORY / "docs" / "design" / "patched_maps.md").read_text()
    settings = yaml.safe_load(page.split("```yaml")[1].split("```")[0])
    ocean.fly(settings["box"]["lon"], settings["box"]["lat"], 1500)
    # --- the files that it names ---
    monkeypatch.setattr(script, "REPOSITORY", ocean.folder)
    settings["record"] = "."
    lat, lon = np.arange(0.0, 30.0, 0.5), np.arange(170.0, 195.0, 0.5)
    whole = xr.DataArray(
        np.ones((lat.size, lon.size)), {"lat": lat, "lon": lon}, ("lat", "lon")
    )
    fields = {
        "distance": 1000.0 * whole,
        "variance": xr.where(lat[:, None] > 15.0, 0.05, 0.001) * whole,
        "wide": 0.0 * whole,
    }
    for name, field in fields.items():
        field.to_netcdf(ocean.folder / f"{name}.nc")
    days = np.array(settings["days"], "M8[ns]")
    ice = (80.0 * (whole["lat"] > 19.0) * whole).expand_dims(time=days)
    ice.rename("ice_conc").assign_attrs(units="%").to_netcdf(ocean.folder / "ice.nc")

    monkeypatch.setattr(script, "anomaly_maps", ocean.true_maps)
    made = ocean.make(settings, "classes")
    notes = script._patch_notes(ocean.folder / "classes")
    assert {note["class"] for note in notes} == {"equator", "strong", "quiet"}
    # both methods saw the same sea, so what is left is the fallback
    truth = ocean.true_maps(settings, {}, settings["days"])
    np.testing.assert_allclose(made["mapped"], truth, atol=1e-6)
    np.testing.assert_array_equal(made["sla"].sel(lat=20.0), 0.0)
    np.testing.assert_allclose(
        made["sla"].sel(lat=5.0), 0.5 * made["mapped"].sel(lat=5.0), atol=1e-6
    )
    np.testing.assert_allclose(
        made["sla"].sel(lat=16.0), made["mapped"].sel(lat=16.0), atol=1e-6
    )


def test_a_patch_that_is_off_shows_at_its_seams(ocean, monkeypatch):
    script, settings = ocean.script, _band(ocean, east=187.0)
    settings["score"]["gain"] = {"block_days": 7, "draws": 100, "seed": 0}
    whole, made = script.map_patch, []

    def one_is_off(frame, *rest, **more):
        values, report = whole(frame, *rest, **more)
        made.append(frame.box)
        return values + (0.05 if len(made) == 1 else 0.0), report

    monkeypatch.setattr(script, "anomaly_maps", ocean.true_maps)
    monkeypatch.setattr(script, "map_patch", one_is_off)
    monkeypatch.setattr(script, "experiment", lambda name: settings)
    monkeypatch.setattr(script, "MAPS", ocean.folder)
    monkeypatch.setattr(script, "commit", lambda: "made up")
    ocean.make(settings, "oi")
    (ocean.folder / "sea").mkdir()
    (ocean.folder / "oi").rename(ocean.folder / "sea/oi")
    script.seams("sea", "oi", whole="sea/oi")
    told = json.loads((ocean.folder / "sea/oi/seams.json").read_text())
    # the maps beside them are the same ones here
    assert told["excess_whole"] == told["excess_shared"] == told["excess"]
    # only the strips of the first patch differ, and by 5 cm
    assert 0.005 < told["neighbour_rms"] < 0.05
    assert told["excess"] == pytest.approx(
        told["rmse_strip"] / told["rmse_inside"] - 1.0
    )
    # the runs of two experiments compare over the days of the first; the sea of this
    # test is too small for the spectra of a report
    monkeypatch.setattr(
        published_maps,
        "along_track_report",
        lambda maps, track, _: xr.Dataset(
            {
                "sampled": published_maps.on_track(maps, track),
                "seen": track["ssh"],
                "score_t": ("day", [0.5, 0.6]),
            }
        ),
    )
    other = shutil.copytree(ocean.folder / "sea/oi", ocean.folder / "lake/oi")
    script.compare("sea", "oi", "lake/oi")
    told = json.loads((other / "gain_over_sea_oi.json").read_text())
    assert (told["all"]["gain"], told["all"]["chance"]) == (0.0, 0.0)
    # and the table holds what both found
    scores = {"task": "reanalysis", "mu": 0.5, "sigma": 0.1, "wavelength": 100.0}
    (other / "scores.json").write_text(json.dumps(scores))
    monkeypatch.setattr(script, "METRICS", ocean.folder)
    script.table("lake", "oi")
    row = json.loads((ocean.folder / "lake.json").read_text())["oi"]
    assert row["gain_over"] == {"sea_oi": {**told["all"], "git_commit": "made up"}}
    assert row["seams"]["whole"] == "sea/oi"
    with pytest.raises(ValueError, match="not mapped in patches"):
        settings = {k: v for k, v in settings.items() if k not in ("patches", "fade")}
        script.seams("sea", "oi")


@pytest.mark.parametrize("key", ["classes", "fade"])
def test_classes_and_fades_need_patches(ocean, key):
    ocean.settings = {}
    settings = {
        "task": "reanalysis",
        "runs": {"oi": OI},
        "classes": {"all": {"run": "oi"}},
        "fade": {"qg": [10.0, 15.0], "into": "oi"},
    }
    del settings["fade" if key == "classes" else "classes"]
    with pytest.raises(ValueError, match=f"{key} need patches"):
        ocean.script.patch_plan(settings, "oi")


def test_the_runs_of_the_classes_map_the_same_level_for_the_same_task(ocean):
    settings = _band(ocean)
    settings["classes"] = {"all": {"run": "oi"}, "rest": {"run": "qg"}}
    settings["runs"]["qg"]["level"] = {"sla": 1, "mdt": 1}
    with pytest.raises(ValueError, match="same level"):
        ocean.script.patch_plan(settings, "classes")
    settings["runs"]["qg"] = {
        **settings["runs"]["qg"],
        "level": OI["level"],
        "task": "analysis",
    }
    with pytest.raises(ValueError, match="task of its own"):
        ocean.script.patch_plan(settings, "classes")
    # nor may a run by its name fade into one that knows other passes
    with pytest.raises(ValueError, match="oi has a task of its own"):
        ocean.script.patch_plan(settings, "qg")
    settings["runs"]["qg"] = {
        **settings["runs"]["qg"],
        "task": "reanalysis",
        "missions": ["one"],
    }
    with pytest.raises(ValueError, match="same missions"):
        ocean.script.patch_plan(settings, "classes")


def test_distances_are_km_on_the_sphere():
    lat, lon = np.arange(-2.0, 2.1, 1.0), np.arange(0.0, 5.0, 1.0)
    places = np.zeros((5, 5), bool)
    places[2, 0] = True
    field = xr.DataArray(places, {"lat": lat, "lon": lon}, ("lat", "lon"))
    distance = patch_maps.distance_from(field)
    assert float(distance[2, 3]) == pytest.approx(3 * 111.2, rel=1e-3)
    assert np.isinf(patch_maps.distance_from(field & False)).all()
