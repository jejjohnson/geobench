"""Published maps through the stage that scores them, on made-up files whose scores are
known. They need xrops with the scores of the mapping challenges."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
import yaml


metrics = pytest.importorskip("xrops.metrics", reason="needs xrops")
if not hasattr(metrics, "map_scores"):
    pytest.skip("needs an xrops with map_scores", allow_module_level=True)

ROOT = Path(__file__).resolve().parents[2]
ENTRY = yaml.safe_load((ROOT / "configs/scores/mapping_challenges.yaml").read_text())
FOLDERS = {key: b["record"] for key, b in ENTRY["benchmarks"].items()}


def _script():
    path = ROOT / "scripts" / "score_published.py"
    spec = importlib.util.spec_from_file_location("score_published", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cut(field: np.ndarray, axis: int, step: float, shortest: float) -> np.ndarray:
    """The field without what is shorter than `shortest` along an axis."""
    frequency = np.fft.rfftfreq(field.shape[axis], step)
    shape = [1] * field.ndim
    shape[axis] = -1
    kept = (frequency <= 1 / shortest).reshape(shape)
    return np.fft.irfft(
        np.fft.rfft(field, axis=axis) * kept, field.shape[axis], axis=axis
    )


@pytest.fixture(scope="module")
def raw(tmp_path_factory) -> Path:
    """Both challenges in small, with maps whose scores are known."""
    raw = tmp_path_factory.mktemp("raw")
    rng = np.random.default_rng(0)

    # --- 2020a: every scale of 1.5° and 8 days or longer, and nothing below ---
    record = raw / FOLDERS["2020a"]
    record.mkdir()
    # to 180° west, as the model's files, and a cell more than the box on each side
    lon, lat = np.arange(-64.2, -55.79, 0.1), np.arange(33.8, 42.21, 0.1)
    days = np.datetime64("2012-10-20") + np.arange(47)
    truth = rng.normal(size=(days.size, lat.size, lon.size))
    maps = _cut(_cut(truth, 2, 0.1, 1.5), 0, 1.0, 8.0)
    for k, day in enumerate(days):
        # two hours, whose mean is the day's
        hours = day.astype("datetime64[ns]") + np.array([0, 12], dtype="timedelta64[h]")
        xr.Dataset(
            {
                "sossheig": (
                    ("time", "lat", "lon"),
                    np.stack([truth[k] + 1, truth[k] - 1]),
                )
            },
            coords={"time": hours, "lat": lat, "lon": lon},
        ).to_netcdf(record / f"NATL60-CJM165_GULFSTREAM_{day}.nc")
    xr.Dataset(
        {"gssh": (("time", "lat", "lon"), maps)},
        coords={"time": days.astype("datetime64[ns]"), "lat": lat, "lon": lon},
    ).to_netcdf(record / ENTRY["maps"]["duacs_2020a"]["files"])

    # --- 2021a: maps of 0.9 times the sea level that the passes see ---
    record = raw / FOLDERS["2021a"]
    record.mkdir()
    lon, lat = np.arange(285.0, 315.1, 0.5), np.arange(23.0, 53.1, 0.5)
    days = np.datetime64("2016-12-31") + np.arange(6)
    plane = 0.05 * (lon - 300) + 0.03 * (lat[:, None] - 38)
    level = 0.9 * np.broadcast_to(plane, (days.size, *plane.shape))
    for maps in ENTRY["maps"].values():
        if maps["benchmark"] == "2021a":
            xr.Dataset(
                {"ssh": (("time", "lat", "lon"), level)},
                coords={"time": days.astype("datetime64[ns]"), "lat": lat, "lon": lon},
            ).to_netcdf(record / maps["files"])
    # one pass a day to the north, 7 km and a second apart
    along = np.arange(400)
    at = np.concatenate([np.full(400, 296.0 + 2 * d) for d in range(5)])
    north = np.tile(24.0 + along * 7 / 111.195, 5)
    seconds = np.concatenate([d * 86_400 + along for d in range(5)])
    level = 0.05 * (at - 300) + 0.03 * (north - 38)
    # the sea level is the sum of the anomaly and the mean, less a correction
    xr.Dataset(
        {
            "sla_unfiltered": ("time", level - 0.4 + 0.1),
            "mdt": ("time", np.full(level.size, 0.4)),
            "lwe": ("time", np.full(level.size, 0.1)),
        },
        coords={
            "time": np.datetime64("2016-12-31", "ns")
            + seconds.astype("timedelta64[s]"),
            "longitude": ("time", at),
            "latitude": ("time", north),
        },
    ).to_netcdf(record / ENTRY["benchmarks"]["2021a"]["reference"]["files"])
    return raw


@pytest.fixture(scope="module")
def known(raw) -> dict:
    """The entry, with the scores of the made-up maps as the published ones."""
    entry = copy.deepcopy(ENTRY)
    record = raw / FOLDERS["2020a"]
    hours = [xr.load_dataset(path) for path in sorted(record.glob("NATL60*"))]
    truth = xr.concat(hours, dim="time")["sossheig"].resample(time="1D").mean()
    maps = xr.load_dataset(record / ENTRY["maps"]["duacs_2020a"]["files"])["gssh"]
    box = {
        "lon": slice(-64.01, -55.99),
        "lat": slice(33.99, 42.01),
        "time": slice("2012-10-22", "2012-12-02"),
    }
    error, signal = (maps - truth).sel(box), truth.sel(box)
    mu = 1 - np.sqrt(float((error**2).mean() / (signal**2).mean()))
    entry["maps"]["duacs_2020a"]["published"] = {"mu": mu}
    for name, maps in entry["maps"].items():
        if maps["benchmark"] == "2021a":
            entry["maps"][name]["published"] = {"mu": 0.9, "sigma": 0.0}
    return entry


@pytest.fixture(scope="module")
def scored(raw, known) -> dict:
    return _script().score_all(known, raw)


def test_maps_of_known_scores_agree(scored, known):
    for name in known["maps"]:
        assert scored[f"{name}.within_tolerance"] == 1.0, name
    assert scored["duacs_2021a.mu"] == pytest.approx(0.9, abs=1e-6)


def test_the_resolved_scales_are_where_the_maps_were_cut(scored):
    # in frequency within one step of the transform: 1 / 8.1° and 1 / 42 days
    assert abs(1 / scored["duacs_2020a.wavelength"] - 1 / 1.5) < 1 / 8.1
    assert abs(1 / scored["duacs_2020a.period"] - 1 / 8.0) < 1 / 42


def test_a_published_score_moved_by_two_hundredths_does_not(raw, known):
    moved = copy.deepcopy(known)
    moved["maps"]["duacs_2020a"]["published"]["mu"] += 0.02
    moved["maps"]["miost_2021a"]["published"]["mu"] += 0.02
    found = _script().score_all(moved, raw)
    wrong = [name for name in moved["maps"] if not found[f"{name}.within_tolerance"]]
    assert wrong == ["duacs_2020a", "miost_2021a"]


def test_a_record_that_is_missing_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="NATL60"):
        _script().score_all(ENTRY, tmp_path)


def test_the_score_of_a_challenge_takes_its_own_segments():
    from geobench.kb.backends.geostack.published_maps import score_along_track

    # maps of zero under a pass that sees 3 cm, up and down with 100 km
    lat = np.linspace(33.0, 43.0, 175)
    days = np.arange("2021-01-01", "2021-01-04", dtype="datetime64[D]")
    level = xr.DataArray(
        np.zeros((3, 3, 11)),
        {
            "time": days.astype("datetime64[ns]"),
            "lat": [33.0, 38.0, 43.0],
            "lon": np.arange(11.0),
        },
        ("time", "lat", "lon"),
    )
    seconds = (np.arange(lat.size) * 0.95e9).astype("timedelta64[ns]")
    seen = 0.03 * np.sqrt(2) * np.sin(2 * np.pi * (lat - 33.0) * 111.2 / 100.0)
    track = xr.Dataset(
        {"ssh": ("points", seen)},
        {
            "time": ("points", np.datetime64("2021-01-02T06", "ns") + seconds),
            "lat": ("points", lat),
            "lon": ("points", np.full(lat.size, 5.0)),
        },
    )
    found = score_along_track(
        level, track, {"segment_km": 300.0, "spacing_km": 6.386818, "overlap": 0.5}
    )
    assert found["rmse"] == pytest.approx(0.03, rel=0.02)
    assert found["mu"] == pytest.approx(0.0, abs=0.02)


def test_scores_of_an_error_that_is_a_share_of_the_level():
    # an error of a quarter of the level everywhere, on points that the map holds
    from geobench.kb.backends.geostack.published_maps import score_along_track

    days = np.datetime64("2019-01-01", "ns") + np.arange(3) * np.timedelta64(1, "D")
    lat, lon = np.arange(30.0, 41.0), np.arange(290.0, 301.0)
    level = xr.DataArray(
        np.broadcast_to(lat[:, None] / 40, (3, lat.size, lon.size)),
        {"time": days, "lat": lat, "lon": lon},
        ("time", "lat", "lon"),
    )
    north = np.linspace(31.0, 45.0, 300)
    track = xr.Dataset(
        {"ssh": ("points", north / 40)},
        {
            "time": ("points", days[1] + np.arange(300) * np.timedelta64(1, "s")),
            "lat": ("points", north),
            "lon": ("points", np.full(300, 295.0)),
        },
    )
    found = score_along_track(0.75 * level, track)
    seen = north[north <= 40.0] / 40
    assert found["mu_rms"] == pytest.approx(0.75)
    assert found["rmse"] == pytest.approx(0.25 * np.sqrt(np.mean(seen**2)))


def test_a_gain_counts_whole_blocks_of_days():
    from geobench.kb.backends.geostack.published_maps import track_gain

    days = np.datetime64("2020-01-02", "ns") + np.arange(70) * np.timedelta64(1, "D")
    before = xr.DataArray(np.full(70, 0.1), {"time": ("points", days)}, ("points",))
    redrawn = {"block_days": 7, "draws": 4000, "seed": 0}
    told = track_gain(before, 0.9 * before, **redrawn)
    assert told["gain"] == pytest.approx(0.1)
    assert (told["blocks"], told["points"]) == (10, 70)
    assert (told["chance"], told["chance_2"]) == (1.0, 1.0)
    # better in one block of ten: it is not drawn with a chance of 0.9¹⁰ = 0.35
    once = before.where(np.arange(70) >= 7, 0.05)
    told = track_gain(before, once, **redrawn)
    assert told["chance"] == pytest.approx(1 - 0.9**10, abs=0.03)
    # a hole in either map leaves the point out of both
    holed = before.where(np.arange(70) != 3)
    assert track_gain(before, holed, **redrawn)["points"] == 69
