"""The reader of altimeter files, the averages along a pass, and the store on Azure."""

from __future__ import annotations

import datetime
import sys
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest
import xarray as xr

from geobench.core.store import VARIABLES, store_folder
from geobench.worlds.observers.altimeters import (
    average_passes,
    cut_passes,
    gridded_topography,
    published_level,
    read_passes,
    track_in_box,
)


def test_a_file_is_read_in_the_box_and_the_days_with_its_signed_level(tmp_path):
    time = np.array(
        [
            "2017-01-01T00:00",
            "2017-01-02T23:59",
            "2017-01-03T00:00",
            "2017-01-01T12:00",
            "2017-01-01T13:00",
            "2017-01-01T14:00",
        ],
        dtype="datetime64[ns]",
    )
    # the last three: west longitudes, outside the box, and a missing value
    columns = {
        "longitude": [300.0, 305.0, 300.0, -60.0, 290.0, 300.0],
        "latitude": [38.0, 43.0, 38.0, 33.0, 38.0, 38.0],
        "sla_unfiltered": [0.1, 0.2, 0.3, 0.4, 0.5, np.nan],
        "mdt": [1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
        "lwe": [0.01, 0.02, 0.03, 0.04, 0.05, 0.06],
    }
    path = tmp_path / "passes.nc"
    xr.Dataset({k: ("time", v) for k, v in columns.items()}, {"time": time}).to_netcdf(
        path
    )
    seen = read_passes(
        path,
        {"sla_unfiltered": 1, "mdt": 1, "lwe": -1},
        box={"lon": [295, 305], "lat": [33, 43]},
        days=["2017-01-01", "2017-01-02"],
    )
    np.testing.assert_allclose(seen["level"], [1.09, 1.36, 1.18])
    np.testing.assert_allclose(seen["lon"], [300.0, 300.0, 305.0])
    assert (np.diff(seen["time"].values) > np.timedelta64(0, "ns")).all()


def test_a_box_may_hold_the_prime_meridian_and_leave_out_another_sea(tmp_path):
    columns = {
        # beside the Greenwich meridian in both styles, outside, and in the other sea
        "longitude": [355.0, -4.0, 2.0, 30.0, 359.0],
        "latitude": [36.0, 36.0, 38.0, 38.0, 45.0],
        "sla_unfiltered": [0.1, 0.2, 0.3, 0.4, 0.5],
        "mdt": np.zeros(5),
    }
    time = np.datetime64("2017-01-01", "ns") + np.arange(5)
    path = tmp_path / "passes.nc"
    xr.Dataset({k: ("time", v) for k, v in columns.items()}, {"time": time}).to_netcdf(
        path
    )
    seen = read_passes(
        path,
        {"sla_unfiltered": 1},
        box={"lon": [-6, 20], "lat": [30, 46]},
        days=["2017-01-01", "2017-01-01"],
        without=[{"lon": [-6, 0], "lat": [42.5, 46]}],
    )
    np.testing.assert_allclose(seen["lon"], [-5.0, -4.0, 2.0])
    np.testing.assert_allclose(seen["level"], [0.1, 0.2, 0.3])


def test_an_average_never_joins_two_passes():
    # seven points of one pass, then three of another
    seconds = np.r_[np.arange(7), 100 + np.arange(3)].astype("datetime64[s]")
    level = np.r_[np.arange(7.0), 50.0, 51.0, 52.0]
    passes = xr.Dataset(
        {"level": ("points", level)}, {"time": ("points", seconds.astype("M8[ns]"))}
    )
    means = average_passes(passes, 5)
    # the two points left of the first pass are fewer than half of five
    np.testing.assert_allclose(means["level"], [2.0, 51.0])
    expected = np.array([2, 101], "datetime64[s]")
    assert (means["time"].values == expected).all()


class FakeAzure:
    """Files as a dict, with what `store_folder` asks of adlfs."""

    files: ClassVar[dict[str, dict]] = {}

    def __init__(self, **_):
        pass

    def invalidate_cache(self):
        pass

    def find(self, root, detail):
        return {k: v for k, v in self.files.items() if k.startswith(f"{root}/")}

    def put_file(self, path, name, overwrite):
        with open(path, "rb") as file:
            size = len(file.read())
        now = datetime.datetime.now(datetime.UTC) + datetime.timedelta(seconds=1)
        self.files[name] = {"size": size, "last_modified": now}

    def info(self, name, refresh):
        return self.files[name]


@pytest.fixture
def azure(monkeypatch):
    monkeypatch.setattr(FakeAzure, "files", {})
    module = SimpleNamespace(AzureBlobFileSystem=FakeAzure)
    monkeypatch.setitem(sys.modules, "adlfs", module)
    for name in VARIABLES:
        monkeypatch.setenv(f"AZURE_STORAGE_{name}", name.lower())
    return FakeAzure


def test_an_average_never_joins_the_passes_of_two_satellites():
    # the second satellite passed an hour before the first
    seconds = np.array([3600, 3601, 3602, 0, 1, 2], "datetime64[s]").astype("M8[ns]")
    level = ("points", np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0]))
    passes = xr.Dataset({"level": level}, {"time": ("points", seconds)})
    assert average_passes(passes, 2)["level"].values.tolist() == [1.0, 1.0, 5.0, 5.0]


def test_only_new_and_changed_files_are_stored(tmp_path, azure):
    (tmp_path / "part").mkdir()
    (tmp_path / "part" / "a.nc").write_text("one")
    (tmp_path / "b.partial").write_text("half")
    assert store_folder(tmp_path, "study/run") == ["part/a.nc"]
    assert list(azure.files) == ["container/folder/geobench/browse/study/run/part/a.nc"]
    assert store_folder(tmp_path, "study/run") == []
    (tmp_path / "part" / "a.nc").write_text("other")
    assert store_folder(tmp_path, "study/run") == ["part/a.nc"]


def test_a_store_needs_its_variables_and_stays_in_its_folder(
    tmp_path, azure, monkeypatch
):
    for study in ("../other", "study//run", ""):
        with pytest.raises(ValueError, match="not a folder"):
            store_folder(tmp_path, study)
    monkeypatch.delenv("AZURE_STORAGE_FOLDER")
    with pytest.raises(ValueError, match="AZURE_STORAGE_FOLDER"):
        store_folder(tmp_path, "study")


def test_a_topography_is_gridded_from_the_points_that_repeat_a_track():
    rng = np.random.default_rng(0)
    # every place is seen twice, 2 cm above and below a plane, once without a value
    lon, lat = np.repeat(rng.uniform([[0.0], [0.0]], [[4.0], [4.0]], (2, 900)), 2, 1)
    plane = 0.5 + 0.1 * lon - 0.2 * lat
    level = plane + 0.02 * np.tile([1.0, -1.0], 900)
    passes = xr.Dataset(
        {"mdt": ("points", np.append(level, np.nan))},
        {
            "lon": ("points", np.append(lon, 2.0)),
            "lat": ("points", np.append(lat, 2.0)),
        },
    )
    axis = np.array([1.0, 2.0, 3.0, 9.0])
    found = gridded_topography(passes, axis, axis[:3])

    assert found.dims == ("lat", "lon")
    inside = found.isel(lon=slice(3))
    expected = 0.5 + 0.1 * inside["lon"] - 0.2 * inside["lat"]
    np.testing.assert_allclose(inside, expected.transpose("lat", "lon"), atol=2e-3)
    # beyond the points it is that of the nearest, and not missing
    assert np.isfinite(found.isel(lon=3)).all()


def test_a_smaller_box_over_the_date_line_holds_the_same_passes(tmp_path):
    rng = np.random.default_rng(0)
    time = np.datetime64("2020-01-01", "ns") + np.arange(500) * np.timedelta64(1, "h")
    xr.Dataset(
        {
            "sla": ("time", rng.normal(size=500)),
            "mdt": ("time", np.zeros(500)),
            "longitude": ("time", rng.uniform(170.0, 200.0, 500)),
            "latitude": ("time", rng.uniform(0.0, 20.0, 500)),
        },
        {"time": time},
    ).to_netcdf(tmp_path / "one.nc")

    def read(lon, lat, days):
        box = {"lon": lon, "lat": lat}
        return read_passes(tmp_path / "one.nc", {"sla": 1}, box=box, days=days)

    whole = read([165.0, 205.0], [-5.0, 25.0], ["2020-01-01", "2020-01-31"])
    days = ["2020-01-05", "2020-01-10"]
    for lon in ([175.0, 185.0], [-185.0, -175.0]):
        box = {"lon": lon, "lat": [5.0, 15.0]}
        cut = cut_passes(whole, box, days)
        assert 5 < cut.sizes["points"] < 100
        assert lon[0] <= float(cut["lon"].min()) <= float(cut["lon"].max()) <= lon[1]
        # both sides of the date line
        middle = np.mean(lon)
        assert float(cut["lon"].min()) < middle < float(cut["lon"].max())
        xr.testing.assert_allclose(cut, read(lon, box["lat"], days))


@pytest.mark.parametrize("turn", [0.0, -360.0])
def test_a_track_is_cut_to_the_box_in_any_turn(turn):
    # on the west edge, inside, east of the box, and north of it
    longitude = np.array([278.0, 300.0, 322.5, 300.0]) + turn
    track = xr.Dataset(
        {"sla_unfiltered": ("time", [1.0, 2.0, 3.0, 4.0])},
        {
            "time": np.arange(4).astype("datetime64[s]").astype("M8[ns]"),
            "longitude": ("time", longitude),
            "latitude": ("time", [18.0, 40.0, 40.0, 62.5]),
        },
    )
    kept = track_in_box(track, {"lon": [278.0, 322.0], "lat": [18.0, 62.0]})
    assert kept["sla_unfiltered"].values.tolist() == [1.0, 2.0]
    assert kept["longitude"].values.tolist() == longitude[:2].tolist()


def test_published_maps_are_cut_and_named_as_the_scores_read_them():
    # longitudes from -180, as DUACS has them: the box is across the turn at 0
    longitude, latitude = np.array([-90.0, -1.0, 1.0, 90.0]), np.array([10.0, 20.0])
    anomaly = longitude + latitude[:, None]
    maps = xr.Dataset(
        {
            "sla": (("latitude", "longitude"), anomaly),
            "adt": (("latitude", "longitude"), anomaly + 1000.0),
            "err_sla": (("latitude", "longitude"), anomaly),
        },
        {"latitude": latitude, "longitude": longitude},
    )
    level = published_level(maps, {"lon": [350.0, 370.0], "lat": [15.0, 25.0]})
    assert set(level) == {"ssh", "sla"}
    assert level["lon"].values.tolist() == [359.0, 361.0]
    assert level["sla"].values.tolist() == [[19.0, 21.0]]
    assert level["ssh"].values.tolist() == [[1019.0, 1021.0]]
    assert level["ssh"].dtype == np.float32
