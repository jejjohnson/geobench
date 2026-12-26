"""The maps of two halves of a sea and of the sea beside it become one map."""

import sys
from pathlib import Path

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("xrops.ocn")
pytest.importorskip("jax")


@pytest.fixture
def seas(monkeypatch):
    scripts = Path(__file__).resolve().parents[2] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    import join_seas

    yield join_seas
    for name in ("join_seas", "map_altimeters"):
        sys.modules.pop(name, None)


def _maps(lon: np.ndarray, lat: np.ndarray, value: float) -> xr.Dataset:
    days = np.array(["2017-01-01"], "M8[ns]")
    level = np.full((1, lat.size, lon.size), value)
    coords = {"time": days, "lat": lat, "lon": lon}
    return xr.Dataset({"sla": (("time", "lat", "lon"), level)}, coords)


def test_two_halves_go_from_one_to_the_other_in_a_straight_line(seas) -> None:
    lat = np.arange(30.0, 34.0)
    cells = xr.Dataset(coords={"lat": lat, "lon": np.arange(0.0, 9.0)})
    west = {
        "box": {"lon": [0.0, 6.0], "lat": [30.0, 40.0]},
        "fade": [[2.0, 1.0], [6.0, 0.0]],
    }
    east = {
        "box": {"lon": [2.0, 7.0], "lat": [30.0, 40.0]},
        "without": [{"lon": [7.0, 9.0], "lat": [33.0, 40.0]}],
        "fade": [[2.0, 0.0], [6.0, 1.0]],
    }
    first = _maps(np.arange(0.0, 7.0), lat, 1.0)
    # a cell of land takes the value of the sea beside it
    first["sla"][0, 1, 0] = np.nan
    joined = seas.join_maps(
        [
            (first, seas.weight_of(west, cells)),
            (_maps(np.arange(2.0, 9.0), lat, 3.0), seas.weight_of(east, cells)),
        ]
    )["sla"].isel(time=0)

    expected = [1.0, 1.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.0]
    np.testing.assert_allclose(joined[1, :8], expected)
    # the corner that is another sea's, and what is outside every box
    assert np.isnan(joined.sel(lat=33.0, lon=7.0))
    assert np.isnan(joined.sel(lon=8.0)).all()
