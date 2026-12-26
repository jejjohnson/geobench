"""A wide sea mapped in squares, against a method whose maps are known."""

import numpy as np
import pytest
import xarray as xr


pytest.importorskip("geopatcher")
pytest.importorskip("geoops")

from geobench.kb.backends.geostack.altimeter_maps import centers
from geobench.kb.backends.geostack.square_maps import InSquares, square_starts


class _Plane:
    """Maps that are the longitude plus twice the latitude, plus the points it saw."""

    def __init__(self, grid, wide, seen) -> None:
        self.grid, self.wide, self.seen = grid, wide, seen

    def __call__(self, passes: xr.Dataset) -> xr.DataArray:
        self.seen.append((self.grid, self.wide, passes["lon"].values))
        lon, lat = centers(self.grid["lon"]), centers(self.grid["lat"])
        days = np.array(["2017-01-01", "2017-01-02"], "M8[ns]")
        level = np.broadcast_to(lon + 2.0 * lat[:, None], (2, lat.size, lon.size))
        axes = {"time": days, "lat": lat, "lon": lon}
        return xr.DataArray(level, axes, tuple(axes))


def _in_squares(seen: list, land: xr.DataArray | None = None) -> InSquares:
    return InSquares(
        method_of=lambda grid, wide: _Plane(grid, wide, seen),
        days=("2017-01-01", "2017-01-02"),
        lon=(0.0, 20.0, 0.5),
        lat=(30.0, 36.0, 0.5),
        wide={"lon": (-0.5, 22.0, 1.0), "lat": (30.0, 36.0, 1.0)},
        size=8.0,
        overlap=2.0,
        rim=1.0,
        reach=2.0,
        land=land,
    )


def _passes() -> xr.Dataset:
    lon = np.arange(0.0, 21.0)
    level = {"level": ("points", np.zeros(lon.size))}
    places = {"lon": ("points", lon), "lat": ("points", np.full(lon.size, 33.0))}
    return xr.Dataset(level, places)


def test_patches_that_agree_give_the_maps_of_the_whole() -> None:
    seen: list = []
    maps = _in_squares(seen)(_passes())
    whole = 2.0 * maps["lat"] + maps["lon"]
    xr.testing.assert_allclose(maps, whole.expand_dims(time=maps["time"]))
    assert maps.sizes == {"time": 2, "lat": 13, "lon": 41}


def test_a_patch_sees_the_box_and_the_passes_around_it() -> None:
    seen: list = []
    _in_squares(seen)(_passes())
    boxes = [(grid["lon"][:2], wide["lon"][:2]) for grid, wide, _ in seen]
    # every box ends where the largest one does
    assert boxes[0] == ([0.0, 7.5], [-0.5, 8.5])
    assert boxes[-1] == ([12.5, 20.0], [11.5, 21.0])
    np.testing.assert_array_equal(seen[-1][2], np.arange(10.0, 21.0))


def test_a_patch_of_land_is_not_mapped() -> None:
    lon, lat = np.arange(0.0, 20.1, 0.5), np.arange(30.0, 36.1, 0.5)
    land = xr.DataArray(
        np.broadcast_to(lon < 9.0, (lat.size, lon.size)),
        {"lat": lat, "lon": lon},
        ("lat", "lon"),
    )
    seen: list = []
    maps = _in_squares(seen, land)(_passes())
    assert len(seen) == 3
    assert np.isnan(maps.sel(lon=slice(0.0, 3.5))).all()
    assert np.isfinite(maps.sel(lon=slice(9.0, 20.0))).all()


def test_neighbours_share_at_least_the_overlap() -> None:
    starts = square_starts(241, 90, 15)
    assert starts[0] == 0
    assert starts[-1] == 241 - 90
    assert max(np.diff(starts)) <= 75
    with pytest.raises(ValueError, match="cannot share"):
        square_starts(100, 10, 10)
