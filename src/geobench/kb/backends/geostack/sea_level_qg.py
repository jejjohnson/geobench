"""Quasi-geostrophic flow on a box of real sea level, with maps at its edges.

sesmax's `SeaLevelQG` lives on a flat box in metres and seconds. This module puts it on
a box in degrees, with daily maps of the sea level at its edges, and moves maps between
the two.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from jaxtyping import Bool, Float

from geobench.kb.backends.geostack.altimeter_maps import Plane


if TYPE_CHECKING:
    from jax import Array
    from sesmax_core.forcing import InterpolatedForcing
    from sesmax_ocean.qg import SeaLevelQG

#: Seconds in a day.
DAY = 86400.0


@dataclasses.dataclass(frozen=True)
class FlatGrid:
    """The nodes of `SeaLevelQG` on a box in degrees.

    Attributes:
        plane: The days and kilometres of the box.
        y: The nodes north of the middle of the box [km], the ghost node last.
        x: The nodes east of it [km].
    """

    plane: Plane
    y: Float[np.ndarray, " y"]
    x: Float[np.ndarray, " x"]

    @property
    def lat(self) -> Float[np.ndarray, " y"]:
        """The latitude of the nodes."""
        return self.plane.lat + self.y / self._degree()[0]

    @property
    def lon(self) -> Float[np.ndarray, " x"]:
        """The longitude of the nodes."""
        return self.plane.lon + self.x / self._degree()[1]

    def _degree(self) -> Float[np.ndarray, " 2"]:
        # a degree north and one east [km]
        one = np.array([1.0])
        return self.plane.places(self.plane.lon + one, self.plane.lat + one)[0]

    def onto(self, maps: xr.DataArray) -> Float[np.ndarray, "time y x"]:
        """Maps on the nodes, by cubic splines; a node outside takes the edge.

        A straight line between the cells would leave a kink in the sea level at each,
        and the flow and its vorticity are derivatives of it.
        """
        from scipy.interpolate import RectBivariateSpline

        maps = maps.transpose("time", "lat", "lon")
        north, east = maps["lat"].values, maps["lon"].values
        lat = np.clip(self.lat, north[0], north[-1])
        lon = np.clip(self.lon, east[0], east[-1])
        days = maps.values.astype(float)
        return np.stack(
            [RectBivariateSpline(north, east, each)(lat, lon) for each in days]
        )

    def land(self, land: xr.DataArray) -> Bool[np.ndarray, "y x"]:
        """Which nodes are land, each by its nearest cell of a map of it."""
        return land_at(land, self.lat, self.lon)

    def nodes_of(self, places: Float[np.ndarray, "n 2"]) -> Float[np.ndarray, "n 2"]:
        """The fractional row and column of some places (y, x) [km]."""
        corner = np.array([self.y[0], self.x[0]])
        step = np.array([self.y[1] - self.y[0], self.x[1] - self.x[0]])
        return (places - corner) / step


def land_at(
    land: xr.DataArray, lat: Float[np.ndarray, " y"], lon: Float[np.ndarray, " x"]
) -> Bool[np.ndarray, "y x"]:
    """Which places of a grid are land, each by the nearest cell of a map.

    Args:
        land: True on land, on increasing `lat` and `lon`. It holds for places outside
            it too, as at its edge.
        lat: The latitudes of the grid.
        lon: The longitudes of the grid.

    Returns:
        True on land.
    """
    near = land.sel(lat=lat, lon=lon, method="nearest")
    return near.transpose("lat", "lon").values.astype(bool)


def at_sea(maps: xr.DataArray, land: xr.DataArray) -> xr.DataArray:
    """Maps on `lat` and `lon`, without a value where the nearest cell is land."""
    on_land = land_at(land, maps["lat"].values, maps["lon"].values)
    return maps.where(~xr.DataArray(on_land, dims=("lat", "lon")))


def flat_grid(
    box: Mapping[str, Sequence[float]], start: np.datetime64, spacing: float
) -> FlatGrid:
    """The nodes of a box, whose cells are as near to square as whole numbers allow.

    Args:
        box: The first and last `lon` and `lat` [degrees].
        start: The day from which the plane counts.
        spacing: The distance between nodes [km], about.

    Returns:
        The nodes, the first and the last but one on the edges of the box.
    """
    (west, east), (south, north) = box["lon"], box["lat"]
    plane = Plane(start, 0.5 * (west + east), 0.5 * (south + north))
    low, high = plane.places(np.array([west, east]), np.array([south, north]))
    cells = np.maximum(1, np.round((high - low) / spacing)).astype(int)
    steps = (high - low) / cells
    y, x = (
        first + step * np.arange(count + 2)
        for first, step, count in zip(low, steps, cells, strict=True)
    )
    return FlatGrid(plane, y, x)


def sea_level_qg(
    grid: FlatGrid,
    maps: Float[np.ndarray, "time y x"],
    *,
    wave_speed: float,
    beta: bool,
    substeps: int,
    days: Float[np.ndarray, " time"] | None = None,
    land: Bool[np.ndarray, "y x"] | None = None,
) -> SeaLevelQG:
    """QG on the nodes of a box, whose edges follow daily maps.

    Args:
        grid: The nodes.
        maps: The sea level with its mean topography [m] at the nodes, one per day.
        wave_speed: c, the speed of the first baroclinic long gravity wave [m/s].
        beta: Whether f varies with latitude, at its rate in the middle of the box.
        substeps: The steps in a block of the model.
        days: The times of the maps [days]; `None` counts them from zero.
        land: True at the nodes on land, where the sea level stays that of the maps.
            `None` is open water.

    Returns:
        The model, whose clock is in seconds.
    """
    import gridax
    import jax.numpy as jnp
    from geophysix.rotation import beta as coriolis_gradient, coriolis
    from sesmax_core.forcing import InterpolatedForcing
    from sesmax_ocean.qg import SeaLevelQG

    latitude = grid.plane.lat
    when = np.arange(len(maps)) if days is None else days
    metres = [1e3 * (axis[-2] - axis[0]) for axis in (grid.y, grid.x)]
    return SeaLevelQG.create(
        ny=grid.y.size - 2,
        nx=grid.x.size - 2,
        Ly=metres[0],
        Lx=metres[1],
        background=InterpolatedForcing.from_data(
            DAY * jnp.asarray(when, float), jnp.asarray(maps)
        ),
        coriolis_parameter=float(coriolis(latitude)),
        coriolis_gradient=float(coriolis_gradient(latitude)) if beta else 0.0,
        wave_speed=wave_speed,
        mask=None if land is None else gridax.Mask2D.from_mask(~land),
        substeps=substeps,
    )


def following_flux(
    model: SeaLevelQG, count: int, step: float, follow: float
) -> InterpolatedForcing:
    """A share a of the flux that would keep QG on the maps at its edges.

        F_k = a (η_b,k+1 − QG(η_b,k)) / Δt

    Args:
        model: QG without a flux, whose `background` is η_b.
        count: The blocks of the window.
        step: Δt, the length of a block [s].
        follow: a, from 0 (QG is free) to 1 (it carries only what differs from η_b).

    Returns:
        The flux [m/s], one map for each block.
    """
    import jax
    import jax.numpy as jnp
    from sesmax_core.forcing import InterpolatedForcing
    from sesmax_ocean.qg import SeaLevelQGState

    def missed(start: Array) -> Array:
        here, there = (model.background(t, model.grid) for t in (start, start + step))
        moved = model.step(SeaLevelQGState(sea_level=here), step, t0=start)
        return follow * (there - moved.sea_level) / step

    starts = step * jnp.arange(count, dtype=jnp.result_type(float))
    return InterpolatedForcing.from_data(starts, jax.lax.map(missed, starts))
