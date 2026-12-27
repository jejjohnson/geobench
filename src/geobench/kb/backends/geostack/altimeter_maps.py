"""Daily maps of sea level from the passes of altimeters, by optimal interpolation.

The covariance is a sum of scales, each a Gaussian in time and space that may drift, and
its size may vary with place. sesmax does the solve and the fit, kernellib the kernels.
Points and maps are in days and kilometres around the middle of the box.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from jaxtyping import Float

from geobench.worlds.observers.station import flat_map


try:
    from pipekit_ops import Operator
except ImportError:
    # the default environment reads this module for the index of names, and runs none
    Operator = object


if TYPE_CHECKING:
    import kernellib as kl
    from jax import Array
    from jax.tree_util import Partial
    from sesmax_experiment.mapping import CovarianceFit
    from sesmax_experiment.problem import PointObservations


#: The columns of a scale: its standard deviation [m], time [days] and lengths [km].
SCALE = ("std", "days", "north", "east")


@dataclasses.dataclass(frozen=True)
class Plane:
    """Days and kilometres (t, y, x) around the middle of a box.

    `flat_map` from (lat₀, lon₀): lengths east are right at lat₀, and 7 % off at 5° from
    it at 38° N. A `curved` plane is for a wider box: distances from its middle are
    right, and those between other places are 0.5 % off within 1,200 km of it. A map of
    sizes is read there from cells of `cell_km`.
    """

    start: np.datetime64
    lon: float
    lat: float
    curved: bool = False
    cell_km: float | None = None

    def places(
        self, lon: Float[np.ndarray, " n"], lat: Float[np.ndarray, " n"]
    ) -> Float[np.ndarray, "n 2"]:
        """The (y, x) of some places [km]."""
        if self.curved:
            return _equidistant(lon - self.lon, lat, self.lat)
        return flat_map(lat - self.lat, lon - self.lon, self.lat)[:, ::-1]

    def days(self, time: np.ndarray) -> Float[np.ndarray, "*n"]:
        """The days since the start."""
        return (time - self.start) / np.timedelta64(1, "D")


def _equidistant(
    east: Float[np.ndarray, " n"], lat: Float[np.ndarray, " n"], middle: float
) -> Float[np.ndarray, "n 2"]:
    """(y, x) = R c (sin θ, cos θ), with the angle c to the middle and its direction θ.

    It is the azimuthal equidistant projection of the sphere [km].
    """
    turn, up, up0 = np.radians(east), np.radians(lat), np.radians(middle)
    x = np.cos(up) * np.sin(turn)
    y = np.cos(up0) * np.sin(up) - np.sin(up0) * np.cos(up) * np.cos(turn)
    z = np.sin(up0) * np.sin(up) + np.cos(up0) * np.cos(up) * np.cos(turn)
    far = np.hypot(x, y)
    # c / sin c, one in the middle
    stretch = np.divide(np.arctan2(far, z), far, out=np.ones_like(far), where=far > 0)
    return 6371.0 * stretch[:, None] * np.column_stack([y, x])


def amplitude_map(field: xr.DataArray, plane: Plane) -> Partial:
    """a(s): a map read between its cells, held at its edge outside.

    Args:
        field: The map, on evenly spaced `lat` and `lon`, without missing cells.
        plane: The coordinates of the points it is read at.

    Returns:
        A function of a point (t, y, x), and a pytree that holds the map.

    Raises:
        ValueError: If the plane is curved and has no `cell_km`.
    """
    import jax.numpy as jnp
    from jax.scipy.ndimage import map_coordinates
    from jax.tree_util import Partial

    def read(
        values: Float[Array, "y x"],
        origin: Float[Array, " 2"],
        step: Float[Array, " 2"],
        point: Float[Array, " 3"],
    ) -> Float[Array, ""]:
        cell = (point[1:] - origin) / step
        return map_coordinates(values, list(cell), order=1, mode="nearest")

    field = field.transpose("lat", "lon")
    if plane.curved:
        if plane.cell_km is None:
            raise ValueError("a map on a curved plane needs the size of its cells")
        # evenly spaced cells of a plane of its own
        field = _on_plane(field, plane, plane.cell_km)
        corners = np.column_stack([field["y"].values[:2], field["x"].values[:2]])
    else:
        corners = plane.places(field["lon"].values[:2], field["lat"].values[:2])
    values = jnp.asarray(field.values, float)
    return Partial(
        read, values, jnp.asarray(corners[0]), jnp.asarray(corners[1] - corners[0])
    )


def _on_plane(field: xr.DataArray, plane: Plane, step: float) -> xr.DataArray:
    from scipy.interpolate import griddata

    lat, lon = (field[name].values for name in ("lat", "lon"))
    east, north = np.meshgrid(lon, lat)
    places = plane.places(east.ravel(), north.ravel())
    y, x = (
        np.arange(low, high + step, step)
        for low, high in zip(places.min(axis=0), places.max(axis=0), strict=True)
    )
    at = tuple(np.meshgrid(y, x, indexing="ij"))
    linear, nearest = (
        griddata(places, field.values.ravel(), at, kind)
        for kind in ("linear", "nearest")
    )
    values = np.where(np.isfinite(linear), linear, nearest)
    return xr.DataArray(values, {"y": y, "x": x}, ("y", "x"))


def sea_level_covariance(
    scales: Float[Array, "scale 4"],
    drift: Float[Array, "scale 2"] | None = None,
    amplitude: Partial | None = None,
) -> kl.AbstractKernel:
    """The covariance of sea level as a sum of drifting Gaussians.

        k(s, s′) = a(s) a(s′) ∑ᵢ σᵢ² exp(−½ [(Δt/τᵢ)² + ∑_d ((Δd − vᵢ_d Δt)/ℓᵢ_d)²])

    Args:
        scales: σ [m, or 1 with an amplitude], τ [days], ℓ_y and ℓ_x [km] of each scale.
        drift: v, north and east [km/day] of each scale; `None` is no drift.
        amplitude: a(s) [m]; `None` is one everywhere.

    Returns:
        The kernel, on points (t, y, x) in days and km.
    """
    import jax.numpy as jnp
    import kernellib as kl

    total = None
    for index, (std, days, north, east) in enumerate(scales):
        variance = std**2
        if drift is None:
            each = kl.RBF(lengthscale=jnp.stack([days, north, east]), variance=variance)
        else:
            shape = kl.RBF(lengthscale=jnp.stack([north, east]), variance=variance)
            # Advected reads the time from the last column
            moving = kl.Advected(shape, velocity=drift[index]).select((1, 2, 0))
            each = moving * kl.RBF(lengthscale=days).select((0,))
        total = each if total is None else total + each
    if total is None:
        raise ValueError("sea_level_covariance: give at least one scale")
    return total if amplitude is None else kl.Modulated(total, amplitude=amplitude)


def scale_table(scales: Sequence[Mapping[str, float]]) -> Float[Array, "scale 4"]:
    """The rows of `sea_level_covariance` from a list of settings."""
    import jax.numpy as jnp

    return jnp.array([[float(each[name]) for name in SCALE] for each in scales])


def wave_covariance(waves: Mapping[str, Any], plane: Plane) -> kl.AbstractKernel:
    """The covariance of the long waves along the equator, on points (t, y, x).

    Args:
        waves: `speed` of the first baroclinic wave [m/s], and `std` [m], `length` [km]
            and `lifetime` [days] with a value for the Kelvin wave and each Rossby wave
            after it.
        plane: The coordinates of the points, which say where the equator is.
    """
    from sesmax_param import equatorial_wave_covariance

    return equatorial_wave_covariance(
        wave_speed=waves["speed"] * 86.4,  # km/day
        equator=float(plane.places(np.array([plane.lon]), np.zeros(1))[0, 0]),
        std=waves["std"],
        length=waves["length"],
        lifetime=waves["lifetime"],
    )


@dataclasses.dataclass(frozen=True)
class Blend:
    """Two covariances, for quiet water and for strong currents, that share the ocean.

    The share of the strong one rises from 0 to 1 with the variance of the sea level.

    Args:
        variance: That of the anomaly over the years, on `(lat, lon)` [m²].
        start: Where the share begins to rise [m²].
        end: From where on it is one [m²].
        quiet: `scales`, and `drift` if they have one, of the first.
        strong: The same of the second.
    """

    variance: xr.DataArray
    start: float
    end: float
    quiet: Mapping[str, Any]
    strong: Mapping[str, Any]

    def share(self) -> xr.DataArray:
        """sin²(π r/2) of the strong covariance, r = ln(v/start) / ln(end/start)."""
        rise = np.log(self.variance / self.start) / np.log(self.end / self.start)
        return np.sin(0.5 * np.pi * rise.clip(0.0, 1.0)) ** 2

    def kernel(self, plane: Plane) -> kl.AbstractKernel:
        """`blended_covariance` of the two."""
        import jax.numpy as jnp
        from jax.tree_util import Partial
        from sesmax_param import blended_covariance

        def both(share: Partial, point: Array) -> Array:
            strong = share(point)
            return jnp.stack([1.0 - strong, strong])

        kernels = {
            name: sea_level_covariance(
                scale_table(part["scales"]),
                None if part.get("drift") is None else jnp.array(part["drift"], float),
            )
            for name, part in (("quiet", self.quiet), ("strong", self.strong))
        }
        share = amplitude_map(self.share(), plane)
        return blended_covariance(kernels, Partial(both, share))


def as_observations(passes: xr.Dataset, plane: Plane, std: float) -> PointObservations:
    """The points of altimeters, in days and km."""
    import jax.numpy as jnp
    from sesmax_experiment.problem import PointObservations

    return PointObservations(
        values=jnp.asarray(passes["level"].values),
        std=std,
        coords=jnp.asarray(plane.places(passes["lon"].values, passes["lat"].values)),
        times=jnp.asarray(plane.days(passes["time"].values)),
        valid=jnp.ones(passes.sizes["points"], dtype=bool),
        observable="ssh",
    )


def centers(axis: Sequence[float]) -> Float[np.ndarray, " cell"]:
    """The centres of the cells along an axis, from its first, last and step."""
    first, last, step = axis
    return np.linspace(first, last, round((last - first) / step) + 1)


@functools.cache
def _rows_kernel() -> type:
    import equinox as eqx
    import jax
    import kernellib as kl

    class ByRows(kl.AbstractKernel):
        kernel: kl.AbstractKernel
        rows: int = eqx.field(static=True)

        def __call__(self, X1: Array, X2: Array) -> Array:
            return jax.lax.map(
                lambda one: self.kernel(one[None], X2)[0], X1, batch_size=self.rows
            )

        @property
        def is_stationary(self) -> bool:
            return self.kernel.is_stationary

        @property
        def is_psd(self) -> bool:
            return self.kernel.is_psd

    return ByRows


def by_rows(kernel: kl.AbstractKernel, rows: int = 1024) -> kl.AbstractKernel:
    """The same kernel, computed some rows at a time.

    A sum of many terms holds an N × M matrix for each while it is computed, 20 GB for
    six wave packets and 10,000 points. This holds one, and the terms of `rows` rows.
    """
    return _rows_kernel()(kernel, rows)


class OptimalInterpolation(Operator):
    """Passes of altimeters in, daily maps of the sea level anomaly out.

    Args:
        scales: The scales of the covariance, each with `std` [m, or 1 with an
            amplitude], `days`, `north` and `east` [km].
        noise: The standard deviation of the error of a point [m, or 1 with scales of
            a relative size].
        reach: How far in time from its map a point may be [days].
        days: The first and the last day to map.
        lon: The first and the last longitude of the grid, and its step [degrees].
        lat: The same for the latitude.
        drift: The drift of each scale, north and east [km/day].
        amplitude: a(s) on `(lat, lon)` [m].
        group: How many days in a row share one solve, with the points within `reach`
            of any of them.
        part: Which scales the maps show, by their place in `scales`. The solve has them
            all, so a part is what the points say of it beside the rest. `None` is all.
        land: True on land, on `(lat, lon)`. Its cells have no value and take no time.
        waves: Long waves along the equator to add, as in `wave_covariance`.
        blend: Two covariances that share the ocean, instead of `scales`. It goes with
            no `scales`, `drift`, `amplitude` or `waves` beside it.
        curved: Whether distances are those of a `curved` plane, for a wide box.
        cell_km: The cells of a curved plane that an amplitude or a blend is read from.
    """

    def __init__(
        self,
        *,
        scales: Sequence[Mapping[str, float]],
        noise: float,
        reach: float,
        days: Sequence[str],
        lon: Sequence[float],
        lat: Sequence[float],
        drift: Sequence[Sequence[float]] | None = None,
        amplitude: xr.DataArray | None = None,
        group: int = 1,
        part: Sequence[int] | None = None,
        land: xr.DataArray | None = None,
        waves: Mapping[str, Any] | None = None,
        blend: Blend | None = None,
        curved: bool = False,
        cell_km: float | None = None,
    ) -> None:
        self.scales = [dict(each) for each in scales]
        self.noise, self.reach = noise, reach
        self.days, self.lon, self.lat = tuple(days), tuple(lon), tuple(lat)
        self.drift = drift
        self.amplitude = amplitude
        self.group, self.part, self.land = group, part, land
        self.waves, self.blend = waves, blend
        self.curved, self.cell_km = curved, cell_km
        beside = (drift, amplitude, waves)
        if blend is not None and (scales or any(one is not None for one in beside)):
            raise ValueError("a blend holds its scales and drifts: give none beside it")

    def plane(self) -> Plane:
        """The coordinates of the solve, around the middle of the grid."""
        start = np.datetime64(self.days[0], "ns")
        lon, lat = (0.5 * (axis[0] + axis[1]) for axis in (self.lon, self.lat))
        return Plane(start, lon, lat, self.curved, self.cell_km)

    def kernel(self) -> kl.AbstractKernel:
        """The covariance."""
        import jax.numpy as jnp

        if self.blend is not None:
            return self.blend.kernel(self.plane())
        level = self.amplitude
        total = sea_level_covariance(
            scale_table(self.scales),
            None if self.drift is None else jnp.asarray(self.drift, float),
            None if level is None else amplitude_map(level, self.plane()),
        )
        if self.waves is None:
            return total
        return total + wave_covariance(self.waves, self.plane())

    def part_kernel(self) -> kl.AbstractKernel:
        """The covariance of the scales in `part`."""
        if self.drift is not None or self.amplitude is not None:
            raise ValueError("a part has no drift and no amplitude")
        return sea_level_covariance(
            scale_table([self.scales[index] for index in self.part or ()])
        )

    def _apply(self, passes: xr.Dataset) -> xr.DataArray:
        from geobench.kb.backends.geostack.sea_level_qg import land_at

        plane = self.plane()
        lon, lat = centers(self.lon), centers(self.lat)
        first, last = (np.datetime64(day, "D") for day in self.days)
        dates = np.arange(first, last + 1).astype("datetime64[ns]")
        east, north = np.meshgrid(lon, lat)
        sea = np.ones(east.shape, dtype=bool)
        if self.land is not None:
            sea = ~land_at(self.land, lat, lon)
        seen, times = as_observations(passes, plane, self.noise), plane.days(dates)
        maps = np.full((len(dates), *sea.shape), np.nan)
        if self.is_product:
            # the places of a column share x and those of a row share y
            y, x = (
                plane.places(np.full_like(lat, self.lon[0]), lat)[:, 0],
                plane.places(lon, np.full_like(lon, self.lat[0]))[:, 1],
            )
            found = self._on_axes(seen, y, x, times)
            maps[:, sea] = found[:, sea]
        else:
            places = plane.places(east[sea], north[sea])
            maps[:, sea] = self._at_places(seen, places, times)
        return xr.DataArray(
            maps,
            {"time": dates, "lat": lat, "lon": lon},
            ("time", "lat", "lon"),
            name="sla",
            attrs={"units": "m"},
        )

    @property
    def is_product(self) -> bool:
        """Whether each scale is a product of Gaussians in t, y and x."""
        others = (self.drift, self.amplitude, self.waves, self.blend)
        return not self.curved and all(each is None for each in others)

    def _on_axes(
        self,
        seen: PointObservations,
        y: Float[np.ndarray, " y"],
        x: Float[np.ndarray, " x"],
        times: Float[np.ndarray, " day"],
    ) -> Float[np.ndarray, "day y x"]:
        """The maps of some days on a grid, which sesmax reads an axis at a time."""
        import jax.numpy as jnp
        from functax.geometry import Axis, RectilinearGrid
        from sesmax_experiment.mapping import optimal_interpolation

        kernel = self.kernel()
        maps = optimal_interpolation(
            seen,
            by_rows(kernel),
            RectilinearGrid((Axis(jnp.asarray(y)), Axis(jnp.asarray(x)))),
            times,
            reach=self.reach,
            group=self.group,
            target_kernel=kernel if self.part is None else self.part_kernel(),
        )
        return np.asarray(maps).reshape(-1, y.size, x.size)

    def _at_places(
        self,
        seen: PointObservations,
        places: Float[np.ndarray, "cell 2"],
        times: Float[np.ndarray, " day"],
    ) -> Float[np.ndarray, "day cell"]:
        """The maps of some days at some places."""
        from sesmax_experiment.mapping import optimal_interpolation

        return optimal_interpolation(
            seen,
            by_rows(self.kernel()),
            places,
            times,
            reach=self.reach,
            group=self.group,
            target_kernel=None if self.part is None else by_rows(self.part_kernel()),
        )

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by, the amplitude by its values."""
        level, land, blend = self.amplitude, self.land, self.blend
        more = {}
        # only where they are used, so that the maps of before keep their names
        if self.waves is not None:
            more["waves"] = dict(self.waves)
        if blend is not None:
            more["blend"] = dataclasses.asdict(blend) | {
                "variance": blend.variance.values.tolist()
            }
        if self.curved:
            more["curved"], more["cell_km"] = True, self.cell_km
        return {
            "scales": self.scales,
            "noise": self.noise,
            "reach": self.reach,
            "days": self.days,
            "lon": self.lon,
            "lat": self.lat,
            "drift": self.drift,
            "group": self.group,
            "part": self.part,
            "amplitude": None if level is None else level.values.tolist(),
            "land": None if land is None else land.values.tolist(),
            **more,
        }


def fit_scales(
    windows: Sequence[xr.Dataset],
    plane: Plane,
    *,
    scales: Sequence[Mapping[str, float]],
    noise: float,
    spread: float | Sequence[float],
    drift: Sequence[Sequence[float]] | None = None,
    drift_spread: float = 5.0,
    amplitude: Partial | None = None,
    waves: Mapping[str, Any] | None = None,
    wave_spread: float = 0.7,
    max_steps: int,
) -> tuple[list[dict[str, float]], list[list[float]] | None, float, CovarianceFit]:
    """The scales, drifts and noise under which the passes of some windows are likely.

    It maximises the evidence of the windows plus a prior, in which the logarithm of
    each scale is normal around its start, and each drift around its own.

    Args:
        windows: The passes of each window.
        plane: The coordinates.
        scales: The scales to start from.
        noise: The standard deviation of the error to start from.
        spread: The standard deviation of the prior of a logarithm, one for all scales
            or one for each.
        drift: The drifts to start from [km/day]; `None` fits none.
        drift_spread: The standard deviation of the prior of a drift [km/day].
        amplitude: a(s), which is not fitted.
        waves: Long waves along the equator to start from, as in `wave_covariance`.
        wave_spread: As `spread`, of each of their settings.
        max_steps: The most steps of the minimiser.

    Returns:
        The scales, the drifts, the noise, and sesmax's record of the fit, whose
        `scales["log_waves"]` are the logarithms of the settings of the waves.
    """
    import jax
    import jax.numpy as jnp
    from sesmax_experiment.mapping import fit_covariance

    start = {"log_scales": jnp.log(scale_table(scales))}
    widths = np.broadcast_to(spread, len(scales))[:, None]
    if drift is not None:
        start["drift"] = jnp.asarray(drift, float)
    if waves is not None:
        start["log_waves"] = {
            name: jnp.log(jnp.asarray(value, float)) for name, value in waves.items()
        }

    def kernel_of(unknowns: dict[str, Array]) -> kl.AbstractKernel:
        moved = unknowns.get("drift")
        total = sea_level_covariance(jnp.exp(unknowns["log_scales"]), moved, amplitude)
        if waves is None:
            return total
        return total + wave_covariance(
            jax.tree.map(jnp.exp, unknowns["log_waves"]), plane
        )

    def log_prior(unknowns: dict[str, Array]) -> Float[Array, ""]:
        away = jax.tree.map(jnp.subtract, unknowns, start)
        total = -0.5 * jnp.sum((away["log_scales"] / widths) ** 2)
        if drift is not None:
            total = total - 0.5 * jnp.sum((away["drift"] / drift_spread) ** 2)
        if waves is not None:
            each = jax.tree.leaves(away["log_waves"])
            total = total - 0.5 * sum(jnp.sum((one / wave_spread) ** 2) for one in each)
        return total

    fit = fit_covariance(
        kernel_of,
        start,
        [as_observations(each, plane, noise) for each in windows],
        log_prior=log_prior,
        max_steps=max_steps,
    )
    rows = np.exp(np.asarray(fit.scales["log_scales"]))
    fitted = [dict(zip(SCALE, map(float, row), strict=True)) for row in rows]
    moved = None if drift is None else np.asarray(fit.scales["drift"]).tolist()
    return fitted, moved, noise * float(fit.noise), fit
