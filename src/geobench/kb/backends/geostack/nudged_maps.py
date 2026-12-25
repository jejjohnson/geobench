"""Daily maps of sea level by nudging quasi-geostrophic flow back and forth: BFN-QG.

After Le Guillou et al. (2021, https://doi.org/10.1175/JTECH-D-20-0104.1). One-layer QG
runs forth and back through a window of days, and is pulled towards the passes that it
meets. The first map of a window and its edges are those of an optimal interpolation.
sesmax has the model, the two kinds of pull and the runs forth and back. What the tuning
on real tracks added is around them: QG held part of the way to earlier maps, the mean
of the last runs forth and back, a second round, and an interpolation of what is left at
the passes.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from jaxtyping import Float

from geobench.kb.backends.geostack.altimeter_maps import (
    Operator,
    OptimalInterpolation,
    as_observations,
    centers,
)
from geobench.kb.backends.geostack.sea_level_qg import (
    DAY,
    FlatGrid,
    flat_grid,
    following_flux,
    sea_level_qg,
)
from geobench.worlds.observers.altimeters import average_passes


if TYPE_CHECKING:
    from jax import Array
    from sesmax_experiment.problem import PointObservations
    from sesmax_ocean.qg import SeaLevelQG

#: The blocks of QG in a day. The passes of a block pull at its end.
BLOCKS = 4


@dataclasses.dataclass(frozen=True)
class GainPull:
    """The pull of the published method, on the nodes under a pass.

    Attributes:
        gain: K, the share of the misfit that one pass takes away in one block.
        fade: The days before and after a pass over which its pull lasts.
    """

    gain: float
    fade: float


@dataclasses.dataclass(frozen=True)
class SpreadPull:
    """A pull by a small optimal interpolation of the misfit of a pass, once.

    Attributes:
        length: The width of the errors of QG [km], that of a Gaussian covariance.
        noise: The variance of the noise of a point over that of the errors of QG.
    """

    length: float
    noise: float


def held_to(model: SeaLevelQG, count: int, follow: float) -> SeaLevelQG:
    """QG with a share a of the flux that would keep it on the maps at its edges.

        η_{k+1} = QG(η_k) + a (η_b,k+1 − QG(η_b,k))

    Args:
        model: QG without a flux, whose `background` is η_b.
        count: The blocks of the window.
        follow: a, from 0 (QG is free) to 1 (it carries only what differs from η_b).

    Returns:
        The model with the flux.
    """
    import equinox as eqx

    flux = following_flux(model, count, DAY / BLOCKS, follow)
    return eqx.tree_at(lambda m: m.flux, model, flux, is_leaf=lambda leaf: leaf is None)


def nudge_window(
    model: SeaLevelQG,
    seen: PointObservations,
    grid: FlatGrid,
    pull: GainPull | SpreadPull,
    *,
    days: int,
    sweeps: int,
    both_ways: bool,
    most: int | None = None,
) -> Float[np.ndarray, "day y x"]:
    """The daily maps of one window, from its first map at the edges of the model.

    Args:
        model: QG, whose clock starts with the window.
        seen: The points, in days from the start and km on the plane of the grid, with
            the sea level that QG carries.
        grid: The nodes.
        pull: How a pass pulls.
        days: The days of the window.
        sweeps: The runs forth, with one back between two.
        both_ways: Whether a map is the mean of the last run forth and of one more run
            back from its end. The first knows the passes before a day better, and the
            second those after it.
        most: The most points in a block that a `SpreadPull` makes room for, so that
            windows share their compiled code. `None` is as many as there are.

    Returns:
        The maps [m], the first at the start.
    """
    import jax
    import jax.numpy as jnp
    import kernellib as kl
    from sesmax_experiment.mapping import (
        CovariancePull,
        back_and_forth,
        gridded_pulls,
        pass_pulls,
    )
    from sesmax_ocean.qg import SeaLevelQGState

    kind = seen.values.dtype
    blocks = np.arange(BLOCKS * days + 1) / BLOCKS
    nodes = (jnp.asarray(grid.y, kind), jnp.asarray(grid.x, kind))
    if isinstance(pull, GainPull):
        pulls = gridded_pulls(seen, nodes, blocks, gain=pull.gain, fade=pull.fade)
        pulled = model
    else:
        pulls = pass_pulls(seen, blocks)
        # 32 bits can round a time over the end of a block, and so fill one past `most`
        more = max(0, (most or 0) - pulls.held.shape[1])
        pulls = jax.tree.map(
            lambda leaf: jnp.pad(
                leaf, [(0, 0), (0, more)] + [(0, 0)] * (leaf.ndim - 2)
            ),
            pulls,
        )
        kernel = kl.RBF(lengthscale=jnp.asarray(pull.length, seen.values.dtype))
        noise = jnp.asarray(pull.noise, kind)
        pulled = CovariancePull(model, nodes, kernel, noise)
    step = DAY / BLOCKS
    start = SeaLevelQGState(sea_level=model.background(0.0, model.grid))
    path = back_and_forth(pulled, start, pulls, dt=step, sweeps=sweeps).sea_level
    if both_ways:
        path = 0.5 * (path + _run_back(pulled, path[-1], pulls, step))
    return np.asarray(path[::BLOCKS])


def _run_back(model: Any, end: Array, pulls: Any, step: float) -> Array:
    """The maps of a run back from the end of a window, under the same pull.

    `back_and_forth` ends on a run forth and does not return the maps of a run back.
    """
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    from sesmax_ocean.qg import SeaLevelQGState

    @eqx.filter_jit
    def run(model: Any, end: Array, pulls: Any) -> Array:
        fields = jax.tree.leaves(pulls)

        def back(state: Any, block: Array) -> tuple[Any, Array]:
            moved = model.step_back(state, step, t0=block * step)
            state = model.nudged(moved, *(field[block - 1] for field in fields))
            return state, state.sea_level

        blocks = jnp.arange(1, len(fields[0]))
        start = SeaLevelQGState(sea_level=end)
        _, path = jax.lax.scan(back, start, blocks, reverse=True)
        return jnp.concatenate([path, end[None]])

    return run(model, end, pulls)


def blended(
    maps: Float[np.ndarray, "day y x"], window: int, every: int, maps_of: Any
) -> Float[np.ndarray, "day y x"]:
    """Daily maps from windows that overlap, each worth least at its ends.

    A map k days from the nearer end of its window has the weight k + 1. More than two
    windows may share a day, which sesmax's `blend_windows` does not allow.

    Args:
        maps: The maps that the windows start from.
        window: The days of a window, which holds one map more.
        every: The days from the start of a window to that of the next. The last window
            ends on the last map, and may start sooner after the one before.
        maps_of: From the first day of a window to its maps.

    Returns:
        The maps.

    Raises:
        ValueError: If there are fewer days than a window holds, or a day in no window.
    """
    from geoops.patch_ops import TriangularWindow
    from geopatcher import SpatialPatcher, spatial
    from geopatcher.fields import XarrayField
    from geopatcher.run import parallel_map

    days, *shape = maps.shape
    if not 0 < every <= window + 1 <= days:
        raise ValueError(
            f"windows of {window} days, one every {every}, do not cover {days} maps"
        )
    last = days - window - 1
    firsts = sorted({*range(0, last, every), last})
    patcher = SpatialPatcher(
        geometry=spatial.geometry.Rectangular(size=(window + 1, *shape)),
        sampler=spatial.sampler.Explicit(
            [{"day": first, "y": 0, "x": 0} for first in firsts]
        ),
        window=TriangularWindow(width=(window + 2) // 2),
        aggregation=spatial.aggregation.OverlapAdd(),
    )
    each = {
        name: np.arange(n)
        for name, n in zip(("day", "y", "x"), maps.shape, strict=True)
    }
    field = XarrayField(xr.DataArray(maps, each, tuple(each)))
    patches = parallel_map(
        patcher, field, lambda part: maps_of(int(part["day"][0])), n_workers=1
    )
    return np.asarray(patcher.merge(patches, field.domain))


class NudgedQG(Operator):
    """Passes of altimeters in, daily maps of the sea level anomaly out, by BFN-QG.

    Args:
        around: The optimal interpolation that gives the edges and the first guess, on a
            box wider than the maps and over days before and after them.
        topography: The mean topography on that box [m].
        pull: The settings of `GainPull` or of `SpreadPull`.
        average: How many neighbouring points of a pass make one, for `around` and for
            the pull.
        window: The days of a window.
        every: The days from one window to the next.
        sweeps: The runs forth in a window, with one back between two.
        both_ways: Whether a map is the mean of a run forth and one back.
        follow: How much of the way QG is held to the maps of `around`, and in every
            further round to the maps of the round before. One number for each round.
        left: The scales of what the maps miss at the passes, which an optimal
            interpolation adds at the end. Empty adds nothing.
        noise: The standard deviation of the error of a point in it [m].
        reach: How far in time from its map a point may be in it [days].
        wave_speed: c [m/s].
        beta: Whether f varies with latitude.
        spacing: The distance between the nodes of QG [km].
        substeps: The steps of QG in six hours.
        days: The first and the last day to map.
        lon: The first and the last longitude of the maps, and their step [degrees].
        lat: The same for the latitude.
        land: Where there is land, True on a `(lat, lon)` map, for QG. `None` is open
            water. The maps have values there too, which mean nothing.
    """

    def __init__(
        self,
        *,
        around: OptimalInterpolation,
        topography: xr.DataArray,
        pull: Mapping[str, float],
        average: Mapping[str, int],
        window: int,
        every: int,
        sweeps: int,
        follow: Sequence[float],
        wave_speed: float,
        beta: bool,
        spacing: float,
        substeps: int,
        days: Sequence[str],
        lon: Sequence[float],
        lat: Sequence[float],
        land: xr.DataArray | None = None,
        both_ways: bool = False,
        left: Sequence[Mapping[str, float]] = (),
        noise: float = 0.0,
        reach: float = 0.0,
    ) -> None:
        self.around, self.topography, self.land = around, topography, land
        self.pull = GainPull(**pull) if "gain" in pull else SpreadPull(**pull)
        self.average = dict(average)
        self.window, self.every = window, every
        self.sweeps, self.both_ways = sweeps, both_ways
        self.follow = tuple(follow)
        self.physics = {"wave_speed": wave_speed, "beta": beta, "substeps": substeps}
        self.spacing = spacing
        self.left, self.noise, self.reach = [dict(e) for e in left], noise, reach
        self.days, self.lon, self.lat = tuple(days), tuple(lon), tuple(lat)

    def _apply(self, passes: xr.Dataset) -> xr.DataArray:
        guess = self.around(average_passes(passes, self.average["around"]))
        guess = guess.transpose("time", "lat", "lon")
        box = {name: guess[name].values[[0, -1]].tolist() for name in ("lon", "lat")}
        dates = guess["time"].values
        grid = flat_grid(box, dates[0], self.spacing)
        # QG carries the sea level with its mean, so the points need it too
        mean = self.topography
        maps = grid.onto(guess + mean.interp(lat=guess["lat"], lon=guess["lon"]))
        seen = average_passes(passes, self.average["pull"])
        level = seen["level"] + mean.interp({k: seen[k] for k in ("lat", "lon")})
        since = grid.plane.days(seen["time"].values)
        held = np.isfinite(level.values) & (since >= 0.0) & (since < len(dates))
        seen = seen.assign(level=level).isel(points=held)

        for follow in self.follow:
            maps = self._round(grid, maps, seen, follow)
        path = xr.DataArray(
            maps,
            {"time": dates, "lat": grid.lat, "lon": grid.lon},
            ("time", "lat", "lon"),
        )

        lon, lat = centers(self.lon), centers(self.lat)
        cells = path.sel(time=slice(*self.days)).interp(lat=lat, lon=lon)
        cells = cells - mean.interp(lat=lat, lon=lon)
        if self.left:
            cells = cells + self._left_at(path, seen)
        return cells.rename("sla").assign_attrs(units="m")

    def _round(
        self,
        grid: FlatGrid,
        maps: Float[np.ndarray, "day y x"],
        seen: xr.Dataset,
        follow: float,
    ) -> Float[np.ndarray, "day y x"]:
        """All the windows of the period, around some maps."""
        import equinox as eqx
        import jax
        import jax.numpy as jnp

        # every window has room for as many points as the fullest one
        when, width = grid.plane.days(seen["time"].values), self.window
        fade = self.pull.fade if isinstance(self.pull, GainPull) else 0.5 / BLOCKS
        near = [
            np.flatnonzero((when >= first - fade) & (when <= first + width + fade))
            for first in range(len(maps) - width)
        ]
        room = max(1, *(rows.size for rows in near))
        most = int(np.bincount(np.round(BLOCKS * when).astype(int)).max())
        holding = eqx.filter_jit(held_to)
        land = None if self.land is None else grid.land(self.land)

        def maps_of(first: int) -> Float[np.ndarray, "day y x"]:
            rows = near[first]
            padded = seen.isel(points=np.pad(rows, (0, room - rows.size)))
            start = grid.plane.start + np.timedelta64(first, "D")
            plane = dataclasses.replace(grid.plane, start=start)
            points = as_observations(padded, plane, 1.0)
            # the rows that fill the room are copies of a point, and do not count
            points = dataclasses.replace(points, valid=jnp.arange(room) < rows.size)
            model = sea_level_qg(
                grid,
                maps[first : first + width + 1].astype("f4"),
                land=land,
                **self.physics,
            )
            if follow:
                model = holding(model, BLOCKS * width, follow)
            return nudge_window(
                model,
                points,
                grid,
                self.pull,
                days=width,
                sweeps=self.sweeps,
                both_ways=self.both_ways,
                most=most,
            )

        # QG in 32 bits: the maps are the same to well under a millimetre
        with jax.enable_x64(False):
            return blended(maps, width, self.every, maps_of)

    def _left_at(self, path: xr.DataArray, seen: xr.Dataset) -> xr.DataArray:
        """What the maps miss at the passes, interpolated to the cells."""
        missed = seen["level"] - path.interp(
            {name: seen[name] for name in ("time", "lat", "lon")}
        )
        misfit = seen.assign(level=missed).isel(points=np.isfinite(missed.values))
        interpolate = OptimalInterpolation(
            scales=self.left,
            noise=self.noise,
            reach=self.reach,
            days=self.days,
            lon=self.lon,
            lat=self.lat,
        )
        return interpolate(misfit)

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by, but for the topography and the land."""
        kept = {
            name: value
            for name, value in vars(self).items()
            if name not in ("around", "topography", "land", "pull")
        }
        return {
            **kept,
            "around": self.around.get_config(),
            "pull": dataclasses.asdict(self.pull),
            "blocks": BLOCKS,
        }
