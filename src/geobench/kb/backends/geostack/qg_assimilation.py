"""Daily maps of sea level by a reduced-order 4D-Var around quasi-geostrophic flow.

This is 4DVarQG, after Le Guillou et al. (2025, https://doi.org/10.1029/2024MS004689).
One-layer QG carries the sea level through a window of days, and the unknowns are what
QG gets wrong: a flux of sea level, and a correction of the first map, both sums of wave
packets. The edges and the first guess are the maps of an optimal interpolation. sesmax
has the model, the packets and the problem, argminax the solver, and geopatcher cuts and
blends the windows. A fit may begin on a coarser grid, where a step of the solver is
cheaper, since the amplitudes of the packets mean the same on both.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from jaxtyping import Bool, Float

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
    sea_level_qg,
)


if TYPE_CHECKING:
    from jax import Array
    from sesmax_core.domain import Domain
    from sesmax_experiment.problem import Problem

#: The wavelength up to which the packets of `PacketPrior` grow [km].
LARGEST = 300.0


@dataclasses.dataclass(frozen=True)
class PacketPrior:
    """How large the corrections of QG may be, by wavelength λ.

    Attributes:
        km: The wavelengths [km].
        flux: σ of an amplitude of the flux at 300 km and longer [m]. An amplitude is
            the sea level that a packet adds over its life.
        days: The lifetime of the flux at 300 km. It goes as λ^½.
        start: σ of an amplitude of the first map at 300 km and longer [m]. Zero keeps
            the first map.
        slope: Below 300 km both σ go as λ to this power.
    """

    km: Sequence[float]
    flux: float
    days: float
    start: float
    slope: float

    def share(self, wavelength: float) -> float:
        """The σ of a wavelength [m] over that at 300 km."""
        return min(wavelength / (1e3 * LARGEST), 1.0) ** self.slope

    def lifetime(self, wavelength: float) -> float:
        """The lifetime of a wavelength [m], in seconds."""
        return DAY * self.days * (wavelength / (1e3 * LARGEST)) ** 0.5


@functools.cache
def _start_map_type() -> type:
    """The class of the first map as an unknown.

    It is made once: JAX compiles again for a class that it has not seen, so one made in
    every window would cost each of them its own compilation.
    """
    import einx
    import equinox as eqx
    import jax
    import jax.numpy as jnp

    class StartMap(eqx.Module):
        packets: jax.Array
        first: jax.Array

        def decode(self, white: jax.Array, t: float | None = None) -> jax.Array:
            added = einx.dot("node packet, packet -> node", self.packets, white)
            return self.first + added.reshape(self.first.shape)

        def penalty(self, white: jax.Array) -> jax.Array:
            return 0.5 * jnp.sum(jnp.square(white))

        def init_control(self, *, key: jax.Array | None = None) -> jax.Array:
            return jnp.zeros(self.packets.shape[1], self.packets.dtype)

    return StartMap


def _start_map(
    prior: PacketPrior,
    domain: Domain,
    first: Array,
    lattice: Callable[[float], Float[np.ndarray, "location 2"]],
) -> Any:
    """The first map as an unknown: η₀ = η_b(0) + Φ (σ ⊙ w), with w ~ N(0, I)."""
    import jax.numpy as jnp
    from sesmax_param import spatial_from_wave_packets

    parts = []
    for km in prior.km:
        wavelength = 1e3 * km
        basis = spatial_from_wave_packets(
            domain,
            # the spacing of the packets of the flux, half the width of one
            lattice(1.75 * wavelength),
            wavelength=wavelength,
            directions=9,
            std=prior.start * prior.share(wavelength),
        )
        parts.append(basis.Phi * basis.std)
    return _start_map_type()(jnp.concatenate(parts, axis=1), first)


def window_problem(
    grid: FlatGrid,
    maps: Float[np.ndarray, "day y x"],
    passes: xr.Dataset,
    prior: PacketPrior,
    *,
    noise: float,
    follow: float,
    wave_speed: float,
    beta: bool,
    substeps: int,
    blocks: int = 4,
    land: Bool[np.ndarray, "y x"] | None = None,
    deep_current: Sequence[float] | None = None,
    packets_of: Problem | None = None,
) -> Problem:
    """The 4D-Var of one window.

        η_{k+1} = QG(η_k) + Δt (F_k + a F_k^b),   F_k^b = (η_b,k+1 − QG(η_b,k)) / Δt

    F is the flux that the fit looks for, and F^b is the one that would keep QG on the
    maps η_b. A share a = 0 leaves QG free between its edges. With a = 1 it follows the
    maps, and carries only what differs from them.

    Args:
        grid: The nodes, whose plane starts at the first map.
        maps: η_b, the sea level with its mean topography [m], one per day.
        passes: The passes with `level` the sea level with its mean topography [m].
            Those outside the window, or before the first state it saves, do not count.
        prior: The sizes of the corrections.
        noise: The standard deviation of the error of a point [m].
        follow: a, the share of F^b.
        wave_speed: c [m/s].
        beta: Whether f varies with latitude.
        substeps: The steps of the model in a block.
        blocks: The blocks of a day. The flux changes from one to the next.
        land: True at the nodes on land; `None` is open water.
        deep_current: A current that carries the eddies, as in `sea_level_qg`.
        packets_of: The problem of the same box on another grid whose packets this one
            takes, so that the unknowns of one fit the other. `None` lays its own.

    Returns:
        The problem, whose clock is in seconds.
    """
    import equinox as eqx
    import jax.numpy as jnp
    from sesmax_experiment.problem import Problem, TimeWindow
    from sesmax_ocean.qg import SeaLevelQGState, following_flux
    from sesmax_param import SumForcing, packet_centers, priors, wave_packet_forcing

    count = blocks * (len(maps) - 1)
    step = DAY / blocks
    model = sea_level_qg(
        grid,
        maps,
        wave_speed=wave_speed,
        beta=beta,
        substeps=substeps,
        land=land,
        deep_current=deep_current,
    )
    # the ghost nodes make the domain of a coarser grid wider, by which it could hold a
    # row of packets more
    laid_on = model.domain if packets_of is None else packets_of.model.domain
    lattice = functools.partial(packet_centers, laid_on)
    packets = wave_packet_forcing(
        model.domain,
        wavelengths=[1e3 * km for km in prior.km],
        duration=count * step,
        lifetime=lambda wavelength, _: prior.lifetime(wavelength),
        std=lambda wavelength, _: prior.flux * prior.share(wavelength),
        centers=lattice,
    )
    forcings = packets.forcings
    if follow:
        held = following_flux(model, n_blocks=count, dt=step, share=follow)
        forcings = (*forcings, held)
    model = eqx.tree_at(
        lambda tree: tree.flux,
        model,
        SumForcing(forcings),
        is_leaf=lambda leaf: leaf is None,
    )

    seen = as_observations(passes, grid.plane, noise)
    corner = jnp.array([grid.y[0], grid.x[0]])
    seen = dataclasses.replace(
        seen,
        coords=1e3 * (seen.coords - corner),
        times=DAY * seen.times,
        valid=(DAY * seen.times >= step) & (DAY * seen.times <= count * step),
    )
    first = jnp.asarray(maps[0])
    unknowns = priors(model)
    if prior.start:
        unknowns["state.sea_level"] = _start_map(prior, model.domain, first, lattice)
    return Problem(
        model=model,
        state=SeaLevelQGState(sea_level=first),
        window=TimeWindow(dt=step, n_steps=count),
        observations=seen,
        unknowns=unknowns,
    )


def _levels(problem: Problem, white: Array) -> tuple[Array, Array]:
    """The sea level at the start of a window, and at the end of each block."""
    _, start = problem.apply(white)
    return start.sea_level, problem.run(white).sea_level


def fit_window(
    problem: Problem, *, steps: int, cg_steps: int, start: Array | None = None
) -> Float[Array, " unknown"]:
    """The unknowns of a window at the end of a Gauss-Newton descent.

    Args:
        problem: The 4D-Var.
        steps: The Gauss-Newton steps, each of which runs QG around the last maps.
        cg_steps: The most steps of conjugate gradients in each.
        start: The unknowns to begin from, such as those of the same window on another
            grid; `None` is zero, QG without corrections.

    Returns:
        The unknowns w, each N(0, 1) under the prior.
    """
    import jax.numpy as jnp
    from argminax.solve import GaussNewtonCG

    solver = GaussNewtonCG(
        rtol=1e-3, atol=1e-3, max_cg_steps=cg_steps, cg_rtol=1e-3, cg_atol=1e-3
    )
    first = jnp.zeros(problem.size) if start is None else start
    return _least_squares()(problem, solver, first, steps)


@functools.cache
def _least_squares() -> Callable[..., Array]:
    # `LeastSquares` of sesmax begins only from zero, and returns the last point whose
    # cost it saw. That is one look more, with conjugate gradients that nobody uses.
    # One function for all windows, so that those of one size share their code
    import equinox as eqx
    import optimistix as optx

    @eqx.filter_jit
    def solve(problem: Problem, solver: Any, first: Array, steps: int) -> Array:
        solution = optx.least_squares(
            lambda white, _: problem.residual(white),
            solver,
            first,
            max_steps=steps,
            throw=False,
        )
        # where the last step led
        return solution.state.y_eval

    return solve


def solve_window(
    problem: Problem,
    *,
    steps: int,
    cg_steps: int,
    blocks: int = 4,
    start: Array | None = None,
) -> Float[np.ndarray, "day y x"]:
    """The daily maps of a window at the end of `fit_window`.

    Args:
        problem: The 4D-Var.
        steps: The Gauss-Newton steps.
        cg_steps: The most steps of conjugate gradients in each.
        blocks: The blocks of a day.
        start: The unknowns to begin from; `None` is zero.

    Returns:
        The maps, the first at the start of the window.
    """
    import equinox as eqx

    white = fit_window(problem, steps=steps, cg_steps=cg_steps, start=start)
    level, path = (np.asarray(each) for each in eqx.filter_jit(_levels)(problem, white))
    return np.concatenate([level[None], path[blocks - 1 :: blocks]])


@dataclasses.dataclass(frozen=True)
class _CoarseFit:
    """The fit of a window on a coarser grid, for the unknowns to begin from."""

    grid: FlatGrid
    physics: Mapping[str, Any]
    descent: Mapping[str, int]


@dataclasses.dataclass(frozen=True)
class _Window:
    """What geopatcher calls on the maps of one window: the fit, on the same nodes."""

    grid: FlatGrid
    passes: xr.Dataset
    prior: PacketPrior
    physics: Mapping[str, Any]
    descent: Mapping[str, int]
    double: bool
    #: the points that each window has room for. Windows of one size share their code,
    #: which takes about a minute to compile
    room: int
    coarse: _CoarseFit | None = None

    def __call__(self, maps: xr.DataArray) -> Float[np.ndarray, "day y x"]:
        import jax

        start = maps["time"].values[0]
        plane = dataclasses.replace(self.grid.plane, start=start)
        grid = dataclasses.replace(self.grid, plane=plane)
        days = plane.days(self.passes["time"].values)
        near = np.flatnonzero((days >= 0.0) & (days <= maps.sizes["time"] - 1))
        # a point before the window fills the rest of the room, and does not count
        passes = self.passes.isel(points=np.pad(near, (0, self.room - near.size)))
        time = passes["time"].values.copy()
        time[near.size :] = start - np.timedelta64(1, "D")
        kind = np.float64 if self.double else np.float32
        # the setting belongs to a thread, and each window has its own
        with jax.enable_x64(self.double):
            passes = passes.assign_coords(time=("points", time))
            problem = window_problem(
                grid, maps.values.astype(kind), passes, self.prior, **self.physics
            )
            if self.coarse is None:
                return solve_window(problem, **self.descent)

            # η = QG(w) on both grids, so the answer on the coarse one is a start here
            smaller = window_problem(
                dataclasses.replace(self.coarse.grid, plane=plane),
                self.coarse.grid.onto(maps).astype(kind),
                passes,
                self.prior,
                packets_of=problem,
                **self.coarse.physics,
            )
            begin = fit_window(smaller, **self.coarse.descent)
            return solve_window(problem, start=begin, **self.descent)


def covered_days(
    days: Sequence[str], *, window: int, overlap: int, pad: int
) -> tuple[str, str]:
    """The days that whole windows cover around the days to map.

    Args:
        days: The first and the last day to map.
        window: The days of a window, which holds one map more.
        overlap: The maps that two windows share.
        pad: The least days before the first map and after the last, since a window is
            worst at its ends.

    Returns:
        The first and the last day.

    Examples:
        Three windows of 15 days, 11 days apart, cover January and four days around it:

        >>> covered_days(("2017-01-01", "2017-01-31"), window=15, overlap=5, pad=3)
        ('2016-12-29', '2017-02-04')
    """
    if not 0 <= overlap <= window:
        raise ValueError(f"the overlap must be 0 to {window} maps, not {overlap}")
    first, last = (np.datetime64(day, "D") for day in days)
    least = int((last - first) / np.timedelta64(1, "D")) + 1 + 2 * pad
    step = window + 1 - overlap
    more = -(-max(0, least - window - 1) // step)
    spare = window + 1 + more * step - least
    before = np.timedelta64(pad + spare // 2, "D")
    after = np.timedelta64(pad + spare - spare // 2, "D")
    return str(first - before), str(last + after)


class ReducedOrderQG(Operator):
    """Passes of altimeters in, daily maps of the sea level anomaly out, by 4DVarQG.

    Args:
        around: The optimal interpolation that gives the edges and the first guess, on
            a box wider than the maps and over `covered_days`.
        topography: The mean topography on that box [m].
        prior: The settings of `PacketPrior`.
        noise: The standard deviation of the error of a point [m].
        follow: How much of the way QG is held to the maps of `around`, 0 to 1.
        wave_speed: c [m/s].
        beta: Whether f varies with latitude.
        spacing: The distance between the nodes of the model [km].
        substeps: The steps of the model in six hours.
        window: The days of a window.
        overlap: The maps that two windows share.
        steps: The Gauss-Newton steps.
        cg_steps: The steps of conjugate gradients in each.
        coarse: A fit on a coarser grid from which the one above begins, as its
            `spacing`, `substeps`, `steps` and `cg_steps`. `None` begins from QG
            without corrections, and needs about nine times the steps.
        workers: How many windows run at once. Each takes 3 to 4 GB in the box of the
            Gulf Stream.
        land: Where there is land, True on a `(lat, lon)` map, for QG. `None` is open
            water. The maps have values there too, which mean nothing.
        deep_current: A current that carries the eddies, as in `sea_level_qg`.
        double: Whether to compute in 64 bits.
        days: The first and the last day to map.
        lon: The first and the last longitude of the maps, and their step [degrees].
        lat: The same for the latitude.
    """

    def __init__(
        self,
        *,
        around: OptimalInterpolation,
        topography: xr.DataArray,
        prior: Mapping[str, Any],
        noise: float,
        follow: float,
        wave_speed: float,
        beta: bool,
        spacing: float,
        substeps: int,
        window: int,
        overlap: int,
        steps: int,
        cg_steps: int,
        days: Sequence[str],
        lon: Sequence[float],
        lat: Sequence[float],
        land: xr.DataArray | None = None,
        deep_current: Sequence[float] | None = None,
        coarse: Mapping[str, Any] | None = None,
        workers: int = 1,
        double: bool = False,
    ) -> None:
        self.around, self.topography, self.land = around, topography, land
        self.prior = PacketPrior(**prior)
        self.physics = {
            "noise": noise,
            "follow": follow,
            "wave_speed": wave_speed,
            "beta": beta,
            "substeps": substeps,
            "deep_current": deep_current,
        }
        self.descent = {"steps": steps, "cg_steps": cg_steps}
        self.coarse = None if coarse is None else dict(coarse)
        self.spacing, self.window, self.overlap = spacing, window, overlap
        self.workers, self.double = workers, double
        self.days, self.lon, self.lat = tuple(days), tuple(lon), tuple(lat)

    def _apply(self, passes: xr.Dataset) -> xr.DataArray:
        from geoops.patch_ops import TriangularWindow
        from geopatcher import SpatialPatcher, spatial
        from geopatcher.fields import XarrayField
        from geopatcher.run import parallel_map

        guess = self.around(passes).transpose("time", "lat", "lon")
        box = {name: guess[name].values[[0, -1]].tolist() for name in ("lon", "lat")}
        grid = flat_grid(box, guess["time"].values[0], self.spacing)
        level = guess + self.topography.interp(lat=guess["lat"], lon=guess["lon"])
        maps = xr.DataArray(
            grid.onto(level),
            {"time": guess["time"].values, "lat": grid.lat, "lon": grid.lon},
            ("time", "lat", "lon"),
        )
        # the model carries the sea level with its mean, so the points need it too
        places = {name: passes[name] for name in ("lat", "lon")}
        absolute = passes.assign(level=passes["level"] + self.topography.interp(places))
        absolute = absolute.isel(points=np.isfinite(absolute["level"].values))

        # --- cut the days into windows, fit each, and blend them ---
        length = self.window + 1
        shape = (length, *maps.shape[1:])
        patcher = SpatialPatcher(
            geometry=spatial.geometry.Rectangular(size=shape),
            sampler=spatial.sampler.RegularStride(
                step=(length - self.overlap, *shape[1:]), check_full_scan=True
            ),
            # a slope over the maps that two windows share. In space it changes nothing:
            # each window is the whole box, with the same weights
            window=TriangularWindow(width=self.overlap + 1),
            aggregation=spatial.aggregation.OverlapAdd(),
        )
        field = XarrayField(maps)
        land = None if self.land is None else grid.land(self.land)
        physics = {**self.physics, "land": land}
        since = grid.plane.days(absolute["time"].values)
        firsts = np.arange(0, maps.sizes["time"] - self.window, length - self.overlap)
        room = max(
            np.count_nonzero((since >= first) & (since <= first + self.window))
            for first in firsts
        )
        fit = _Window(
            grid,
            absolute,
            self.prior,
            physics,
            self.descent,
            self.double,
            room,
            self._coarse_fit(box, grid),
        )
        patches = parallel_map(patcher, field, fit, n_workers=self.workers)
        merged = maps.copy(data=np.asarray(patcher.merge(patches, field.domain)))

        lon, lat = centers(self.lon), centers(self.lat)
        cells = merged.sel(time=slice(*self.days)).interp(lat=lat, lon=lon)
        return cells - self.topography.interp(lat=lat, lon=lon)

    def _coarse_fit(
        self, box: Mapping[str, Sequence[float]], fine: FlatGrid
    ) -> _CoarseFit | None:
        if self.coarse is None:
            return None
        grid = flat_grid(box, fine.plane.start, self.coarse["spacing"])
        land = None if self.land is None else grid.land(self.land)
        physics = {
            **self.physics,
            "substeps": self.coarse["substeps"],
            "land": land,
        }
        descent = {name: self.coarse[name] for name in ("steps", "cg_steps")}
        return _CoarseFit(grid, physics, descent)

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by, but for the topography and the land."""
        # a run without a coarse fit keeps the name it had before there was one
        coarse = {} if self.coarse is None else {"coarse": self.coarse}
        return {
            **coarse,
            "around": self.around.get_config(),
            "prior": dataclasses.asdict(self.prior),
            "descent": self.descent,
            **self.physics,
            **{
                name: getattr(self, name)
                for name in ("spacing", "window", "overlap", "double")
            },
            **{name: getattr(self, name) for name in ("days", "lon", "lat")},
        }
