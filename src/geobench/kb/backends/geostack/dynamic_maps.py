"""Daily maps of sea level that quasi-geostrophic flow carries to the passes: DYMOST.

`DynamicInterpolation` is the dynamic interpolation of Ubelmann et al. (2015,
https://doi.org/10.1175/JTECH-D-14-00152.1): one fit per day, in which QG, run both ways
from the map, says what the map implies for the passes of the days around.
`FlowSmoother` is the variant that the tuning on real tracks kept: one fit for a whole
period, in which what QG gets wrong lasts for days and is carried by the flow as well.

Both write a map as x = L + Φ w: L holds the edges and Φ sines that vanish on them. QG
enters by its derivative around the maps of an optimal interpolation, in blocks of six
hours that every fit of a period shares, where
`sesmax_experiment.mapping.dynamic_interpolation` runs QG once per sine and per map.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import xarray as xr
from jaxtyping import Float, Int
from scipy.interpolate import make_interp_spline
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import map_coordinates

from geobench.kb.backends.geostack.altimeter_maps import Operator
from geobench.kb.backends.geostack.sea_level_qg import (
    DAY,
    FlatGrid,
    flat_grid,
    sea_level_qg,
)


if TYPE_CHECKING:
    from jax import Array
    from sesmax_ocean.qg import SeaLevelQG

#: The blocks in a day, and the steps of QG in a block.
BLOCKS, STEPS = 4, 6
#: How far the edges reach into the box [km].
RIM = 80.0


@dataclasses.dataclass(frozen=True)
class Sines:
    """Sines that vanish on the edges of a box, as amplitudes of a map.

    Attributes:
        grid: The nodes.
        north: The half waves of each sine across the box, south to north.
        east: The same from west to east.
    """

    grid: FlatGrid
    north: Float[np.ndarray, " mode"]
    east: Float[np.ndarray, " mode"]

    @property
    def lengths(self) -> tuple[float, float]:
        """The height and the width of the box [km], without the ghost nodes."""
        y, x = self.grid.y, self.grid.x
        return float(y[-2] - y[0]), float(x[-2] - x[0])

    @property
    def waves(self) -> tuple[Float[np.ndarray, " mode"], Float[np.ndarray, " mode"]]:
        """The wavenumbers k_y and k_x of each sine [rad/km]."""
        height, width = self.lengths
        return np.pi * self.north / height, np.pi * self.east / width

    def at(self, places: Float[np.ndarray, "n 2"]) -> Float[np.ndarray, "n mode"]:
        """The sines at some places (y, x) [km]."""
        k_y, k_x = self.waves
        y = np.outer(places[:, 0] - self.grid.y[0], k_y)
        x = np.outer(places[:, 1] - self.grid.x[0], k_x)
        return np.sin(y) * np.sin(x)

    def on_nodes(self) -> Float[np.ndarray, "node mode"]:
        """Φ, the sines on the nodes, row by row."""
        y, x = np.meshgrid(self.grid.y, self.grid.x, indexing="ij")
        return self.at(np.column_stack([y.ravel(), x.ravel()]))

    def dual(self) -> Float[np.ndarray, "node mode"]:
        """Φ⁺ᵀ, which reads the amplitudes of maps that vanish on the edges.

        The sines are orthogonal on the nodes, without the ghosts.
        """
        inside = np.zeros((self.grid.y.size, self.grid.x.size))
        inside[:-1, :-1] = 1.0
        phi = self.on_nodes()
        held = phi * inside.ravel()[:, None]
        return held / np.sum(held * phi, axis=0)

    def variance(
        self, *, std: float, north: float, east: float
    ) -> Float[np.ndarray, " mode"]:
        """The variance of each amplitude [m²] for a Gaussian covariance in place.

        It is the spectrum of σ² exp(−½ [(y/ℓ_y)² + (x/ℓ_x)²]) at the waves of the sine,

            4/(L_y L_x) · 2π ℓ_y ℓ_x σ² exp(−½ [(ℓ_y k_y)² + (ℓ_x k_x)²]).
        """
        import jax.numpy as jnp
        import kernellib as kl

        height, width = self.lengths
        kernel = kl.RBF(lengthscale=jnp.array([north, east]), variance=std**2)
        spectrum = kernel.spectral_density(jnp.column_stack(self.waves))
        return 4.0 / (height * width) * np.asarray(spectrum)


def sines(grid: FlatGrid, shortest: float) -> Sines:
    """The sines of a box whose wavelength is at least `shortest` [km]."""
    height, width = (float(axis[-2] - axis[0]) for axis in (grid.y, grid.x))
    most = [np.arange(1, int(2 * size / shortest) + 1) for size in (height, width)]
    north, east = (each.ravel() for each in np.meshgrid(*most, indexing="ij"))
    wavelength = 2.0 / np.hypot(north / height, east / width)
    held = wavelength >= shortest
    return Sines(grid, north[held].astype(float), east[held].astype(float))


def edges_only(
    grid: FlatGrid, maps: Float[np.ndarray, "time y x"]
) -> Float[np.ndarray, "time y x"]:
    """L: maps with the edges of others, that fade over 80 km inside the box.

    ∇²L − L/ℓ² = 0 inside, and L is the map on the edges.
    """
    import jax.numpy as jnp
    from spectraldiffx import solve_helmholtz_2d

    dy, dx = grid.y[1] - grid.y[0], grid.x[1] - grid.x[0]
    faded = maps.copy()
    for level, out in zip(maps, faded, strict=True):
        out[1:-2, 1:-2] = solve_helmholtz_2d(
            jnp.zeros(out[1:-2, 1:-2].shape),
            dx,
            dy,
            "dirichlet",
            "dirichlet",
            1.0 / RIM**2,
            bc_x_values=(level[1:-2, 0], level[1:-2, -2]),
            bc_y_values=(level[0, 1:-2], level[-2, 1:-2]),
        )
    return faded


def day_blocks(
    model: SeaLevelQG,
    modes: Sines,
    days: int,
    *,
    back: bool = False,
    without_land: SeaLevelQG | None = None,
    every: int = 1,
) -> Float[np.ndarray, "day mode mode"]:
    """How QG around the maps at its edges moves each sine in a block, for each day.

    The column j is what one block at noon makes of the sine j, on the sines. A call of
    the model first gives the nodes beside the edges the vorticity of the maps, which
    takes a part R of a sine away, once however many steps follow. The derivative of a
    step is therefore I + R + A, and that of a block R + (I + A)ⁿ for n steps.

    At a coast and on land the model gives back the sea level of the maps in the same
    way. The sines do not vanish there, so that would wipe them out near every coast,
    block after block. With land, R is therefore that of the edges alone: a sine stays
    where it is on land, and at a coast only the flow changes it.

    Args:
        model: QG with one step per call, whose maps are one a day from time zero.
        modes: The sines.
        days: The days, from map to map.
        back: Whether the blocks go back in time.
        without_land: The same model on open water, which a model with land needs.
        every: How many days in a row share the block of the day in their middle, where
            the flow changes slowly. The cost falls by as much.

    Returns:
        P, one per day, in 32 bits.
    """
    import jax
    import jax.numpy as jnp
    from sesmax_ocean.qg import SeaLevelQGState

    phi, dual = jnp.asarray(modes.on_nodes()), jnp.asarray(modes.dual())
    shape = model.grid.shape
    short = DAY / BLOCKS / STEPS
    if model.mask is not None and without_land is None:
        raise ValueError("a model with land needs the one without it too")

    def moved(model: SeaLevelQG, day: Array, length: Array) -> Array:
        """The derivative of one step of some length at noon, on the sines."""
        step = model.step_back if back else model.step
        noon = (day + 0.5) * DAY
        start = noon + length if back else noon

        def run(level: Array) -> Array:
            return step(SeaLevelQGState(sea_level=level), length, t0=start).sea_level

        _, push = jax.linearize(run, model.background(noon, model.grid))
        columns = jax.lax.map(
            lambda sine: dual.T @ push(sine.reshape(shape)).ravel(),
            phi.T,
            batch_size=32,
        )
        return columns.T

    def given_back(model: SeaLevelQG) -> Array:
        """R, which does not depend on the flow: what a step of no length leaves."""
        zero = jnp.asarray(0.0)
        return jax.jit(lambda: moved(model, zero, zero))() - still

    still = jnp.eye(phi.shape[1])
    beside_all = given_back(model)
    beside_edges = beside_all if model.mask is None else given_back(without_land)

    @jax.jit
    def of_a_day(day: Array) -> Array:
        flown = moved(model, day, jnp.asarray(short)) - beside_all
        return beside_edges + jnp.linalg.matrix_power(flown, STEPS)

    blocks = [
        np.asarray(of_a_day(jnp.asarray(float(middle))), np.float32)
        for middle in (
            min(first + (every - 1) // 2, days - 1) for first in range(0, days, every)
        )
    ]
    return np.stack([blocks[day // every] for day in range(days)])


class Passes(NamedTuple):
    """The points inside the box of a period.

    Attributes:
        days: The time [days from the first map].
        places: y and x [km].
        level: The sea level anomaly [m].
    """

    days: Float[np.ndarray, " point"]
    places: Float[np.ndarray, "point 2"]
    level: Float[np.ndarray, " point"]


def _points(passes: xr.Dataset, grid: FlatGrid, last: int) -> Passes:
    """The points between the first map and the last, inside the edges of the box."""
    days = grid.plane.days(passes["time"].values)
    places = grid.plane.places(passes["lon"].values, passes["lat"].values)
    inside = np.all(np.abs(places) < [grid.y[-2], grid.x[-2]], axis=1)
    held = inside & (days >= 0.0) & (days <= last)
    return Passes(days[held], places[held], passes["level"].values[held])


def _condition(
    covariance: Float[np.ndarray, "point point"],
    cross: Float[np.ndarray, "mode point"],
    residual: Float[np.ndarray, " point"],
    noise: float,
) -> Float[np.ndarray, " mode"]:
    """C (S + r² I)⁻¹ z."""
    seen = covariance + noise**2 * np.eye(len(residual))
    factor = cho_factor(seen, lower=True, overwrite_a=True)
    return cross @ cho_solve(factor, residual)


def _between_days(maps: Float[np.ndarray, "day ..."]) -> Float[np.ndarray, "time ..."]:
    """Daily values at the start of every block, on straight lines."""
    when = np.arange(BLOCKS * (len(maps) - 1) + 1) / BLOCKS
    return make_interp_spline(np.arange(len(maps)), maps, k=1)(when)


class _AroundMaps(Operator):
    """What the two fits share: the maps they start from, the sines and QG.

    Args:
        around: The operator whose maps give the edges and the flow, on a box wider than
            the maps and over days before and after them.
        topography: The mean topography on that box [m].
        wave_speed: c [m/s].
        beta: Whether f varies with latitude.
        spacing: The distance between the nodes of QG [km].
        shortest: The shortest wavelength of the sines [km].
        noise: The standard deviation of the error of a point [m].
        every: How many days share one derivative of QG, as in `day_blocks`.
        days: The first and the last day to map.
        lon: The first and the last longitude of the maps, and their step [degrees].
        lat: The same for the latitude.
        land: Where there is land, True on a `(lat, lon)` map, for QG. `None` is open
            water. The maps have values there too, which mean nothing.
    """

    def __init__(
        self,
        *,
        around: Any,
        topography: xr.DataArray,
        wave_speed: float,
        beta: bool,
        spacing: float,
        shortest: float,
        noise: float,
        days: Sequence[str],
        lon: Sequence[float],
        lat: Sequence[float],
        land: xr.DataArray | None = None,
        every: int = 1,
    ) -> None:
        self.around, self.topography, self.land = around, topography, land
        self.wave_speed, self.beta, self.every = wave_speed, beta, every
        self.spacing, self.shortest, self.noise = spacing, shortest, noise
        self.days, self.lon, self.lat = tuple(days), tuple(lon), tuple(lat)

    def _apply(self, passes: xr.Dataset) -> xr.DataArray:
        guess = self.around(passes).transpose("time", "lat", "lon")
        box = {name: guess[name].values[[0, -1]].tolist() for name in ("lon", "lat")}
        grid = flat_grid(box, guess["time"].values[0], self.spacing)
        modes = sines(grid, self.shortest)
        maps = grid.onto(guess)
        edges = edges_only(grid, maps)
        level = self.topography.interp(lat=guess["lat"], lon=guess["lon"])
        mean = grid.onto(level.expand_dims("time"))[0]
        first, last = (
            int((np.datetime64(day) - guess["time"].values[0]) / np.timedelta64(1, "D"))
            for day in self.days
        )
        seen = _points(passes, grid, len(maps) - 1)
        amplitudes = self._fit(modes, mean, maps, edges, seen, range(first, last + 1))

        # --- read the maps on the cells ---
        lon, lat = (
            np.linspace(first, last, round((last - first) / step) + 1)
            for first, last, step in (self.lon, self.lat)
        )
        east, north = np.meshgrid(lon, lat)
        cells = grid.plane.places(east.ravel(), north.ravel())
        nodes = grid.nodes_of(cells).T
        # x = L + Φ w
        found = amplitudes @ modes.at(cells).T
        found += [
            map_coordinates(each, nodes, order=1)
            for each in edges[first:][: len(found)]
        ]
        dates = guess["time"].values[first : last + 1]
        return xr.DataArray(
            found.reshape(len(dates), len(lat), len(lon)),
            {"time": dates, "lat": lat, "lon": lon},
            ("time", "lat", "lon"),
            name="sla",
            attrs={"units": "m"},
        )

    def _fit(
        self,
        modes: Sines,
        mean: Float[np.ndarray, "y x"],
        maps: Float[np.ndarray, "time y x"],
        edges: Float[np.ndarray, "time y x"],
        seen: Passes,
        wanted: range,
    ) -> Float[np.ndarray, "day mode"]:
        """The amplitudes w of the days to map."""
        raise NotImplementedError

    def _blocks(
        self, modes: Sines, level: Float[np.ndarray, "time y x"], *, back: bool = False
    ) -> Float[np.ndarray, "day mode mode"]:
        """`day_blocks` around some maps, from one to the next."""
        model = self._qg(modes.grid, level, 1)
        sea = None if self.land is None else self._qg(modes.grid, level, 1, land=False)
        return day_blocks(
            model,
            modes,
            len(level) - 1,
            back=back,
            without_land=sea,
            every=self.every,
        )

    def _qg(
        self,
        grid: FlatGrid,
        level: Float[np.ndarray, "time y x"],
        substeps: int,
        *,
        land: bool = True,
    ) -> SeaLevelQG:
        held = land and self.land is not None
        return sea_level_qg(
            grid,
            level,
            wave_speed=self.wave_speed,
            beta=self.beta,
            substeps=substeps,
            land=grid.land(self.land) if held else None,
        )

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by, but for the topography and the land."""
        kept = {
            k: v
            for k, v in vars(self).items()
            if k not in ("around", "topography", "land")
        }
        return {
            **kept,
            "around": self.around.get_config(),
            "rim": RIM,
            "blocks": BLOCKS,
            "steps": STEPS,
        }


def third_order(lag: Float[np.ndarray, "*n"]) -> Float[np.ndarray, "*n"]:
    """(1 + r + r²/6 − r³/6) e⁻ʳ, after Arhan and Colin de Verdière (1985)."""
    return (1.0 + lag + lag**2 / 6.0 - lag**3 / 6.0) * np.exp(-lag)


def third_order_variance(
    modes: Sines, *, std: float, length: float
) -> Float[np.ndarray, " mode"]:
    """The variance of each amplitude [m²] for `third_order` over a length [km].

    Its spectrum is the Hankel transform 2πℓ² ∫ f(r) J₀(kℓr) r dr.
    """
    from scipy.special import j0

    height, width = modes.lengths
    lag = np.linspace(0.0, 40.0, 8001)
    waves = np.hypot(*modes.waves)
    transform = np.array(
        [
            np.trapezoid(third_order(lag) * lag * j0(k * length * lag), lag)
            for k in waves
        ]
    )
    spectrum = 2.0 * np.pi * length**2 * transform
    return std**2 * np.maximum(4.0 / (height * width) * spectrum, 0.0)


class DynamicInterpolation(_AroundMaps):
    """Passes of altimeters in, daily maps of the sea level anomaly out, by DYMOST.

    Each day has its own fit. QG runs both ways from the map, and its trust fades:

        y = L + T (M(x) − L) + error,   T = exp(−(t/t_p)²),
        error ~ N(0, σ² √(1 − T²) √(1 − T′²) f(R/ℓ) exp(−((t − t′)/t_0)²) + r²).

    L is that of the day of the map. The period of `around` has to reach over the days
    whose points count.

    Args:
        std: σ, the standard deviation of the sea level [m].
        length: ℓ [km].
        trust: t_p, the days over which QG is trusted.
        lasting: t_0, the days over which its error stays the same.
        reach: How far in time from its map a point may be [days].
        settings: The arguments of `_AroundMaps`: `around`, `topography`, `wave_speed`,
            `beta`, `spacing`, `shortest`, `noise`, `days`, `lon`, `lat` and `land`.
    """

    def __init__(
        self,
        *,
        std: float,
        length: float,
        trust: float,
        lasting: float,
        reach: int,
        **settings: Any,
    ) -> None:
        super().__init__(**settings)
        self.std, self.length = std, length
        self.trust, self.lasting, self.reach = trust, lasting, reach

    def _fit(self, modes, mean, maps, edges, seen, wanted):
        import jax
        import jax.numpy as jnp
        from sesmax_ocean.qg import SeaLevelQGState

        grid, last = modes.grid, len(maps) - 1
        if wanted.start < self.reach or last - wanted[-1] < self.reach:
            raise ValueError(
                f"the maps of `around` must cover {self.reach} days before the first "
                "day to map and after the last"
            )
        forth, back = (
            self._blocks(modes, mean + maps, back=back) for back in (False, True)
        )
        model = self._qg(grid, mean + maps, STEPS)
        phi, dual = modes.on_nodes(), modes.dual()
        variance = third_order_variance(modes, std=self.std, length=self.length)
        nodes = grid.nodes_of(seen.places).T
        at_points = modes.at(seen.places)
        count, block = BLOCKS * self.reach, DAY / BLOCKS

        @jax.jit
        def path(level: Array, start: Array) -> Array:
            """The sea level at every block up to `reach` days before and after."""

            def one(run, sign):
                def body(now, k):
                    moved = run(
                        SeaLevelQGState(sea_level=now),
                        block,
                        t0=start + sign * k * block,
                    ).sea_level
                    return moved, moved

                return jax.lax.scan(body, level, jnp.arange(count))[1]

            before, after = one(model.step_back, -1.0), one(model.step, 1.0)
            return jnp.concatenate([before[::-1], level[None], after])

        def carried(day: int, near: Int[np.ndarray, " near"], when) -> np.ndarray:
            """J: what each sine of the map becomes at the points."""
            out = np.zeros((near.size, phi.shape[1]))
            before = np.minimum(when.astype(int), 2 * count - 1)
            share = when - before

            def add(block_of, moved) -> None:
                for one, weight in ((before, 1.0 - share), (before + 1, share)):
                    rows = np.flatnonzero(one == block_of)
                    if rows.size:
                        out[rows] += weight[rows, None] * (
                            at_points[near[rows]] @ moved
                        )

            moved = np.eye(phi.shape[1], dtype=np.float32)
            add(count, moved)
            for k in range(BLOCKS * min(self.reach, last - day)):
                moved = forth[day + k // BLOCKS] @ moved
                add(count + k + 1, moved)
            moved = np.eye(phi.shape[1], dtype=np.float32)
            for k in range(BLOCKS * min(self.reach, day)):
                moved = back[day - 1 - k // BLOCKS] @ moved
                add(count - k - 1, moved)
            return out

        found = []
        for day in wanted:
            lag = seen.days - day
            near = np.flatnonzero(np.abs(lag) <= self.reach)
            lag, spots = lag[near], nodes[:, near]
            held = map_coordinates(edges[day], spots, order=1)
            start = dual.T @ (maps[day] - edges[day]).ravel()
            level = mean + edges[day] + (phi @ start).reshape(mean.shape)
            when = BLOCKS * (lag + self.reach)
            run = np.asarray(path(jnp.asarray(level), jnp.asarray(DAY * day)))
            run = map_coordinates(run - mean, np.vstack([when, spots]), order=1)

            # y − L − T (M(x₀) − L) + H w₀,   H = T J
            trust = np.exp(-((lag / self.trust) ** 2))
            seen_by = trust[:, None] * carried(day, near, when)
            residual = seen.level[near] - held - trust * (run - held) + seen_by @ start
            cross = seen_by * variance
            doubt = np.sqrt(1.0 - trust**2)
            apart = np.hypot(
                *(np.subtract.outer(axis, axis) for axis in seen.places[near].T)
            )
            alike = np.exp(-((np.subtract.outer(lag, lag) / self.lasting) ** 2))
            error = self.std**2 * np.outer(doubt, doubt) * alike
            error *= third_order(apart / self.length)
            covariance = cross @ seen_by.T + error
            found.append(_condition(covariance, cross.T, residual, self.noise))
        return np.stack(found)


class Chain(NamedTuple):
    """A period as steps of a block: w ↦ ρ (P w + c + Δ g) + noise, g ↦ ρ g + noise.

    w are the amplitudes of the map and g their error's rate. Without P and c each
    amplitude is a Matérn-3/2 process in time.

    Attributes:
        carry: P, how the flow moves the sines in a block, one per day.
        shift: c, what QG makes of the map it is linearised around, beyond P.
        variance: The variance of each amplitude [m²].
        rate: λ, one over how long the error lasts [1/day].
    """

    carry: Float[np.ndarray, "day mode mode"]
    shift: Float[np.ndarray, "block mode"]
    variance: Float[np.ndarray, " mode"]
    rate: Float[np.ndarray, " mode"]


class _Seen(NamedTuple):
    """What the backward pass needs of a block with points."""

    points: Float[np.ndarray, "point mode"]
    factor: tuple[np.ndarray, bool]
    weights: Float[np.ndarray, " point"]
    level: Float[np.ndarray, "mode point"]
    rate: Float[np.ndarray, "mode point"]


def smooth_chain(
    chain: Chain,
    points: Sequence[
        tuple[Float[np.ndarray, "point mode"], Float[np.ndarray, " point"]]
    ],
    noise: float,
) -> Float[np.ndarray, "time mode"]:
    """The amplitudes at every block given the points of all of them.

    A Kalman filter forward and the adjoint pass of Bryson and Frazier back. Only the
    amplitudes are seen and only they are carried, so the covariance of (w, g) is kept
    as its three blocks, which costs a third of a filter on the whole state.

    Args:
        chain: The steps.
        points: H and y − L for each block, from the start of the first.
        noise: r, the standard deviation of the error of a point [m].

    Returns:
        w, at the start of every block and the end of the last.
    """
    delta, size = 1.0 / BLOCKS, chain.variance.size
    keep = np.exp(-chain.rate * delta).astype(np.float32)
    kept = np.outer(keep, keep)
    diagonal = np.diag_indices(size)
    # the covariance of (w, g) at rest, and what a block without flow would forget
    rest_w, rest_wg = chain.variance, chain.rate * chain.variance
    rest_g = 2.0 * chain.rate**2 * chain.variance
    added_w = rest_w - keep**2 * (rest_w + 2 * delta * rest_wg + delta**2 * rest_g)
    added_wg = rest_wg - keep**2 * (rest_wg + delta * rest_g)
    added_g = (1.0 - keep**2) * rest_g

    level, rate = np.zeros(size), np.zeros(size)
    cov_w, cov_wg, cov_g = (
        np.diag(each).astype(np.float32) for each in (rest_w, rest_wg, rest_g)
    )
    kept_states: list[tuple[np.ndarray, np.ndarray, np.ndarray, _Seen | None]] = []
    for block, (sines_at, residual) in enumerate(points):
        if block:
            carry = chain.carry[(block - 1) // BLOCKS]
            level = keep * (carry @ level + chain.shift[block - 1] + delta * rate)
            rate = keep * rate
            moved = carry @ cov_wg
            cov_w = (
                carry @ cov_w @ carry.T + delta * (moved + moved.T) + delta**2 * cov_g
            )
            cov_w = kept * cov_w
            cov_wg, cov_g = kept * (moved + delta * cov_g), kept * cov_g
            cov_w[diagonal] += added_w
            cov_wg[diagonal] += added_wg
            cov_g[diagonal] += added_g
            cov_w = 0.5 * (cov_w + cov_w.T)
        before = (level, cov_w, cov_wg)
        if not residual.size:
            kept_states.append((*before, None))
            continue
        seen_w, seen_g = cov_w @ sines_at.T, cov_wg.T @ sines_at.T
        inner = (sines_at @ seen_w).astype(float) + noise**2 * np.eye(residual.size)
        factor = cho_factor(inner, lower=True)
        weights = cho_solve(factor, residual - sines_at @ level)
        kept_states.append((*before, _Seen(sines_at, factor, weights, seen_w, seen_g)))
        level, rate = level + seen_w @ weights, rate + seen_g @ weights
        gain_w, gain_g = (
            cho_solve(factor, each.T).astype(np.float32) for each in (seen_w, seen_g)
        )
        cov_w = cov_w - seen_w @ gain_w
        cov_wg = cov_wg - seen_w @ gain_g
        cov_g = cov_g - seen_g @ gain_g

    found = np.zeros((len(points), size))
    back_w, back_g = np.zeros(size), np.zeros(size)
    for block in range(len(points) - 1, -1, -1):
        level, cov_w, cov_wg, seen = kept_states[block]
        if seen is not None:
            told = seen.level.T @ back_w + seen.rate.T @ back_g
            back_w = back_w + seen.points.T @ (
                seen.weights - cho_solve(seen.factor, told)
            )
        found[block] = level + cov_w @ back_w + cov_wg @ back_g
        if block:
            back_w, back_g = keep * back_w, keep * back_g
            back_g = delta * back_w + back_g
            back_w = chain.carry[(block - 1) // BLOCKS].T @ back_w
    return found


class FlowSmoother(_AroundMaps):
    """Passes of altimeters in, daily maps of the sea level anomaly out, by one fit.

    QG carries the map from block to block, and its error is a Matérn-3/2 process in
    time that the next blocks carry on. Without the flow it is an optimal interpolation.

    Args:
        scales: The scales of the anomaly, each with `std` [m], `days`, `north` and
            `east` [km].
        repeats: How often QG is run around the new maps after the first fit.
        settings: The arguments of `_AroundMaps`: `around`, `topography`, `wave_speed`,
            `beta`, `spacing`, `shortest`, `noise`, `days`, `lon`, `lat` and `land`.
    """

    def __init__(
        self, *, scales: Sequence[Mapping[str, float]], repeats: int, **settings: Any
    ) -> None:
        super().__init__(**settings)
        self.scales, self.repeats = [dict(each) for each in scales], repeats

    def _fit(self, modes, mean, maps, edges, seen, wanted):
        import jax
        import jax.numpy as jnp
        from sesmax_ocean.qg import SeaLevelQGState

        grid = modes.grid
        phi, dual = modes.on_nodes(), modes.dual()
        sizes = np.stack(
            [
                modes.variance(std=e["std"], north=e["north"], east=e["east"])
                for e in self.scales
            ]
        )
        # a sine far shorter than every scale has a variance that rounds to zero
        sizes = np.maximum(sizes, 1e-12 * sizes.max())
        variance = sizes.sum(axis=0)
        # λ² is the curvature at lag zero, so the scales add up by their variance
        curvature = np.array([e["days"] ** -2.0 for e in self.scales]) @ sizes
        rate = np.sqrt(curvature / variance)

        # --- the points of each block, less the edges ---
        between = _between_days(edges)
        nearest = np.round(BLOCKS * seen.days).astype(int)
        nodes, at_points = grid.nodes_of(seen.places).T, modes.at(seen.places)
        points = []
        for block, level in enumerate(between):
            rows = np.flatnonzero(nearest == block)
            held = map_coordinates(level, nodes[:, rows], order=1)
            points.append((at_points[rows].astype(np.float32), seen.level[rows] - held))

        for _ in range(self.repeats + 1):
            carry = self._blocks(modes, mean + maps)
            model = self._qg(grid, mean + maps, STEPS)

            @jax.jit
            def step(level: Array, block: Array, model=model) -> Array:
                state = SeaLevelQGState(sea_level=level)
                length = DAY / BLOCKS
                return model.step(state, length, t0=block * length).sea_level

            around = (_between_days(maps) - between).reshape(len(between), -1) @ dual
            shift = np.zeros((len(between) - 1, variance.size))
            for block in range(len(shift)):
                level = mean + between[block]
                level = level + (phi @ around[block]).reshape(mean.shape)
                moved = np.asarray(step(jnp.asarray(level), jnp.asarray(float(block))))
                missed = (moved - mean - between[block + 1]).ravel() @ dual
                shift[block] = missed - carry[block // BLOCKS] @ around[block]
            found = smooth_chain(
                Chain(carry, shift, variance, rate), points, self.noise
            )
            daily = found[::BLOCKS]
            maps = edges + (daily @ phi.T).reshape(maps.shape)
        return daily[wanted.start : wanted.stop]
