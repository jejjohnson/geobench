"""Daily maps of sea level from the passes of altimeters, by wave packets, as in MIOST.

The sea level is a sum of wave packets of several wavelengths, each with a size and a
lifetime. Its covariance is all that the maps need, so they are an optimal interpolation
under another covariance: sesmax gives that of the packets, and does the solve and the
fit. Points and maps are in days and kilometres around the middle of the box.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import xarray as xr
from jaxtyping import Float

from geobench.kb.backends.geostack.altimeter_maps import (
    SCALE,
    OptimalInterpolation,
    Plane,
    amplitude_map,
    as_observations,
    by_rows,
    scale_table,
    sea_level_covariance,
)


if TYPE_CHECKING:
    import kernellib as kl
    from jax import Array
    from jax.tree_util import Partial
    from sesmax_experiment.mapping import CovarianceFit
    from sesmax_experiment.problem import PointObservations


class PacketLayout(NamedTuple):
    """Where the packets sit, which no fit changes.

    Attributes:
        corners: The box they cover, as its lowest and highest (y, x) [km].
        days: The first and the last day they cover.
        directions: How many directions over the half circle.
        cycles: How many wavelengths the whole width of a packet holds.
        overlap: How many packets fit along the half width of one. With one, as in
            MIOST, the variance is four times larger at a centre than between four
            centres; from two on it is even.
    """

    corners: tuple[tuple[float, float], tuple[float, float]]
    days: tuple[float, float]
    directions: int = 9
    cycles: float = 3.5
    overlap: int = 1


def layout_over(
    plane: Plane,
    box: Mapping[str, Sequence[float]],
    days: tuple[float, float],
    **shape: Any,
) -> PacketLayout:
    """The layout that covers a box of `lon` and `lat` [degrees] over some days."""
    # along the edges, which a curved plane bends
    lon, lat = (np.linspace(box[k][0], box[k][-1], 33) for k in ("lon", "lat"))
    ends = [np.full_like(lon, end) for end in (*lon[[0, -1]], *lat[[0, -1]])]
    edge = plane.places(
        np.concatenate([ends[0], ends[1], lon, lon]),
        np.concatenate([lat, lat, ends[2], ends[3]]),
    )
    low, high = (
        tuple(map(float, corner)) for corner in (edge.min(axis=0), edge.max(axis=0))
    )
    return PacketLayout((low, high), days, **shape)


def packet_covariance(
    wavelengths: Sequence[float],
    std: Float[Array, " wave"],
    days: Float[Array, " wave"],
    layout: PacketLayout,
    *,
    shortest: Sequence[float] | None = None,
) -> kl.AbstractKernel:
    """The covariance of sea level as a sum of wave packets.

    Args:
        wavelengths: λ [km].
        std: σ, the standard deviation of an amplitude of each wavelength [m], as if
            the packets were one half width apart whatever the overlap.
        days: τ, the lifetime of each wavelength.
        layout: Where the packets sit.
        shortest: What each τ never goes below, which a fit needs; `None` is τ.

    Returns:
        The kernel, on points (t, y, x) in days and km.
    """
    import jax.numpy as jnp
    from sesmax_core.domain import Domain
    from sesmax_param import wave_packet_covariance
    from sesmax_param.basis import packet_centers

    order = {float(each): index for index, each in enumerate(wavelengths)}
    low, high = layout.corners
    sides = tuple(b - a for a, b in zip(low, high, strict=True))
    box = Domain(xmin=low, xmax=high, dx=sides, Nx=(2, 2), Lx=sides)

    def centers(half_width: float) -> Float[np.ndarray, "location 2"]:
        step = half_width / layout.overlap
        # every packet that reaches into the box, or the variance falls near its edges
        past = half_width - step
        reached = Domain(
            xmin=tuple(each - past for each in low),
            xmax=tuple(each + past for each in high),
            dx=sides,
            Nx=(2, 2),
            Lx=tuple(each + 2.0 * past for each in sides),
        )
        return packet_centers(reached, step)

    # twice the packets along both axes have four times the variance
    std = std / layout.overlap
    if shortest is not None:
        # the windows are half of `shortest` apart, so a longer τ has more of them
        std = std * jnp.sqrt(jnp.asarray(shortest) / days)
    first, last = layout.days
    return wave_packet_covariance(
        box,
        wavelengths=tuple(order),
        lifetime=lambda each, _: days[order[each]],
        std=lambda each, _: std[order[each]],
        start=first,
        duration=last - first,
        directions=layout.directions,
        cycles=layout.cycles,
        centers=centers,
        shortest=None if shortest is None else lambda each: shortest[order[each]],
    )


def packets_at(
    kernel: kl.Product,
    targets: Float[Array, "cell 3"],
    sources: Float[Array, "point 3"],
    weights: Float[Array, " point"],
) -> Float[Array, " cell"]:
    """k(S_*, S) c for the packets of one wavelength and places of one time.

    The kernel is a product of three inner products of features, of the waves v, the
    tapers w and the windows g. Summing over the points first,

        B = ∑ₙ w(sₙ) v(sₙ)ᵀ g(sₙ)·g(t_*) cₙ,    x(s_*) = w(s_*)ᵀ B v(s_*),

    never makes the matrix of all places and points.

    Args:
        kernel: One term of `packet_covariance`.
        targets: The places (t, y, x), all with the same t.
        sources: The points S.
        weights: c, a weight for each point.

    Returns:
        The sum at each place.
    """
    import jax
    import jax.numpy as jnp

    waves, tapers, windows = (part.features for part in kernel.kernels)
    now = weights * (jax.vmap(windows)(sources) @ windows(targets[0]))
    amplitudes = (jax.vmap(tapers)(sources) * now[:, None]).T @ jax.vmap(waves)(sources)
    return jnp.sum(
        (jax.vmap(tapers)(targets) @ amplitudes) * jax.vmap(waves)(targets), axis=1
    )


class PacketInterpolation(OptimalInterpolation):
    """Passes of altimeters in, daily maps of a sum of wave packets out.

    Args:
        packets: The wavelengths, each with `km`, `std` [m, or 1 with an amplitude] and
            `days`.
        box: The bounds of `lon` and `lat` that the packets cover [degrees].
        shape: `directions`, `cycles` and `overlap` of `PacketLayout`.
        scales: Gaussian scales to add to the packets, as in `OptimalInterpolation`.
        **settings: The rest of `OptimalInterpolation`, but for its drift.
    """

    def __init__(
        self,
        *,
        packets: Sequence[Mapping[str, float]],
        box: Mapping[str, Sequence[float]],
        shape: Mapping[str, Any] | None = None,
        scales: Sequence[Mapping[str, float]] = (),
        **settings: Any,
    ) -> None:
        super().__init__(scales=scales, **settings)
        self.packets = [dict(each) for each in packets]
        self.box, self.shape = dict(box), dict(shape or {})

    def kernel(self) -> kl.AbstractKernel:
        """The covariance."""
        import jax.numpy as jnp
        import kernellib as kl

        lifetimes = np.array([each["days"] for each in self.packets])
        plane = self.plane()
        # the passes reach further than the maps, and the packets further than both
        margin = self.reach + float(lifetimes.max())
        last = float(plane.days(np.datetime64(self.days[1], "ns"))) + 1.0
        days = (-margin, last + margin)
        total = packet_covariance(
            [each["km"] for each in self.packets],
            jnp.array([each["std"] for each in self.packets]),
            # plain numbers, which say how many windows there are
            lifetimes,
            layout_over(
                plane,
                self.box,
                days,
                **self.shape,
            ),
        )
        if self.scales:
            total = total + sea_level_covariance(scale_table(self.scales))
        if self.amplitude is None:
            return total
        return kl.Modulated(total, amplitude=amplitude_map(self.amplitude, plane))

    @property
    def is_product(self) -> bool:
        """A packet is not a product of Gaussians in t, y and x."""
        return False

    def _at_places(
        self,
        seen: PointObservations,
        places: Float[np.ndarray, "cell 2"],
        times: Float[np.ndarray, " day"],
    ) -> Float[np.ndarray, "day cell"]:
        """The maps of some days at some places.

        It is `optimal_interpolation` of sesmax, but for the order of the sums: the
        packets are read by `packets_at`, which is many times faster on a large map.
        """
        import equinox as eqx
        import jax
        import jax.numpy as jnp

        if self.amplitude is not None or self.part is not None:
            return super()._at_places(seen, places, times)
        kernel = self.kernel()
        packets, others = kernel.kernels[: len(self.packets)], None
        if self.scales:
            others = by_rows(sea_level_covariance(scale_table(self.scales)))
        points = jnp.column_stack([seen.times, seen.coords])

        @eqx.filter_jit
        def solve(some: Array, held: Array) -> Array:
            sources = points[some]
            both = held[:, None] & held
            gram = jnp.where(both, by_rows(kernel)(sources, sources), 0.0)
            # the rows that only pad see nothing
            noise = jnp.where(held, self.noise**2, 1.0)
            factor = jax.scipy.linalg.cho_factor(gram + jnp.diag(noise), lower=True)
            values = jnp.where(held, seen.values[some], 0.0)
            return jax.scipy.linalg.cho_solve(factor, values)

        @eqx.filter_jit
        def read(day: Array, some: Array, weights: Array) -> Array:
            when = jnp.full((len(places), 1), day)
            targets = jnp.concatenate([when, jnp.asarray(places)], axis=1)
            total = sum(
                packets_at(each, targets, points[some], weights) for each in packets
            )
            return (
                total
                if others is None
                else total + others(targets, points[some]) @ weights
            )

        times, when = np.asarray(times), np.asarray(seen.times)
        groups = [
            times[start : start + self.group]
            for start in range(0, len(times), self.group)
        ]
        near = [
            np.flatnonzero(np.abs(when[:, None] - each).min(axis=1) < self.reach)
            for each in groups
        ]
        # every solve has the size of the largest, so it compiles once
        size = max(1, *(len(each) for each in near))
        maps = []
        for days, rows in zip(groups, near, strict=True):
            some = np.pad(rows, (0, size - len(rows)))
            weights = solve(some, np.arange(size) < len(rows))
            if not np.isfinite(weights).all():
                raise RuntimeError("PacketInterpolation: the solve failed")
            maps += [np.asarray(read(day, some, weights)) for day in days]
        return np.stack(maps)

    def get_config(self) -> dict[str, Any]:
        """What the maps are identified by, the amplitude by its values."""
        packets = {"packets": self.packets, "box": self.box, "shape": self.shape}
        return super().get_config() | packets


class PacketFit(NamedTuple):
    """What `fit_packets` finds: settings of `PacketInterpolation`, and the record."""

    packets: list[dict[str, float]]
    scales: list[dict[str, float]]
    noise: float
    record: CovarianceFit


def fit_packets(
    windows: Sequence[xr.Dataset],
    plane: Plane,
    *,
    packets: Sequence[Mapping[str, float]],
    box: Mapping[str, Sequence[float]],
    noise: float,
    spread: float,
    shape: Mapping[str, Any] | None = None,
    scales: Sequence[Mapping[str, float]] = (),
    lifetimes: bool = True,
    amplitude: Partial | None = None,
    max_steps: int,
) -> PacketFit:
    """The sizes, lifetimes and noise under which the passes of some windows are likely.

    With one size and one lifetime per wavelength, what the packets do in place does not
    depend on either, so sesmax's `fit_covariance` computes it once.

    It maximises the evidence of the windows plus a prior, in which the logarithm of
    each size, and of what each lifetime has above half of its start, is normal around
    its start.

    Args:
        windows: The passes of each window.
        plane: The coordinates; its start is not used.
        packets: The packets to start from.
        box: The bounds of `lon` and `lat` that the packets cover [degrees].
        noise: The standard deviation of the error to start from [m].
        spread: The standard deviation of the prior of a logarithm.
        shape: `directions`, `cycles` and `overlap` of `PacketLayout`.
        scales: Gaussian scales added to the packets, fitted too.
        lifetimes: Whether to fit the lifetimes, or keep them.
        amplitude: a(s), which is not fitted.
        max_steps: The most steps of the minimiser.

    Returns:
        The packets, the scales, the noise, and sesmax's record of the fit.
    """
    import jax
    import jax.numpy as jnp
    import kernellib as kl
    from functax.basis.local import raised_cosine
    from sesmax_experiment.mapping import SeparableParts, fit_covariance

    wavelengths = [float(each["km"]) for each in packets]
    given = np.array([each["days"] for each in packets], float)
    shortest = 0.5 * given
    # every window counts its days from its own start, so that one set of packets
    # serves them all
    starts = [each["time"].values.min() for each in windows]
    observed = [
        as_observations(each, dataclasses.replace(plane, start=start), noise)
        for each, start in zip(windows, starts, strict=True)
    ]
    longest = max(float(each.times.max()) for each in observed)
    # the maps have every window that reaches a point, and a fit can lengthen a lifetime
    # several times
    margin = 10.0 * float(given.max())
    layout = layout_over(
        plane,
        box,
        (-margin, longest + margin),
        **dict(shape or {}),
    )

    start = {"log_std": jnp.log(jnp.array([each["std"] for each in packets]))}
    if lifetimes:
        start["log_extra"] = jnp.log(jnp.asarray(given - shortest))
    if scales:
        start["log_scales"] = jnp.log(scale_table(scales))

    def days_of(unknowns: dict[str, Array]) -> Float[Array, " wave"]:
        if not lifetimes:
            return jnp.asarray(given)
        return jnp.asarray(shortest) + jnp.exp(unknowns["log_extra"])

    def in_windows(least: float, days: Array, variance: Array) -> kl.AbstractKernel:
        """σ² ∑_k w((t − t_k)/τ) w((t′ − t_k)/τ), with the windows of sesmax."""
        first, last = layout.days
        step = 0.5 * least
        middles = jnp.asarray(np.arange(first - step, last + step, step))
        return kl.FeatureKernel(
            lambda point: (
                jnp.sqrt(variance) * raised_cosine((point[0] - middles) / days)
            )
        )

    def in_place(km: float, least: float) -> kl.AbstractKernel:
        """What the packets of a wavelength do in place, without their windows."""
        packet = packet_covariance([km], jnp.ones(1), np.array([least]), layout)
        middle = 0.5 * longest
        # at one time the windows are a constant, which is the same for every place
        here = jnp.array([[middle, 0.0, 0.0]])
        one = in_windows(least, jnp.asarray(least), jnp.ones(()))(here, here)[0, 0]
        still = kl.Warped(packet, lambda point: point.at[0].set(middle))
        return kl.Scaled(still, 1.0 / one)

    def in_time(unknowns: dict[str, Array]) -> tuple[kl.AbstractKernel, ...]:
        # σ_j² (shortest_j/τ_j) T_j(τ_j)
        days = days_of(unknowns)
        sizes = jnp.exp(2.0 * unknowns["log_std"]) * jnp.asarray(shortest) / days
        parts = tuple(
            in_windows(least, days[index], sizes[index])
            for index, least in enumerate(shortest)
        )
        if scales:
            parts += (sea_level_covariance(jnp.exp(unknowns["log_scales"])),)
        return parts

    patterns = tuple(
        in_place(km, least) for km, least in zip(wavelengths, shortest, strict=True)
    )
    if scales:
        patterns += (kl.Constant(),)
    if amplitude is not None:
        patterns = tuple(kl.Modulated(k, amplitude=amplitude) for k in patterns)

    def log_prior(unknowns: dict[str, Array]) -> Float[Array, ""]:
        away = jax.tree.map(jnp.subtract, unknowns, start)
        return -0.5 * sum(jnp.sum((each / spread) ** 2) for each in away.values())

    fit = fit_covariance(
        SeparableParts(patterns, in_time),
        start,
        observed,
        log_prior=log_prior,
        max_steps=max_steps,
    )
    sizes = np.exp(np.asarray(fit.scales["log_std"])).tolist()
    alive = np.asarray(days_of(fit.scales)).tolist()
    fitted = [
        {"km": km, "std": std, "days": days}
        for km, std, days in zip(wavelengths, sizes, alive, strict=True)
    ]
    rows = np.exp(np.asarray(fit.scales["log_scales"])).tolist() if scales else []
    added = [dict(zip(SCALE, row, strict=True)) for row in rows]
    return PacketFit(fitted, added, noise * float(fit.noise), fit)
