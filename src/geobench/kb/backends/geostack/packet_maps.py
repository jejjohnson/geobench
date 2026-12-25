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
    corners = plane.places(np.asarray(box["lon"]), np.asarray(box["lat"]))
    low, high = (tuple(map(float, corner)) for corner in corners)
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


def _windows(
    layout: PacketLayout,
    shortest: float,
    lifetime: Float[Array, ""],
    points: Float[Array, "point 3"],
) -> Float[Array, "point point"]:
    """T(t, t′) = ∑_k w((t − t_k)/τ) w((t′ − t_k)/τ), with the windows of sesmax."""
    import jax.numpy as jnp
    import kernellib as kl
    from functax.basis.local import raised_cosine

    first, last = layout.days
    step = 0.5 * shortest
    centres = jnp.asarray(np.arange(first - step, last + step, step))
    return kl.FeatureKernel(
        lambda point: raised_cosine((point[0] - centres) / lifetime)
    )(points, points)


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
    depend on either, so it is computed once: that makes a step about ten times faster
    than sesmax's `fit_covariance`, which this does the work of.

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
    import einx
    import equinox as eqx
    import jax
    import jax.numpy as jnp
    import lineax as lx
    from gaussx_infer import log_marginal_likelihood
    from jax.flatten_util import ravel_pytree
    from scipy.optimize import minimize
    from sesmax_experiment.mapping import CovarianceFit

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

    def in_place(points: Float[Array, "point 3"]) -> Float[Array, "wave point point"]:
        """S_j(s, s′), the packets of each wavelength without their windows."""
        # at one time the windows are a constant, which is the same for every place
        here = points.at[:, 0].set(0.5 * longest)
        size = jnp.ones(1)
        parts = [
            packet_covariance([km], size, np.array([days]), layout)(here, here)
            / _windows(layout, days, jnp.asarray(days), here[:1])[0, 0]
            for km, days in zip(wavelengths, shortest, strict=True)
        ]
        return jnp.stack(parts)

    def covariance(
        unknowns: dict[str, Array],
        points: Float[Array, "point 3"],
        fixed: Float[Array, "wave point point"],
    ) -> Float[Array, "point point"]:
        # K = ∑_j σ_j² (shortest_j/τ_j) S_j ⊙ T_j(τ_j)
        days = days_of(unknowns)
        sizes = jnp.exp(2.0 * unknowns["log_std"]) * jnp.asarray(shortest) / days
        total = 0.0
        for index, least in enumerate(shortest):
            times = _windows(layout, least, days[index], points)
            total = total + sizes[index] * fixed[index] * times
        if scales:
            broad = sea_level_covariance(jnp.exp(unknowns["log_scales"]))
            total = total + broad(points, points)
        if amplitude is None:
            return total
        level = jax.vmap(amplitude)(points)
        return einx.multiply("n, n m, m -> n m", level, total, level)

    @eqx.filter_jit
    def evidence(
        unknowns: tuple[dict[str, Array], Array],
        window: PointObservations,
        fixed: Float[Array, "wave point point"],
    ) -> Float[Array, ""]:
        moved, log_noise = unknowns
        points = jnp.column_stack([window.times, window.coords])
        errors = jnp.exp(2.0 * log_noise) * jnp.square(window.std)
        noisy = covariance(moved, points, fixed) + errors * jnp.eye(len(points))
        operator = lx.MatrixLinearOperator(noisy, lx.positive_semidefinite_tag)
        return log_marginal_likelihood(
            jnp.zeros_like(window.values), operator, window.values
        )

    def log_prior(unknowns: dict[str, Array]) -> Float[Array, ""]:
        away = jax.tree.map(jnp.subtract, unknowns, start)
        return -0.5 * sum(jnp.sum((each / spread) ** 2) for each in away.values())

    fixed = [
        eqx.filter_jit(in_place)(jnp.column_stack([each.times, each.coords]))
        for each in observed
    ]
    slope = eqx.filter_jit(eqx.filter_value_and_grad(evidence))
    prior_slope = jax.jit(jax.value_and_grad(log_prior))
    count = sum(each.values.size for each in observed)
    flat, unravel = ravel_pytree((start, jnp.zeros(())))

    def cost(at: Float[np.ndarray, " unknown"]) -> tuple[float, np.ndarray]:
        unknowns = unravel(jnp.asarray(at))
        # one window at a time, each on every core
        parts = [slope(unknowns, *each) for each in zip(observed, fixed, strict=True)]
        prior, pull = prior_slope(unknowns[0])
        value = prior + sum(each[0] for each in parts)
        down = sum(ravel_pytree(each[1])[0] for each in parts)
        down = down + ravel_pytree((pull, jnp.zeros(())))[0]
        return -float(value) / count, -np.asarray(down) / count

    found = minimize(
        cost,
        np.asarray(flat),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": max_steps, "ftol": 1e-7, "gtol": 1e-4},
    )
    best = unravel(jnp.asarray(found.x))
    fit = CovarianceFit(
        scales=best[0],
        noise=jnp.exp(best[1]),
        log_evidence=jnp.array(
            [evidence(best, *each) for each in zip(observed, fixed, strict=True)]
        ),
        log_prior=log_prior(best[0]),
        converged=jnp.asarray(found.success),
        n_steps=int(found.nit),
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
