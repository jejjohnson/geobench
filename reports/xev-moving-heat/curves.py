"""Smooth curves for the location of a GEV: P-splines, and what pages 8.2 and 8.3 ask of any curve."""

import jax.numpy as jnp
import numpy as np
from moving import Law, told
from pyrox_xtreme.primitives import gev_return_level
from scipy.interpolate import BSpline
from trends import PRIOR


class Bumps:
    """Cubic B-splines on knots with one spacing, from the first year on until they cover the last one that's asked for."""

    def __init__(self, first, last, spacing, until=None):
        self.first, self.last, self.spacing = first, last, spacing
        more = int(np.ceil(((until or last) - first) / spacing - 1e-9))
        self.knots = first + spacing * np.arange(-3, more + 4)
        self.many = more + 3
        self.centres = self.knots[2 : 2 + self.many]  # where each bump has its top

    def __call__(self, years):
        years = np.asarray(years, float)
        each = np.eye(self.many)
        return np.nan_to_num(BSpline(self.knots, each, 3, extrapolate=False)(years))


def spline(years, bumps, order, taus, reach, slope_sd):
    """μₜ = ∑ₖ Bₖ(t) θₖ with a random walk of the given order on θ, one σ and one ξ.

    τ is the walk's step over ten years, whatever the spacing h of the knots [ten years]: differences of the first order have a variance of τ² h, those of the second τ² h³. The location in the middle and the mean slope, which the differences leave open, have the priors of tutorial 8.1.
    """
    k, h = bumps.many, bumps.spacing / 10
    D = np.diff(np.eye(k), order, axis=0)
    rough = D.T @ D / h ** (2 * order - 1)
    a, m, b = bumps([bumps.first, (bumps.first + bumps.last) / 2, bumps.last])
    fixed = np.outer(m, m) / PRIOR["reach"] ** 2
    if order == 2:
        slope = (b - a) / ((bumps.last - bumps.first) / 10)
        fixed += np.outer(slope, slope) / slope_sd**2
    precision = np.zeros((len(taus), k + 2, k + 2))
    precision[:, :k, :k] = fixed + rough / np.square(taus)[:, None, None]
    precision[:, k, k], precision[:, k + 1, k + 1] = 1e-8, PRIOR["shape"] ** -2
    return shaped(
        np.c_[bumps(years), np.zeros((len(years), 2))],
        precision,
        half_normal(taus, reach),
    )


def half_normal(values, reach):
    """log p of a half-normal law on values that are spaced evenly in their logarithm."""
    values = np.asarray(values)
    return np.log(values) - 0.5 * (values / reach) ** 2


def shaped(place, precision, belief):
    """A law whose last two coefficients are log σ and ξ, the same in all years."""
    n, p = place.shape[-2:]
    width, bend = np.zeros((n, p)), np.zeros((n, p))
    width[:, -2], bend[:, -1] = 1.0, 1.0
    centre = jnp.zeros(p).at[: p - 2].set(PRIOR["centre"])
    parts = map(jnp.asarray, (place, width, bend, centre, precision, belief))
    return Law(*parts, p - 2, PRIOR["spread"])


def lines(location, draws, w, period):
    """The location of each year and its return level, (year, [median, low, high]), from draws of the location (draw, year)."""
    above = gev_return_level(period, 0.0, jnp.exp(draws[:, -2]), draws[:, -1])
    return dict(
        location=told(location, w),
        level=told(location + above[:, None], w),
    )


def truths(years, asked):
    """Four ways for a location to move [°C from its start], each with the same rise at the end except the one that rests."""
    x = (years - years[0]) / (years[-1] - years[0])
    late = np.maximum(x - asked["bend"], 0) / (1 - asked["bend"])
    rise = asked["rise"]
    return dict(
        rest=0 * x, line=rise * x, bend=rise * late, step=rise * (x > asked["step"])
    )
