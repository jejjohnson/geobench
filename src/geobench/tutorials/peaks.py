"""What the peaks above a line say about a rare one."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.stats import gamma

from geobench.tutorials.grids import GridPosterior, weighted_quantiles


if TYPE_CHECKING:
    from jaxtyping import Float


def peak_grid(
    axes: Mapping[str, tuple[float, float, int]],
    prior: Mapping[str, float],
    log_density: Callable[[Any, Any, Any], Any],
) -> GridPosterior:
    """The grid for the excess of a peak over a line: a half-normal prior for the scale
    and a normal one, round zero, for the shape.

    Args:
        axes: The lowest value, the highest and how many, for ``scale`` and ``shape``.
        prior: ``spread``, that of the scale, and ``shape``, that of the shape.
        log_density: log p of an excess, given it, the scale and the shape.

    Examples:
        >>> axes = {"scale": (1, 2, 2), "shape": (0, 0, 1)}
        >>> grid = peak_grid(axes, {"spread": 1, "shape": 0.2}, lambda y, a, b: -y / a)
        >>> grid.prior.tolist()
        [-0.5, -2.0]
    """
    return GridPosterior(
        axes,
        lambda scale, shape: (
            -0.5 * ((scale / prior["spread"]) ** 2 + (shape / prior["shape"]) ** 2)
        ),
        lambda y, scale, shape: log_density(y, scale, shape),
    )


def peak_level(
    peaks: Float[np.ndarray, " peak"],
    years: float,
    grid: GridPosterior,
    level: Callable[[Any, Any, Any], Any],
    *,
    period: float,
    rates: int,
    ends: Sequence[float],
) -> dict[str, Any]:
    """How far over the line a peak goes once in ``period`` years, from a posterior on a
    grid of the scale and shape of the excess.

    How many peaks a year has is unknown too: its Gamma law is cut in equally likely
    steps.

    Args:
        peaks: How far each peak goes over the line. Every number counts as an event.
        years: How long the record is.
        grid: The grid, with cells named ``scale`` and ``shape``.
        level: The level of a generalised Pareto law that one in so many peaks passes,
            from that number, the scale and the shape.
        period: Years.
        rates: In how many steps the law of the yearly number is cut.
        ends: Which quantiles of the posterior to give.

    Returns:
        ``level``, the quantiles over the line; ``shape``, the first of them for the
        shape; and ``many``, the number of peaks.
    """
    many = len(peaks)
    padded = np.zeros(64 * (many // 64 + 1))  # few sizes to compile for
    padded[:many] = peaks
    w = grid.weights(grid.each(padded[:, None])[:many].sum(0))
    scale, shape = grid.cells["scale"], grid.cells["shape"]
    k = (np.arange(rates) + 0.5) / rates
    a_year = gamma.ppf(k, many + 0.5)[:, None] / years
    z = np.asarray(level(period * a_year, scale, shape))
    ws = np.tile(w / len(k), len(k))
    return dict(
        level=weighted_quantiles(z.ravel(), ws, ends).tolist(),
        shape=float(weighted_quantiles(shape, w, ends)[0]),
        many=many,
    )
