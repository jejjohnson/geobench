"""The posterior of a law with two or three unknowns on a grid: no chain can get lost,
and one more number in the record costs one more pass."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import softmax


if TYPE_CHECKING:
    from jaxtyping import Float

    Cells = Float[np.ndarray, " cell"]


class GridPosterior:
    """The posterior p(θ | y) ∝ p(θ) ∏ₙ p(yₙ | θ) at every cell of a grid.

    Attributes:
        cells: θ, one array of all the cells for each unknown.
        prior: log p(θ) in each cell, up to a constant.

    Args:
        axes: The lowest value, the highest and how many, for each unknown.
        log_prior: log p(θ), given the unknowns by name.
        log_density: log p(y | θ) of one number y, given y and the unknowns by name.

    Examples:
        >>> flat = GridPosterior(
        ...     {"mean": (-1, 1, 3)},
        ...     lambda mean: 0 * mean,
        ...     lambda y, mean: -((y - mean) ** 2) / 2,
        ... )
        >>> flat.weights(flat.each(0.0)).round(2).tolist()
        [0.27, 0.45, 0.27]
    """

    def __init__(
        self,
        axes: Mapping[str, tuple[float, float, int]],
        log_prior: Callable[..., Cells],
        log_density: Callable[..., Cells],
    ) -> None:
        lines = [np.linspace(low, high, int(many)) for low, high, many in axes.values()]
        grid = np.meshgrid(*lines, indexing="ij")
        self.cells = {name: g.ravel() for name, g in zip(axes, grid, strict=True)}
        self.prior = np.asarray(log_prior(**self.cells))
        self._log_density = log_density

    def each(self, y: float) -> Cells:
        """log p(y | θ) of one number in every cell."""
        return np.asarray(self._log_density(y, **self.cells))

    def weights(self, total: Cells) -> Cells:
        """The share of the posterior in each cell, given ∑ₙ log p(yₙ | θ)."""
        return softmax(total + self.prior)


def weighted_quantiles(
    values: Cells, weights: Cells, shares: Sequence[float]
) -> Float[np.ndarray, " share"]:
    """The quantiles of values that have weights, on a line between the middles of
    their steps.

    Examples:
        >>> v, w = np.array([3.0, 1.0, 2.0]), np.array([0.25, 0.25, 0.5])
        >>> weighted_quantiles(v, w, [0.5]).tolist()
        [2.0]
    """
    order = np.argsort(values)
    share = weights[order]
    return np.interp(shares, np.cumsum(share) - 0.5 * share, values[order])
