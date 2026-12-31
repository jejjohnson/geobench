"""How large the errors are and whether the stated ones are right: over all readings, by
cell of a map and by layer of a profile."""

from __future__ import annotations

import dataclasses

import numpy as np
from jaxtyping import Float
from scipy import stats

from geobench.kb.backends.numpy.prediction import inside_normal_interval


Values = Float[np.ndarray, "..."]


def share_inside(
    standardised: Values, shares: Float[np.ndarray, " share"]
) -> Float[np.ndarray, " share"]:
    """P̂(p) = mean 1{|zᵢ| ≤ Φ⁻¹(½ + p/2)}, how much a central interval of share p holds.

    An honest method gives P̂(p) = p. Missing values are left out.

    Args:
        standardised: z = (ŷ − y) / σ, of any shape.
        shares: p, the shares the intervals state.

    Examples:
        >>> share_inside(np.array([0.1, -1.0, 2.0, np.nan]), np.array([0.5, 0.9]))
        array([0.33333333, 0.66666667])
    """
    sizes = np.sort(np.abs(standardised[np.isfinite(standardised)]))
    # Φ⁻¹(½ + p/2)
    half_widths = stats.norm.ppf(0.5 + np.asarray(shares) / 2)
    return np.searchsorted(sizes, half_widths, side="right") / sizes.size


def rmse_by_cell(
    longitudes: Float[np.ndarray, " reading"],
    latitudes: Float[np.ndarray, " reading"],
    errors: Float[np.ndarray, " reading"],
    longitude_edges: Float[np.ndarray, " x+1"],
    latitude_edges: Float[np.ndarray, " y+1"],
    fewest: int = 30,
) -> Float[np.ndarray, "y x"]:
    """RMSE of the readings in each cell, NaN in a cell with fewer than `fewest`.

    Examples:
        >>> two = np.array([0.5, 0.5])
        >>> edges = np.array([0.0, 1.0, 2.0])
        >>> rmse_by_cell(two, two, np.array([3.0, -3.0]), edges, edges, fewest=2)
        array([[ 3., nan],
               [nan, nan]])
    """
    edges = [latitude_edges, longitude_edges]
    squares, _, _ = np.histogram2d(latitudes, longitudes, edges, weights=errors**2)
    count, _, _ = np.histogram2d(latitudes, longitudes, edges)
    rmse = np.sqrt(squares / np.maximum(count, 1))
    return np.where(count >= fewest, rmse, np.nan)


@dataclasses.dataclass(frozen=True)
class LayerScores:
    """The scores of a method in each layer of depth, NaN where nothing was read.

    Args:
        rmse: The root mean square error   [value].
        stated: The root mean square of the stated standard deviation   [value].
        inside: The share of the readings inside the interval.
    """

    rmse: Float[np.ndarray, " layer"]
    stated: Float[np.ndarray, " layer"]
    inside: Float[np.ndarray, " layer"]


def scores_by_layer(
    depths: Float[np.ndarray, " reading"],
    errors: Float[np.ndarray, "... reading"],
    deviations: Float[np.ndarray, "... reading"],
    edges: Float[np.ndarray, " layer+1"],
    interval: float = 0.9,
) -> LayerScores:
    """The true error, the stated one and the share inside, layer by layer.

    Args:
        depths: Where each reading was taken   [m or dbar].
        errors: ŷ − y; leading axes, such as repeated draws, are pooled   [value].
        deviations: σ, the standard deviation stated for a reading   [value].
        edges: The layers' limits, increasing; a reading on one is in the layer below.
        interval: p, the share the central interval should hold.

    Examples:
        >>> found = scores_by_layer(
        ...     np.array([1.0, 2.0, 60.0]), np.array([3.0, -3.0, 1.0]), np.ones(3),
        ...     np.array([0.0, 50.0, 100.0]),
        ... )
        >>> found.rmse.tolist(), found.inside.tolist()
        ([3.0, 1.0], [0.0, 1.0])
    """
    layer = np.digitize(depths, edges) - 1
    scores = np.full((3, len(edges) - 1), np.nan)
    for index in range(len(edges) - 1):
        here = layer == index
        if not here.any():
            continue
        error, deviation = errors[..., here], deviations[..., here]
        scores[:, index] = (
            np.sqrt(np.mean(error**2)),
            np.sqrt(np.mean(deviation**2)),
            np.mean(inside_normal_interval(error, deviation, interval)),
        )
    return LayerScores(*scores)
