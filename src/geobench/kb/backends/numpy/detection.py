"""The two plume tests, written in NumPy as the knowledge base's notation states
them.
"""

from __future__ import annotations

import functools

import einx
import numpy as np
from jaxtyping import Float
from scipy import ndimage, stats


def background_scores(
    field: Float[np.ndarray, "along cross"],
) -> Float[np.ndarray, "along cross"]:
    """The field in background standard deviations above its median.

    s = (a − median(a)) / σ,  σ = 1.4826 · median(|a − median(a)|)
    """
    centre = np.median(field)
    # σ = 1.4826 · MAD: a scale that a plume in a few cells barely moves
    background_scale = 1.4826 * np.median(np.abs(field - centre))
    # s = (a − median(a)) / σ
    return (field - centre) / background_scale


def peak_exceedance_test(
    field: Float[np.ndarray, "along cross"], false_alarm_rate: float
) -> bool:
    """Whether the largest value is above the threshold for the whole field.

    d = [max_i s_i > z],  z = Φ⁻¹((1 − α)^(1/N))

    Algorithm:
        1. Express the field in background standard deviations.
        2. Set z so that the largest of N independent standard normal values is
           above it with probability α.
        3. Compare the largest value with z.

    Args:
        field: a, the retrieved field.
        false_alarm_rate: α, the share of empty fields that may give "yes".

    Returns:
        The decision d.

    Examples:
        One cell far above the noise is detected; noise alone is not:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> noise = rng.standard_normal((50, 50))
        >>> peak_exceedance_test(noise, 0.01)
        False
        >>> noise[10, 10] = 8.0
        >>> peak_exceedance_test(noise, 0.01)
        True
    """
    scores = background_scores(field)
    # z = Φ⁻¹((1 − α)^(1/N))
    per_cell_level = (1.0 - false_alarm_rate) ** (1.0 / scores.size)
    threshold = stats.norm.ppf(per_cell_level)
    return bool(scores.max() > threshold)


def largest_group_size(field: Float[np.ndarray, "along cross"], k: float) -> int:
    """Number of cells in the largest group of touching cells above k σ.

    max_g |g| over the connected groups g of {i : s_i > k}; cells touch over edges.
    """
    labels, count = ndimage.label(background_scores(field) > k)
    if count == 0:
        return 0
    sizes = np.bincount(einx.id("along cross -> (along cross)", labels))
    # label 0 is the background
    return int(sizes[1:].max())


@functools.cache
def null_size_limit(
    shape: tuple[int, int], k: float, false_alarm_rate: float, draws: int
) -> int:
    """Size the largest group stays at or below in a share 1 − α of noise fields.

    n* = the (1 − α) quantile of max_g |g| over ``draws`` fields of white noise.

    The noise fields have their own fixed seed, apart from the scenes' seeds.
    """
    rng = np.random.default_rng(20261208)
    sizes = [largest_group_size(rng.standard_normal(shape), k) for _ in range(draws)]
    # n* = (1 − α) quantile, rounded up so that the rate is at most α
    return int(np.ceil(np.quantile(sizes, 1.0 - false_alarm_rate)))


def connected_excess_test(
    field: Float[np.ndarray, "along cross"],
    false_alarm_rate: float,
    k: float = 2.0,
    draws: int = 200,
) -> bool:
    """Whether the largest group of cells above k σ is larger than noise makes it.

    d = [max_g |g| > n*]

    Algorithm:
        1. Mark the cells above k background standard deviations.
        2. Find the largest group of marked cells that touch.
        3. Compare its size with n*, the limit from ``draws`` simulated noise fields
           of the same shape.

    Args:
        field: a, the retrieved field.
        false_alarm_rate: α, the share of empty fields that may give "yes".
        k: Threshold in background standard deviations.
        draws: Number S of noise fields behind the limit.

    Returns:
        The decision d.

    Examples:
        A line of twelve cells at three standard deviations is detected, though no
        single cell would pass the peak test:

        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> field = rng.standard_normal((50, 50))
        >>> connected_excess_test(field, 0.01)
        False
        >>> field[20, 10:22] = 3.0
        >>> connected_excess_test(field, 0.01), peak_exceedance_test(field, 0.01)
        (True, False)
    """
    limit = null_size_limit(field.shape, k, false_alarm_rate, draws)
    return largest_group_size(field, k) > limit
