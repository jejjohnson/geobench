"""What a sum of log-likelihoods is worth when its parts saw the same years."""

from __future__ import annotations

import numpy as np


def shared_evidence_worth(
    total: np.ndarray, by_year: np.ndarray, step: float
) -> np.ndarray:
    """The factor that gives a sum over places that share their storms its honest width.

    Near the top of the summed curve this is its curvature over the sum of the squared
    slopes of the years, κ = −∂²ℓ / Σₙ (gₙ − ḡ)² (Chandler and Bate, 2007). Places
    that are strangers have a factor of about 1, and C copies of one place 1 / C.

    Args:
        total: the summed log-likelihood on an even grid of the parameter, (row, grid).
        by_year: the part of each year in the same sum, (row, grid, year).
        step: the gap of the grid.

    Returns:
        The factor to multiply each row of `total` with, (row,). A curve whose top is
        at an end of the grid is read one point further in.
    """
    k = np.clip(total.argmax(-1), 1, total.shape[-1] - 2)
    c = np.arange(len(total))
    bend = -(total[c, k + 1] - 2 * total[c, k] + total[c, k - 1]) / step**2
    slope = (by_year[c, k + 1] - by_year[c, k - 1]) / (2 * step)  # (row, year)
    slope = slope - slope.mean(-1, keepdims=True)
    return bend / (slope**2).sum(-1)
