"""Filling the gaps of a field observed on some days and cells, and estimating the
error of the fill, written in NumPy as the knowledge base's notation states them.
"""

from __future__ import annotations

import functools
from collections.abc import Callable

import numpy as np
from jaxtyping import Bool, Float


Refill = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _low_rank(
    field: Float[np.ndarray, "time cell"], modes: int
) -> Float[np.ndarray, "time cell"]:
    # U_r S_r V_rᵀ = U_r U_rᵀ X, U_r the leading eigenvectors of X Xᵀ: on days by days,
    # ten times faster than the SVD of a record with far more cells than days
    if field.shape[0] > field.shape[1]:
        return _low_rank(field.T, modes).T
    _, vectors = np.linalg.eigh(field @ field.T)
    leading = vectors[:, -modes:]
    return leading @ (leading.T @ field)


def eof_reconstruction(
    values: Float[np.ndarray, "time cell"],
    observed: Bool[np.ndarray, "time cell"],
    modes: int,
    iterations: int,
    tolerance: float,
) -> Float[np.ndarray, "time cell"]:
    """X⁽ᵏ⁺¹⁾ = M ⊙ X + (1 − M) ⊙ U_r S_r V_rᵀ, U_r S_r V_rᵀ the rank-r SVD of X⁽ᵏ⁾.

    Algorithm:
        1. Remove the mean of the observed values and start the gaps at zero.
        2. Repeat up to I times: take the rank-r truncated SVD of the filled matrix
           and put its values in the gaps; stop when the gaps change by less than the
           tolerance, relative to the observed values' spread.
        3. Add the mean back.

    Args:
        values: X, the field, with anything where it was not observed.
        observed: M, true where it was.
        modes: r, the number of modes kept.
        iterations: I, the most passes.
        tolerance: The relative change of the gaps at which to stop.

    Returns:
        The field with its gaps filled; observed values unchanged.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> truth = np.outer(rng.standard_normal(20), rng.standard_normal(30))
        >>> seen = rng.random((20, 30)) > 0.3
        >>> filled = eof_reconstruction(np.where(seen, truth, 0.0), seen, 1, 50, 1e-6)
        >>> bool(np.allclose(filled[seen], truth[seen]))
        True
        >>> gap_error = np.sqrt(np.mean((filled - truth)[~seen] ** 2))
        >>> bool(gap_error < 0.1 * np.std(truth))
        True
    """
    mean = np.mean(values[observed])
    spread = np.std(values[observed])
    filled = np.where(observed, values - mean, 0.0)
    for _ in range(iterations):
        low_rank = _low_rank(filled, modes)
        change = np.sqrt(np.mean((low_rank[~observed] - filled[~observed]) ** 2))
        filled = np.where(observed, filled, low_rank)
        if change < tolerance * spread:
            break
    return filled + mean


def _held_out_error(
    values: np.ndarray, observed: np.ndarray, held: np.ndarray, refill: Refill
) -> tuple[float, int]:
    # Σ (x̂ − x)² over the held cells, and their number
    refilled = refill(values, observed & ~held)
    residual = refilled[held] - values[held]
    return float(np.sum(residual**2)), int(held.sum())


def clouds_of_later_days(
    observed: Bool[np.ndarray, "time cell"], shift: int
) -> Bool[np.ndarray, "time cell"]:
    """The observed cells of each day that are hidden ``shift`` days later, the first
    days following the last.

    Examples:
        >>> seen = np.array([[True, True], [True, False], [True, True]])
        >>> clouds_of_later_days(seen, 1).tolist()
        [[False, True], [False, False], [False, False]]
    """
    return observed & np.roll(~observed, -shift, axis=0)


def cloud_shaped_holdout(
    values: Float[np.ndarray, "time cell"],
    observed: Bool[np.ndarray, "time cell"],
    refill: Refill,
    share: float,
    repeats: int,
    rng: np.random.Generator,
) -> float:
    """ε² = (1/|H|) Σ_{(t,c) ∈ H} (x̂_{t,c} − x_{t,c})², H the clouds of other days.

    H lays the cloud masks of other days on observed values, day by day in a random
    order, until it holds a share of the observed values; R such masks, each refilled
    without its held values, the squared errors pooled.

    Algorithm:
        1. For repeat k: visit the days in a random order, and on day t hold the
           observed cells that are cloudy on day t + k (np.roll by k along time).
        2. Stop adding days once the held cells reach the share of the observed ones.
        3. Refill without the held cells, and pool the squared errors there.

    Args:
        values: x, the field.
        observed: Where it was observed.
        refill: The gap filler, called with the values and the cells it may see.
        share: The share of the observed values held out in each repeat.
        repeats: R, the number of masks.
        rng: The generator of the order of the days.

    Returns:
        ε, the estimated error of a fill where clouds were   [value].

    Examples:
        >>> seen = np.array([[True, False], [True, True], [False, True]])
        >>> def mean_fill(values, visible):
        ...     return np.where(visible, values, values[visible].mean())
        >>> values = np.array([[1.0, 0.0], [3.0, 5.0], [0.0, 7.0]])
        >>> rng = np.random.default_rng(0)
        >>> bool(cloud_shaped_holdout(values, seen, mean_fill, 1.0, 1, rng) > 0)
        True
    """
    days = observed.shape[0]
    wanted = share * observed.sum()
    squared, count = 0.0, 0
    for shift in range(1, repeats + 1):
        # the clouds of day t + k, on the observed cells of day t
        clouds_elsewhere = clouds_of_later_days(observed, shift)
        held = np.zeros_like(observed)
        for day in rng.permutation(days):
            if held.sum() >= wanted:
                break
            held[day] = clouds_elsewhere[day]
        if not held.any():
            continue
        found, number = _held_out_error(values, observed, held, refill)
        squared += found
        count += number
    return float(np.sqrt(squared / count))


def random_holdout(
    values: Float[np.ndarray, "time cell"],
    observed: Bool[np.ndarray, "time cell"],
    refill: Refill,
    share: float,
    repeats: int,
    rng: np.random.Generator,
) -> float:
    """ε² = (1/|H|) Σ_{(t,c) ∈ H} (x̂_{t,c} − x_{t,c})², H drawn at random.

    H is a share of the observed values, drawn R times, the squared errors pooled.

    Examples:
        >>> values = np.arange(12.0).reshape(3, 4)
        >>> seen = np.ones((3, 4), dtype=bool)
        >>> def exact(values, visible):
        ...     return values
        >>> random_holdout(values, seen, exact, 0.5, 2, np.random.default_rng(0))
        0.0
    """
    squared, count = 0.0, 0
    for _ in range(repeats):
        held = observed & (rng.random(observed.shape) < share)
        if not held.any():
            continue
        found, number = _held_out_error(values, observed, held, refill)
        squared += found
        count += number
    return float(np.sqrt(squared / count))


def fill_by_patterns(
    values: Float[np.ndarray, "time cell"],
    observed: Bool[np.ndarray, "time cell"],
    modes: list[int],
    iterations: int,
    tolerance: float,
    share: float,
    repeats: int,
    rng: np.random.Generator,
) -> tuple[Float[np.ndarray, "time cell"], int]:
    """Fill the gaps of a season with its leading patterns, as many as best predict
    values hidden under the clouds of other days.

    Args:
        values: The maps; a value that was not observed is never read.
        observed: Where the sky was clear.
        modes: The numbers of patterns to choose from; one number is not chosen.
        iterations: The most passes of the reconstruction.
        tolerance: The relative change of the gaps at which to stop.
        share: The share of the clear values hidden to choose.
        repeats: How many times they are hidden.
        rng: The generator of the order of the days in the holdout.

    Returns:
        The filled maps, and how many patterns filled them.
    """
    known = np.where(observed, values, 0.0)
    # each cell's departure from the mean of its own clear days, zero if it had none
    mean = known.sum(axis=0) / np.maximum(observed.sum(axis=0), 1)
    departures = np.where(observed, values - mean, 0.0)

    def refill(count: int) -> Refill:
        return functools.partial(
            eof_reconstruction,
            modes=count,
            iterations=iterations,
            tolerance=tolerance,
        )

    chosen = modes[0]
    if len(modes) > 1:
        # the same hidden cells for every number of patterns
        seed = int(rng.integers(2**32))
        errors = [
            cloud_shaped_holdout(
                departures,
                observed,
                refill(count),
                share,
                repeats,
                np.random.default_rng(seed),
            )
            for count in modes
        ]
        chosen = modes[int(np.argmin(errors))]
    return refill(chosen)(departures, observed) + mean, chosen


def cut_holes(
    shape: tuple[int, int, int],
    count: int,
    side: int,
    days: int,
    rng: np.random.Generator,
) -> Bool[np.ndarray, "time y x"]:
    """Where a season is hidden: square blocks, each for some days in a row, at places
    and days drawn at random.

    Examples:
        >>> holes = cut_holes((9, 5, 5), 1, 2, 3, np.random.default_rng(0))
        >>> int(holes.sum())
        12
    """
    hidden = np.zeros(shape, bool)
    for _ in range(count):
        lengths = (days, side, side)
        corner = [
            int(rng.integers(size - length + 1))
            for size, length in zip(shape, lengths, strict=True)
        ]
        block = tuple(
            slice(at, at + length) for at, length in zip(corner, lengths, strict=True)
        )
        hidden[block] = True
    return hidden
