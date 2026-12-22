"""Predictions of numbers not yet seen: a straight-line fit, an interval sized from
held-out errors, and the scores of an interval and of a distribution."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from jaxtyping import Bool, Float, Int
from scipy import stats

from geobench.kb.backends.numpy.costs import ordinary_least_squares


def line_weights(
    features: Float[np.ndarray, "sample feature"],
    targets: Float[np.ndarray, " sample"],
) -> Float[np.ndarray, " weight"]:
    """β̂ = argmin_β ‖y − [1, X] β‖², the constant first.

    Examples:
        >>> x = np.array([[0.0], [1.0], [2.0]])
        >>> line_weights(x, 1.0 + 2.0 * x[:, 0]).round(6).tolist()
        [1.0, 2.0]
    """
    design = np.column_stack([np.ones(len(features)), features])
    return ordinary_least_squares(design, targets)


def linear_prediction(
    features: Float[np.ndarray, "sample feature"],
    targets: Float[np.ndarray, " sample"],
    queries: Float[np.ndarray, "query feature"],
) -> Float[np.ndarray, " query"]:
    """ŷ = [1, X_*] β̂, with β̂ = argmin_β ‖y − [1, X] β‖².

    Args:
        features: X, one row per sample.
        targets: y   [value].
        queries: X_*, the rows to predict at.

    Returns:
        ŷ   [value].

    Examples:
        >>> x = np.array([[0.0], [1.0], [2.0]])
        >>> line = linear_prediction(x, 1.0 + 2.0 * x[:, 0], np.array([[5.0]]))
        >>> line.round(6).tolist()
        [11.0]
    """
    weights = line_weights(features, targets)
    return np.column_stack([np.ones(len(queries)), queries]) @ weights


def normal_linear_prediction(
    features: Float[np.ndarray, "sample feature"],
    targets: Float[np.ndarray, " sample"],
    queries: Float[np.ndarray, "query feature"],
) -> tuple[Float[np.ndarray, " query"], Float[np.ndarray, " query"]]:
    """ŷ_* = x_*ᵀ β̂ and the variance of a new value there, s² (1 + x_*ᵀ (XᵀX)⁻¹ x_*).

    Args:
        features: Inputs of the samples, without a column of ones.
        targets: Observed targets   [value].
        queries: Inputs to predict at.

    Returns:
        The mean   [value] and the variance   [value²] of each query.

    Examples:
        Two readings at each of two places, the queries at one of them and between:

        >>> x = np.array([[-1.0], [-1.0], [1.0], [1.0]])
        >>> y = np.array([-1.0, 1.0, -1.0, 1.0])
        >>> mean, variance = normal_linear_prediction(x, y, np.array([[1.0], [0.0]]))
        >>> bool(np.allclose(mean, 0.0)), variance.round(6).tolist()
        (True, [3.0, 2.5])
    """
    mean = linear_prediction(features, targets, queries)
    misfit = targets - linear_prediction(features, targets, features)
    design = np.column_stack([np.ones(len(features)), features])
    new = np.column_stack([np.ones(len(queries)), queries])
    # XᵀX = RᵀR
    factor = np.linalg.qr(design, mode="r")
    leverage = np.sum(np.linalg.solve(factor.T, new.T) ** 2, axis=0)
    residual_variance = misfit @ misfit / (len(targets) - design.shape[1])
    return mean, residual_variance * (1.0 + leverage)


def split_conformal_interval(
    predicted: Float[np.ndarray, " element"],
    calibration_errors: Float[np.ndarray, " sample"],
    alpha: float,
) -> tuple[Float[np.ndarray, " element"], Float[np.ndarray, " element"]]:
    """ŷ ± q, q the ⌈(n + 1)(1 − α)⌉-th smallest of the held-out |e_i|.

    Args:
        predicted: ŷ   [value].
        calibration_errors: e, the errors on n held-out cases   [value].
        alpha: α, the share of new cases the interval may miss.

    Returns:
        The lower and the upper end; infinite when n is too small for the level.

    Examples:
        >>> errors = np.arange(1.0, 10.0)
        >>> lower, upper = split_conformal_interval(np.zeros(1), errors, 0.2)
        >>> lower.tolist(), upper.tolist()
        ([-8.0], [8.0])
        >>> split_conformal_interval(np.zeros(1), errors, 0.05)[1].tolist()
        [inf]
    """
    size = calibration_errors.size
    # rounded first: (9 + 1)(1 − 0.2) is a hair above 8 in floating point
    rank = math.ceil(round((size + 1) * (1.0 - alpha), 9))
    half_width = np.inf
    if rank <= size:
        half_width = np.sort(np.abs(calibration_errors))[rank - 1]
    return predicted - half_width, predicted + half_width


def interval_score(
    lower: Float[np.ndarray, " element"],
    upper: Float[np.ndarray, " element"],
    truth: Float[np.ndarray, " element"],
    alpha: float,
) -> Float[np.ndarray, " element"]:
    """S_α = (u − l) + (2 / α) (l − y)₊ + (2 / α) (y − u)₊, smaller is better.

    The width, and a penalty for each case outside. A narrower interval wins only if it
    still holds its cases.

    Args:
        lower: l   [value].
        upper: u   [value].
        truth: y   [value].
        alpha: α, the share of cases the interval may miss.

    References:
        Gneiting and Raftery (2007), J. Am. Stat. Assoc. 102, 359-378, eq. 43.

    Examples:
        >>> low, high = np.zeros(2), np.ones(2)
        >>> interval_score(low, high, np.array([0.5, 1.5]), 0.1).tolist()
        [1.0, 11.0]
    """
    below = np.maximum(lower - truth, 0.0)
    above = np.maximum(truth - upper, 0.0)
    return (upper - lower) + (2.0 / alpha) * (below + above)


def inside_normal_interval(
    misses: Float[np.ndarray, " case"],
    deviation: Float[np.ndarray, " case"],
    interval: float,
) -> Bool[np.ndarray, " case"]:
    """Whether |ŷ − y| ≤ Φ⁻¹(½ + p/2) σ, the central interval of a normal.

    Args:
        misses: ŷ − y   [value].
        deviation: σ of each case   [value].
        interval: p, the share the interval should hold.

    Examples:
        >>> misses, one = np.array([1.6, -1.7]), np.ones(2)
        >>> inside_normal_interval(misses, one, 0.9).tolist()
        [True, False]
    """
    return np.abs(misses) <= stats.norm.ppf(0.5 + interval / 2.0) * deviation


def midpoint_levels(count: int) -> Float[np.ndarray, " level"]:
    """p_k = (k − ½) / K, the levels ``quantile_crps`` takes its quantiles at.

    Examples:
        >>> midpoint_levels(2).tolist()
        [0.25, 0.75]
    """
    return (np.arange(count) + 0.5) / count


def quantile_crps(
    quantiles: Float[np.ndarray, "case level"], truth: Float[np.ndarray, " case"]
) -> Float[np.ndarray, " case"]:
    """CRPS = 2 ∫₀¹ (1{y < q_p} − p) (q_p − y) dp, over evenly spaced levels.

    The score of a whole distribution against one value, in the value's units, smaller
    is better. A value beyond a distribution's end costs its distance, where a log
    score would be infinite.

    Args:
        quantiles: q_p at the K levels of ``midpoint_levels``   [value].
        truth: y   [value].

    Returns:
        The score of each case   [value].

    Examples:
        >>> # a distribution that is one point scores the distance to it
        >>> quantile_crps(np.full((1, 4), 3.0), np.array([5.0])).tolist()
        [2.0]
    """
    levels = midpoint_levels(quantiles.shape[1])
    ahead = quantiles - np.expand_dims(truth, 1)
    return 2.0 * np.mean((ahead > 0.0) * ahead - levels * ahead, axis=1)


def blocked_cross_validation(
    row_losses: Callable[[Bool[np.ndarray, " sample"]], Float[np.ndarray, " held"]],
    block: Int[np.ndarray, " sample"],
) -> Float[np.ndarray, " block"]:
    """L_b = the mean loss on block b of the model fitted without it, for each block.

    The score of the knowledge base's entry is the mean of these over the blocks.

    Args:
        row_losses: Fits on the rows outside a mask, and gives the loss of each row in
            it.
        block: The block of each row.

    Returns:
        L_b, in the order of the block labels.

    Examples:
        The loss of guessing the mean of the other rows:

        >>> y = np.array([0.0, 0.0, 3.0])
        >>> def losses(held):
        ...     return (y[held] - np.mean(y[~held])) ** 2
        >>> blocked_cross_validation(losses, np.array([0, 0, 1])).tolist()
        [9.0, 9.0]
    """
    return np.array([np.mean(row_losses(block == label)) for label in np.unique(block)])
