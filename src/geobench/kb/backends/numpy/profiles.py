"""Curves through the levels of a profile, and the inputs of a polynomial fit."""

from __future__ import annotations

import itertools

import numpy as np
from jaxtyping import Float
from scipy import interpolate


def cubic_spline_interpolation(
    positions: Float[np.ndarray, " element"],
    values: Float[np.ndarray, " element"],
    queries: Float[np.ndarray, " query"],
) -> Float[np.ndarray, " query"]:
    """The natural cubic spline through (x_i, f_i), its second derivative 0 at the ends.

    h_{i−1} M_{i−1} + 2 (h_{i−1} + h_i) M_i + h_i M_{i+1}
        = 6 ((f_{i+1} − f_i) / h_i − (f_i − f_{i−1}) / h_{i−1}),  M_1 = M_N = 0

    Args:
        positions: x, increasing   [coordinate].
        values: f   [value].
        queries: q   [coordinate].

    Returns:
        The curve at each query   [value].

    Examples:
        Halfway between 0 and a peak of 1, the curve stands above the straight line:

        >>> x, f = np.array([0.0, 1.0, 2.0]), np.array([0.0, 1.0, 0.0])
        >>> cubic_spline_interpolation(x, f, np.array([0.5, 1.0])).tolist()
        [0.6875, 1.0]
    """
    curve = interpolate.CubicSpline(positions, values, bc_type="natural")
    return curve(queries)


def monotone_interpolation(
    positions: Float[np.ndarray, " element"],
    values: Float[np.ndarray, " element"],
    queries: Float[np.ndarray, " query"],
) -> Float[np.ndarray, " query"]:
    """A cubic piece between each pair, its slopes held back so that the curve never
    leaves the two values around it (Fritsch and Butland, 1984).

    Args:
        positions: x, increasing   [coordinate].
        values: f   [value].
        queries: q, between the first position and the last   [coordinate].

    Returns:
        The curve at each query   [value].

    Examples:
        After a jump it stays flat, where a natural spline would swing past it:

        >>> x, f = np.arange(4.0), np.array([0.0, 0.0, 1.0, 1.0])
        >>> monotone_interpolation(x, f, np.array([0.5, 2.5])).tolist()
        [0.0, 1.0]
        >>> cubic_spline_interpolation(x, f, np.array([0.5, 2.5])).round(3).tolist()
        [-0.075, 1.075]
    """
    return interpolate.PchipInterpolator(positions, values)(queries)


def polynomial_features(
    features: Float[np.ndarray, "sample feature"], degree: int
) -> Float[np.ndarray, "sample term"]:
    """Every product of the features up to a degree, without the constant.

    Examples:
        x, y, then x², xy, y²:

        >>> polynomial_features(np.array([[2.0, 3.0]]), 2).tolist()
        [[2.0, 3.0, 4.0, 6.0, 9.0]]
    """
    columns = range(features.shape[1])
    terms = [
        np.prod(features[:, list(chosen)], axis=1)
        for size in range(1, degree + 1)
        for chosen in itertools.combinations_with_replacement(columns, size)
    ]
    return np.column_stack(terms)
