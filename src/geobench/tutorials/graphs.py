"""Graphs of neighbours, as the tutorials write them: dense, and in NumPy."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from geobench.tutorials.kernels import squared_distances


if TYPE_CHECKING:
    from jaxtyping import Float

    Rows = Float[np.ndarray, "row feature"]
    Square = Float[np.ndarray, "row row"]


def distances(first: Rows, second: Rows) -> Float[np.ndarray, "row col"]:
    """‖aᵢ − bⱼ‖, between two sets of rows.

    Examples:
        >>> distances(np.zeros((1, 2)), np.array([[3.0, 4.0]])).tolist()
        [[5.0]]
    """
    return np.sqrt(squared_distances(first, second))


def graph(apart: Square, neighbours: int) -> Square:
    """1 where one of two rows is among the nearest of the other, else 0.

    Args:
        apart: The distances between all rows.
        neighbours: How many of the nearest rows each row is joined to.

    Examples:
        >>> line = np.array([[0.0], [1.0], [3.0]])
        >>> graph(distances(line, line), 1).tolist()
        [[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]
    """
    apart = apart + np.diag(np.full(len(apart), np.inf))
    weights = np.zeros_like(apart)
    nearest = np.argsort(apart, 1, kind="stable")[:, :neighbours]
    np.put_along_axis(weights, nearest, 1, 1)
    return np.maximum(weights, weights.T)


def pieces(weights: Square) -> int:
    """How many parts of the graph no edge connects: the zero eigenvalues of D − W.

    Examples:
        >>> pieces(np.zeros((3, 3)))
        3
    """
    laplacian = np.diag(weights.sum(1)) - weights
    return int((np.linalg.eigvalsh(laplacian) < 1e-9).sum())
