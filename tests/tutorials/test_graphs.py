"""The tutorials' graphs of neighbours, against SciPy."""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial.distance import cdist

from geobench.tutorials.graphs import distances, graph, pieces


def test_distances_are_scipys() -> None:
    rng = np.random.default_rng(0)
    first, second = rng.normal(size=(5, 3)), rng.normal(size=(7, 3))
    np.testing.assert_allclose(
        distances(first, second), cdist(first, second), atol=1e-12
    )


def test_a_graph_joins_each_row_to_its_nearest_ones() -> None:
    rows = np.random.default_rng(1).normal(size=(30, 2))
    weights = graph(distances(rows, rows), 4)
    np.testing.assert_array_equal(weights, weights.T)
    assert np.diag(weights).sum() == 0
    for row, joined in zip(cdist(rows, rows), weights, strict=True):
        assert joined[np.argsort(row)[1:5]].all()


def test_pieces_are_the_connected_components() -> None:
    rng = np.random.default_rng(2)
    rows = np.r_[rng.normal(size=(20, 2)), rng.normal(size=(20, 2)) + 50]
    weights = graph(distances(rows, rows), 3)
    assert pieces(weights) == connected_components(weights)[0] >= 2
