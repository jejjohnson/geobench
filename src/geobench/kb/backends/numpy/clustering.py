"""Groups of points, written with NumPy and SciPy as the knowledge base's notation
states them: crowded regions linked by short steps, square cells, and how far two
groupings agree."""

from __future__ import annotations

import numpy as np
from jaxtyping import Bool, Float, Int, Shaped
from scipy import sparse, spatial


def density_clustering(
    points: Float[np.ndarray, "element coord"], radius: float, min_neighbours: int
) -> Int[np.ndarray, " element"]:
    """z_i, the crowded region each point is in, and −1 for a point in none (DBSCAN).

    x_i is a core point when |{ j : ‖x_i − x_j‖ ≤ ε }| ≥ m, itself counted; core points
    within ε of one another share a cluster, and a point near a core point joins it.

    Args:
        points: x_i   [length].
        radius: ε   [length].
        min_neighbours: m.

    Returns:
        The clusters, numbered by their first core point; a point near two clusters
        joins the earlier one.

    Examples:
        >>> x = np.array([[0.0], [1.0], [2.0], [9.0]])
        >>> density_clustering(x, 1.0, 3).tolist()
        [0, 0, 0, -1]
        >>> density_clustering(x, 1.0, 1).tolist()
        [0, 0, 0, 1]
    """
    count = len(points)
    pairs = spatial.cKDTree(points).query_pairs(radius, output_type="ndarray")
    # the point itself, then the others within ε
    neighbours = 1 + np.bincount(pairs.ravel(), minlength=count)
    core = neighbours >= min_neighbours
    linked = pairs[core[pairs].all(axis=1)]
    graph = sparse.coo_array((np.ones(len(linked)), linked.T), shape=(count, count))
    _, component = sparse.csgraph.connected_components(graph, directed=False)
    # clusters numbered by their first core point
    found, first = np.unique(component[core], return_index=True)
    number = np.full(count, count)
    number[found[np.argsort(first)]] = np.arange(found.size)
    label = np.where(core, number[component], count)
    # a border point joins the earliest cluster among its core neighbours
    for border, near in (pairs.T, pairs.T[::-1]):
        joins = ~core[border] & core[near]
        np.minimum.at(label, border[joins], number[component[near[joins]]])
    return np.where(label < count, label, -1)


def alone_as_its_own(
    labels: Int[np.ndarray, " element"],
) -> Int[np.ndarray, " element"]:
    """Every point in no cluster (−1) as a cluster of its own.

    Examples:
        >>> alone_as_its_own(np.array([0, -1, 0, -1])).tolist()
        [0, 1, 0, 2]
    """
    alone = labels < 0
    own = labels.max(initial=-1) + np.cumsum(alone)
    return np.where(alone, own, labels)


def square_cells(
    points: Float[np.ndarray, "element coord"], side: float, start: float
) -> Int[np.ndarray, " element"]:
    """The square cell each point falls in, z_i = ⌊(x_i − s) / a⌋, as one number.

    Args:
        points: x_i   [length].
        side: a, the side of a cell   [length].
        start: s, where the grid starts along every axis   [length].

    Examples:
        >>> square_cells(np.array([[0.1], [0.9], [1.1]]), 1.0, 0.0).tolist()
        [0, 0, 1]
    """
    cells = np.floor((points - start) / side).astype(int)
    return np.unique(cells, axis=0, return_inverse=True)[1].ravel()


def adjusted_rand_index(
    labels: Shaped[np.ndarray, " element"], truth: Shaped[np.ndarray, " element"]
) -> float:
    """How far two groupings agree on the pairs they join: 1 for all, 0 for chance.

    ARI = (S − E) / (½ (A + B) − E), with S = Σ_ij C(n_ij, 2) the pairs both join,
    A and B the pairs each joins, and E = A B / C(n, 2).

    References:
        Hubert and Arabie (1985), Journal of Classification 2, 193-218.

    Examples:
        >>> truth = np.array([0, 0, 1, 1])
        >>> adjusted_rand_index(np.array(["b", "b", "a", "a"]), truth)
        1.0
        >>> # S = 1, A = 1, B = 2 and E = 1/3
        >>> round(adjusted_rand_index(np.array([0, 0, 1, 2]), truth), 4)
        0.5714
    """

    def joined(counts: Int[np.ndarray, " group"]) -> float:
        return float(np.sum(counts * (counts - 1) / 2))

    if len(labels) < 2:
        # no pair to agree on
        return 1.0
    _, mine = np.unique(labels, return_inverse=True)
    _, theirs = np.unique(truth, return_inverse=True)
    both = np.unique(np.column_stack([mine, theirs]), axis=0, return_counts=True)[1]
    ours, named = joined(np.bincount(mine)), joined(np.bincount(theirs))
    chance = ours * named / joined(np.array([mine.size]))
    most = 0.5 * (ours + named)
    # neither joins any pair, or both join them all: the same grouping
    return 1.0 if most == chance else (joined(both) - chance) / (most - chance)


def share_recovered(
    labels: Shaped[np.ndarray, " element"],
    truth: Shaped[np.ndarray, " element"],
    judged: Bool[np.ndarray, " element"],
) -> float:
    """The share of the true groups of two points or more that a grouping finds whole.

    Such a group is found when its points share a label that no other point has, judged
    or not. Only the groups with a point judged count; NaN when there is none.

    Examples:
        >>> truth = np.array([0, 0, 1, 1, 2])
        >>> every = np.full(5, True)
        >>> share_recovered(np.array([5, 5, 6, 7, 8]), truth, every)
        0.5
        >>> # the last point spoils the second group, also when it is not judged itself
        >>> share_recovered(np.array([5, 5, 6, 6, 6]), truth, truth == 1)
        0.0
    """
    _, mine, size = np.unique(labels, return_inverse=True, return_counts=True)
    whole = [
        size[mine[members[0]]] == members.size and np.ptp(mine[members]) == 0
        for members in (np.flatnonzero(truth == name) for name in np.unique(truth))
        if members.size > 1 and judged[members].any()
    ]
    return float(np.mean(whole)) if whole else np.nan
