"""k-means from a kernel matrix against k-means with real means, and groups whose answer is known. `python check.py`"""

import numpy as np
from groups import (
    descend,
    distances,
    draw,
    graph,
    kernel_kmeans,
    leading,
    mixture,
    named,
    normal,
    one_by_one,
    right,
    seas,
    spectral,
    start,
    to_means,
    vote,
)

from geobench.tutorials.graphs import pieces


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2)) + 3 * rng.integers(0, 2, (200, 2))
    # with the dot product, the distances to the means are the ones that we get from the means themselves
    a = start(X @ X.T, 4, rng)
    means = np.stack([X[a == c].mean(0) for c in range(4)])
    assert np.allclose(to_means(X @ X.T, a, 4), distances(X, means) ** 2)
    # so the groups are those of Lloyd's algorithm, and the sum never grows
    found, total = descend(X @ X.T, a, 4)
    for _ in range(300):
        a = (distances(X, np.stack([X[a == c].mean(0) for c in range(4)])) ** 2).argmin(
            1
        )
    assert np.array_equal(a, found)
    sums = [
        descend(X @ X.T, start(X @ X.T, 4, np.random.default_rng(1)), 4, most)[1]
        for most in range(1, 12)
    ]
    assert (np.diff(sums) < 1e-9).all()
    # the sum is the trace less what the groups reach
    K, Z = X @ X.T, np.eye(4)[found] / np.sqrt(np.bincount(found))
    assert (
        np.isclose(total, np.trace(K) - np.trace(Z.T @ K @ Z))
        and np.trace(Z.T @ K @ Z) <= leading(K)[0][:4].sum() + 1e-9
    )
    # moving one sample at a time never makes it worse, and the diagonal of the kernel doesn't matter
    moved = one_by_one(K, found, 4, np.random.default_rng(2))
    assert to_means(K, moved, 4)[np.arange(200), moved].sum() <= total + 1e-9
    assert np.array_equal(
        one_by_one(K + 5 * np.eye(200), found, 4, np.random.default_rng(2)), moved
    )
    # two rings: a graph finds them, k-means can't
    t, ring = rng.uniform(0, 2 * np.pi, 400), np.repeat([0, 1], 200)
    R = np.c_[np.cos(t), np.sin(t)] * (1 + 2 * ring)[:, None] + 0.05 * rng.normal(
        size=(400, 2)
    )
    W = graph(distances(R, R), 10)
    values, U = leading(normal(W))
    assert (
        right(spectral(U, 2, rng), ring) == 1
        and right(kernel_kmeans(R @ R.T, 2, rng)[0], ring) < 0.8
    )
    assert (values > 1 - 1e-9).sum() == pieces(W)
    # names don't matter, and a mixture finds two long groups side by side
    assert right(
        np.array([2, 2, 0, 1]), np.array([0, 0, 1, 2])
    ) == 1 and np.array_equal(
        named(np.array([2, 2, 0, 1]), np.array([0, 0, 1, 2])), [0, 0, 1, 2]
    )
    B = rng.normal(size=(400, 2)) * [10, 0.5] + np.c_[np.zeros(400), 6 * ring]
    assert right(mixture(B / B.std(0), 2, rng), ring) > 0.98
    assert np.array_equal(vote(R, ring, R + 0.001, 5), ring)
    d = seas()
    X, sea = draw(d, np.full(len(d["sea"]), True), 300, rng)
    assert (
        X.shape == (300, 2)
        and np.bincount(sea).tolist() == [100, 100, 100]
        and X[sea == 2, 0].min() > X[sea == 0, 0].max()
    )
    print("fine")
