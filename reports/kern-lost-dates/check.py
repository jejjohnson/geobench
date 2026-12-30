"""The graph's coordinates against the textbook, and on points along a curve. `python check.py`"""

import numpy as np
from order import eddy, eigenmap, linear, ranks

from geobench.tutorials.graphs import distances, graph, pieces
from geobench.tutorials.kernels import KernelComponents


if __name__ == "__main__":
    # a chain: its smoothest functions are cosines, and its Laplacian is known by hand
    x = np.arange(12.0)[:, None]
    W = graph(distances(x, x), 1)
    assert pieces(graph(distances(x * 1.0, x), 2)) == 1 and W.sum() >= 12
    W = (distances(x, x) == 1).astype(float)
    L = np.diag(W.sum(1)) - W
    assert np.allclose(
        np.linalg.eigvalsh(L), 2 - 2 * np.cos(np.pi * np.arange(12) / 12)
    )
    # an eigenmap solves L v = λ D v
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 3))
    W = graph(distances(X, X), 6)
    assert (
        np.array_equal(W, W.T)
        and (W.sum(1) >= 6).all()
        and not W.diagonal().any()
        and pieces(W) == 1
    )
    values, V = eigenmap(W, 3)
    D = np.diag(W.sum(1))
    assert np.allclose((D - W) @ V, D @ V * values) and values[0] > 1e-6
    # a linear projection can't be smoother than the best function of all, and with all functions free it is that one
    Z = KernelComponents(X, 3).scores
    v = Z @ linear(Z, W)[:, 0]
    v = v - W.sum(1) @ v / W.sum()
    assert v @ (D - W) @ v / (v @ D @ v) >= values[0]
    free = np.eye(60)[:, 1:]
    assert np.isclose(abs(np.corrcoef(free @ linear(free, W)[:, 0], V[:, 0])[0, 1]), 1)
    # shuffled points on a spiral, one step apart: the graph finds their order, and PCA doesn't
    t = np.linspace(1, 4, 150) * np.pi
    s = rng.permutation(150)
    X = np.c_[t * np.cos(t), t * np.sin(t)][s]
    assert (
        ranks(eigenmap(graph(distances(X, X), 4))[1][:, 0], t[s]) > 0.999
        and ranks(KernelComponents(X, 1).scores[:, 0], t[s]) < 0.6
    )
    # two groups that nothing joins
    assert pieces(graph(distances(np.r_[X, X + 100], np.r_[X, X + 100]), 4)) >= 2
    day, X, good = eddy("2020")
    assert len(day) == len(X) and good.sum() == X.shape[1] and (np.diff(day) > 0).all()
    print("fine")
