"""Kernel CCA against the textbook, and against the pairs that we put in. `python check.py`"""

import numpy as np
from pair import correlation, months, near, shared

from geobench.tutorials.kernels import typical_distance


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    N = 400
    X, Y = rng.normal(size=(N, 3)), rng.normal(size=(N, 4))
    Y[:, 0] = X[:, 0] + 0.5 * rng.normal(size=N)
    X0, Y0 = X - X.mean(0), Y - Y.mean(0)
    # without a penalty and without a length it is the CCA of the textbook, for the old rows and for new ones
    a, b = near(X, None), near(Y, None)
    assert len(a.values) == 3 and len(b.values) == 4
    u, v, found = shared(a, b, 0.0, 3)
    root = lambda A: np.linalg.inv(np.linalg.cholesky(A.T @ A)).T
    _, book, _ = np.linalg.svd((X0 @ root(X0)).T @ (Y0 @ root(Y0)))
    assert np.allclose(found, book) and np.allclose(
        correlation(a.scores @ u, b.scores @ v), book
    )
    assert np.allclose(a(X[:5]) @ u, a.scores[:5] @ u)
    # with a kernel it solves the penalised problem of the page: α'(K² + εK)α = 1, and αₓ'KₓKᵧαᵧ is the correlation
    a, b, penalty = near(X, 1.5), near(Y, 1.5), 0.03
    u, v, found = shared(a, b, penalty, 2)
    H = np.eye(N) - 1 / N
    Kx, Ky = (
        H
        @ np.exp(
            -((A[:, None] - A) ** 2).sum(-1) / (2 * (1.5 * typical_distance(A)) ** 2)
        )
        @ H
        for A in (X, Y)
    )
    ax, ay = a.U / np.sqrt(a.values) @ u, b.U / np.sqrt(b.values) @ v
    assert np.allclose(
        ax.T @ (Kx @ Kx + penalty * a.values[0] * Kx) @ ax, np.eye(2), atol=1e-6
    )
    assert np.allclose(ax.T @ Kx @ Ky @ ay, np.diag(found), atol=1e-6)
    # a parabola: the linear one misses it, the kernel finds it, also in new rows
    x = rng.normal(size=(2 * N, 1))
    y = np.c_[x[:, 0] ** 2, rng.normal(size=2 * N)] + 0.1 * rng.normal(size=(2 * N, 2))
    new = {}
    for length in (None, 1.0):
        a, b = near(x[:N], length), near(y[:N], length)
        u, v, _ = shared(a, b, 0.01, 1)
        new[length] = correlation(a(x[N:]) @ u, b(y[N:]) @ v)[0]
    assert new[None] < 0.3 and new[1.0] > 0.9
    d = months()
    learn = d["year"] < 2005
    assert (
        abs(d["sea"]["X"][learn & (d["month"] == 3)].mean(0)).max() < 1e-9
        and len(d["year"]) == 564
    )
    print("fine")
