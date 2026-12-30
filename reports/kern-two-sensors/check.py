"""The shared kernel against what the theory says. `python check.py`"""

import numpy as np
from sensors import (
    NAMES,
    as_inputs,
    cruise,
    kernel,
    misfit,
    settings,
    straight,
    together,
)
from scipy.stats import multivariate_normal


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 300, (40, 3))
    seen, new = np.arange(40) < 30, np.arange(40) >= 30
    L = rng.normal(size=(3, 3))
    B, lengths = L @ L.T + 0.1 * np.eye(3), (150.0, 80.0)
    K = kernel(X, X, lengths)
    d = np.linalg.norm((X[3] - X[8]) / [150, 150, 80]) * 3**0.5
    assert np.isclose(K[3, 8], (1 + d) * np.exp(-d))
    Z = rng.normal(size=(40, 3))
    # the same places, and noise that is shared like the signal: the other outputs cancel, whatever B is
    k, c = kernel(X[new], X[seen], lengths), 0.2
    A = np.kron(B, K[np.ix_(seen, seen)] + c * np.eye(30))
    shared = np.kron(B[[2]], k) @ np.linalg.solve(A, Z[seen].T.ravel())
    alone = k @ np.linalg.solve(K[np.ix_(seen, seen)] + c * np.eye(30), Z[seen, 2])
    assert np.allclose(shared, alone)
    # with noise of its own for each output they don't cancel, and `together` is the textbook formula
    noise = np.array([0.1, 0.2, 0.3])
    A = np.kron(B, K[np.ix_(seen, seen)]) + np.kron(np.diag(noise), np.eye(30))
    slow = np.kron(B[[2]], k) @ np.linalg.solve(A, Z[seen].T.ravel())
    assert np.allclose(together(X, Z, [seen] * 3, new, 2, (lengths, B, noise)), slow)
    assert not np.allclose(slow, alone, atol=0.05)
    # outputs that have nothing in common don't change each other
    apart = np.diag([1.0, 2.0, 3.0])
    assert np.allclose(
        together(
            X, Z, [seen | True, seen | True, seen], new, 2, (lengths, apart, noise)
        ),
        together(X, Z[:, [2]], [seen], new, 0, (lengths, apart[2:, 2:], noise[2:])),
    )
    # the score is the density of a Gaussian
    v = np.r_[np.log([150, 80]), L[np.tril_indices(3)], np.log(noise)]
    o = np.repeat(np.arange(3), 30)
    A = np.kron(np.tril(L) @ np.tril(L).T, K[np.ix_(seen, seen)]) + np.kron(
        np.diag(noise), np.eye(30)
    )
    y = Z[seen].T.ravel()
    assert np.isclose(
        -misfit(v, np.tile(X[seen], (3, 1)), y, o, 3),
        multivariate_normal.logpdf(y, np.zeros(90), A) + 45 * np.log(2 * np.pi),
    )
    # settings come back from made-up data
    P = np.c_[rng.uniform(0, 1500, (150, 2)), np.zeros(150)]
    true = np.array([[1.0, 0.8], [0.8, 1.0]])
    A = np.kron(true, kernel(P, P, (200.0, 50.0))) + 0.01 * np.eye(300)
    got = settings(
        P, (np.linalg.cholesky(A) @ rng.normal(size=300)).reshape(2, 150).T, 40
    )[0]
    assert (
        120 < got[0][0] < 330
        and 0.65 < got[1][0, 1] / np.sqrt(got[1][0, 0] * got[1][1, 1]) < 0.95
    )
    # the rivals: a straight relation, and a curved one
    Z[:, 2] = 1 + 2 * Z[:, 0] - Z[:, 1]
    assert np.allclose(straight(Z, seen, new), Z[new, 2])
    many = rng.uniform(-1, 1, (400, 3))
    many[:, 2] = many[:, 0] ** 2
    half = np.arange(400) < 300
    assert abs(as_inputs(None, many, half, ~half, 1e-4) - many[~half, 2]).max() < 0.05
    X, Y, S = cruise(2012)
    assert Y.shape[1] == len(NAMES) and len(X) == len(Y) == len(S)
    print("fine")
