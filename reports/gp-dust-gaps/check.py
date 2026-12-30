"""`model.py` against dense algebra, on 300 readings: the general case, and the three ends of the dial.

PYTHONPATH=../../src uv run --no-project --python 3.13 --with-requirements needs.txt python check.py
"""

import numpy as np
from model import FIRST_GUESS as s
from model import choose, inducing, kernel, predict, read, solve


day = read(22, every=9)
x, y, N = day.x, day.y, len(day.y)
there = x[:40] + 60.0
A = np.asarray(kernel(s, x, x)) + s["noise"] ** 2 * np.eye(N)
prior = s["plume"] ** 2 + s["streak"] ** 2


def density(covariance):
    return -0.5 * (
        y @ np.linalg.solve(covariance, y)
        + np.linalg.slogdet(covariance)[1]
        + N * np.log(2 * np.pi)
    )


def low_rank(a, b, Z):
    return np.asarray(kernel(s, a, Z)) @ np.linalg.solve(
        np.asarray(kernel(s, Z, Z)) + 1e-8 * np.eye(len(Z)), np.asarray(kernel(s, Z, b))
    )


def simpler(Z, near):
    """The covariance of the readings, from its definition."""
    Q = low_rank(x, x, Z) if len(Z) else np.zeros((N, N))
    R, W = A - Q, np.eye(N)
    for i, row in enumerate(np.asarray(near)):
        c = row[row >= 0]
        weights = np.linalg.solve(R[np.ix_(c, c)], R[c, i])
        W[i, c] = -weights
        W[i] /= np.sqrt(R[i, i] - weights @ R[c, i])
    return Q + np.linalg.inv(W.T @ W)


for M, m in ((24, 8), (0, 8), (24, 0)):
    Z = inducing(M)
    near = choose(s, Z, x, m)
    assert np.isclose(solve(s, Z, x, y, near)[0], density(simpler(Z, near))), (M, m)
for M in (0, 24):
    Z = inducing(M)
    assert np.isclose(solve(s, Z, x, y, choose(s, Z, x, N - 1))[0], density(A)), M
    mean, variance = predict(s, Z, N - 1, x, y, there)
    cross = np.asarray(kernel(s, there, x))
    # one reading of N is not among the neighbours, so the map is close and not equal
    assert np.allclose(mean, cross @ np.linalg.solve(A, y), atol=5e-3), M
    assert np.allclose(
        variance, prior - np.sum(cross * np.linalg.solve(A, cross.T).T, 1), atol=5e-3
    ), M
# FITC keeps the variance of every reading
FITC = simpler(inducing(24), np.zeros((N, 0), int))
assert np.allclose(np.diag(FITC), np.diag(A))
print("all agree on", N, "readings")
