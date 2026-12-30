"""Compare the code with the dense formulas on small pieces of the readings: `pixi run python check.py`. A few seconds."""

import hide
import numpy as np
from model import START, covariance, fit, ice, posterior, published, satellites, score
from patch import combined, nested, patch


near = dict(rtol=0, atol=1e-8)
X, y, places = patch()
X, y, places = X[::60], y[::60] - y.mean(), places[::97]
X[:, 3] = X[:, 2]
theta = np.array([5.7, 204.8, 13.4, 7.2, 3.0, 25.0])

# the covariance, entry by entry: the ice, the error that one pass shares, and the noise
A = covariance(theta, X)
for i, j in ((3, 170), (5, 5), tuple(np.flatnonzero(X[:, 3] == X[0, 3])[:2])):
    d, t = np.linalg.norm(X[i, :2] - X[j, :2]), X[i, 2] - X[j, 2]
    r = np.sqrt(3 * (d**2 / 204.8**2 + t**2 / 13.4**2))
    expected = (
        5.7**2 * (1 + r) * np.exp(-r)
        + (X[i, 3] == X[j, 3]) * 9 * np.exp(-d / 25)
        + (i == j) * 7.2**2
    )
    np.testing.assert_allclose(A[i, j], expected, rtol=1e-10)

# the posterior
mean, variance, _ = posterior(theta, X, y, places)
K = ice(theta, X, places)
np.testing.assert_allclose(mean, K.T @ np.linalg.solve(A, y), **near)
np.testing.assert_allclose(
    variance, 5.7**2 - np.einsum("ng,ng->g", K, np.linalg.solve(A, K)), **near
)

# the slopes of the score against differences, for both models
for size in (4, 6):
    point = np.log(theta[:size])
    value, slopes = score(point, X, y)
    A = covariance(theta[:size], X)
    np.testing.assert_allclose(
        value,
        0.5 * y @ np.linalg.solve(A, y) + 0.5 * np.linalg.slogdet(A)[1],
        rtol=1e-9,
    )
    for k in range(size):
        step = 1e-5 * (np.arange(size) == k)
        np.testing.assert_allclose(
            slopes[k],
            (score(point + step, X, y)[0] - score(point - step, X, y)[0]) / 2e-5,
            rtol=1e-4,
            atol=1e-3,
        )
    assert (
        score(np.log(fit(X, y, START[:size])), X, y)[0]
        < score(np.log(START[:size]), X, y)[0]
    )

# the experts: nested kriging against the joint Gaussian of the five means and the ice
members = np.array_split(np.arange(len(y)), 5)
base = theta[:4]
votes = np.zeros((5, len(y), len(places)))
for v, m in zip(votes, members, strict=True):
    v[m] = np.linalg.solve(covariance(base, X[m]), ice(base, X[m], places))
means, A, K = (
    np.einsum("jng,n->jg", votes, y),
    covariance(base, X),
    ice(base, X, places),
)
got = nested(base, X, y, places, members)
for g in range(0, len(places), 9):
    M, c = votes[..., g] @ A @ votes[..., g].T, votes[..., g] @ K[:, g]
    np.testing.assert_allclose(
        got[0][g], c @ np.linalg.solve(M, means[:, g]), atol=1e-6
    )
    np.testing.assert_allclose(
        got[1][g], base[0] ** 2 - c @ np.linalg.solve(M, c), atol=1e-6
    )
variances = base[0] ** 2 - np.einsum("jng,ng->jg", votes, K)
rules = {name: (m, v) for name, m, v in combined(base[0] ** 2, means, variances)}

# the committee of the test, which adds one expert at a time
hide.hidden = places
found = hide.committee(
    0.0,
    base,
    [(np.arange(len(places)), m, v) for m, v in zip(means, variances, strict=True)],
)
np.testing.assert_allclose(found[:2], rules["weighted"], **near)

# the readings with a satellite, put together again, are the published ones
data = satellites()
now = data["period"] == 17956
ours, theirs = (
    {},
    {
        tuple(k): v
        for k, v in zip(published()[0][:, :3].tolist(), published()[1], strict=True)
    },
)
for *key, value, size in zip(
    *(data[k][now].tolist() for k in ("x", "y", "day", "cm", "count")), strict=True
):
    ours.setdefault(tuple(key), []).append((value, size))
both = [
    (np.average([v for v, _ in ours[k]], weights=[s for _, s in ours[k]]), theirs[k])
    for k in ours
    if k in theirs
]
assert len(both) > 0.98 * len(theirs)
assert np.mean(np.abs(np.diff(both)) < 0.02) > 0.995
print("the code agrees with the dense formulas, and the two data files with each other")
