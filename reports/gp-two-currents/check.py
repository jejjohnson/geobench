"""The formulas of `model.py` and `everything.py` against dense algebra, automatic slopes and answers that are known.

PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python check.py
"""

import jax
import jax.numpy as jnp
import numpy as np
from everything import on_top, together
from model import (
    JITTER,
    at_most,
    evidence,
    evidence_of_waves,
    features,
    fit,
    matern,
    predict,
    predict_waves,
    score,
    seen_through,
    start,
    value_and_slope,
    waves,
)
from scipy.stats import multivariate_normal


close = lambda a, b, tol=1e-8: np.testing.assert_allclose(
    np.asarray(a), np.asarray(b), atol=tol, rtol=0
)
rng = np.random.default_rng(1)
x, new = rng.normal(size=(60, 7)), rng.normal(size=(9, 7))
y = np.tanh(3 * x[:, 2]) + 0.3 * x[:, 0] + 0.2 * rng.normal(size=60)


def some(kind, seed=1):
    p = start(kind, seed, start("plain"))
    if kind == "held":
        p["net"] = [
            (W, b + 0.1, 0.1 * jax.random.normal(jax.random.key(3), V.shape))
            for W, b, V in p["net"]
        ]
    return p


def by_hand(p, kind, c, noise):
    """The covariance of readings and new readings, the best mean and the best size, with inverses."""
    z, w = (np.asarray(seen_through(kind, p, a, c)) for a in (x, new))
    r = np.exp(2 * float(p["share"])) + JITTER
    K = lambda a, b: np.asarray(matern(a, b))
    C, one = K(z, z) + r * np.eye(60), np.ones(60)
    m = one @ np.linalg.solve(C, y) / (one @ np.linalg.solve(C, one))
    v = (y - m) @ np.linalg.solve(C, y - m) / 60 if noise is None else noise**2 / r
    return m, v * C, v * K(z, w), v * (1 + r)


for kind, c in (("plain", 0.0), ("picked", 0.0), ("held", 0.4), ("free", 0.0)):
    for noise in (None, 0.3):
        p = some(kind)
        m, A, k, top = by_hand(p, kind, c, noise)
        value = sum(evidence(p, kind, x, y, c, noise))
        close(value, multivariate_normal(m * np.ones(60), A).logpdf(y), 1e-6)
        mean, variance = predict(p, kind, x, y, new, c, noise)
        close(mean, m + k.T @ np.linalg.solve(A, y - m), 1e-7)
        close(variance, top - np.einsum("ij,ij->j", k, np.linalg.solve(A, k)), 1e-7)
        found, slope = value_and_slope(p, kind, x, y, c, noise)
        close(found, -value, 1e-8)
        auto = jax.grad(lambda q: -sum(evidence(q, kind, x, y, c, noise)))(p)  # noqa: B023
        assert all(
            jax.tree.leaves(
                jax.tree.map(
                    lambda a, b: bool(jnp.abs(a - b).max() < 1e-7), slope, auto
                )
            )
        ), kind
    close(
        evidence(some(kind), kind, x, y, c)[0], -30.0
    )  # with the best size the fit always costs N / 2
print("evidence, slopes and forecasts = dense algebra, and the fit costs N / 2")

# the held network: with c = 0 it is the plain model, and with c it can't break its promise
p = some("held")
close(seen_through("held", p, x, 0.0), x * np.exp(np.asarray(p["stretch"])))
W = rng.normal(size=(5, 9))
close(np.linalg.norm(at_most(W, 0.3), 2), 0.3)
close(at_most(0.01 * W, 0.3), 0.01 * W)
for c in (0.1, 0.5):
    before, after = (
        np.asarray(v)
        for v in (x * np.exp(np.asarray(p["stretch"])), seen_through("held", p, x, c))
    )
    far = lambda z: np.linalg.norm(z[:, None] - z[None], axis=-1)[
        np.triu_indices(60, 1)
    ]
    ratio = far(after) / far(before)
    assert (1 - c) ** 3 <= ratio.min() and ratio.max() <= (1 + c) ** 3, (
        c,
        ratio.min(),
        ratio.max(),
    )
print("the held network keeps its promise")

# the last layer: the same numbers as a dense Gaussian with covariance v (Φ Φᵀ + r I), and close to the kernel for many waves
w, p = waves(50, 7), some("plain")
F, G, r = (
    np.asarray(features(seen_through("plain", p, x), w)),
    np.asarray(features(seen_through("plain", p, new), w)),
    np.exp(2 * float(p["share"])) + JITTER,
)
C, one = F @ F.T + r * np.eye(60), np.ones(60)
m = one @ np.linalg.solve(C, y) / (one @ np.linalg.solve(C, one))
v = (y - m) @ np.linalg.solve(C, y - m) / 60
close(
    evidence_of_waves(p, "plain", x, y, w),
    multivariate_normal(m * one, v * C).logpdf(y),
    1e-6,
)
mean, variance = predict_waves(p, "plain", x, y, new, w)
close(mean, m + G @ F.T @ np.linalg.solve(C, y - m), 1e-7)
close(
    variance,
    v
    * ((G**2).sum(1) + r - np.einsum("ij,ji->i", G @ F.T, np.linalg.solve(C, F @ G.T))),
    1e-7,
)
z = np.linspace(-2, 2, 9)[:, None] * np.ones((1, 2)) / 2
many = features(z, waves(200_000, 2))
close(many @ many.T, matern(z, z), 1e-2)
print("the last layer = dense algebra, and many waves = the kernel")

# a linear regression on 5 features, against the same Gaussian with the size and the noise that it found
F, G = x[:, :5], new[:, :5]
e, mean, variance = on_top(F, y, G)
low, middle = F.mean(0), y.mean()
best = -np.inf
for r in np.linalg.eigvalsh((F - low).T @ (F - low))[-1] * np.logspace(-9, 1, 81):
    C = (F - low) @ (F - low).T + r * np.eye(60)
    v = (y - middle) @ np.linalg.solve(C, y - middle) / 60
    value = multivariate_normal(middle * np.ones(60), v * C).logpdf(y)
    if value > best:
        k, best = (F - low) @ (G - low).T, value
        said = (
            middle + k.T @ np.linalg.solve(C, y - middle),
            v
            * (
                ((G - low) ** 2).sum(1)
                + r
                - np.einsum("ij,ij->j", k, np.linalg.solve(C, k))
            ),
        )
close([e, *mean, *variance], [best, *said[0], *said[1]], 1e-4)
print("the regression on top of a network = dense algebra")

# an ensemble of one is that one, and of two the average of the densities
rows = [dict(last=[[0.0, 1.0], [1.0, 4.0]]), dict(last=[[2.0, 1.0], [1.0, 1.0]])]
truth, phi = (
    np.array([1.0, 0.0]),
    lambda y, m, v: np.exp(-0.5 * (y - m) ** 2 / v) / np.sqrt(2 * np.pi * v),
)
close(
    together(rows[:1], "last", truth, 2.0)[0]["nats"],
    score([0.0, 1.0], [1.0, 4.0], truth, 2.0)["nats"],
)
close(
    together(rows, "last", truth, 1.0)[1],
    np.log([phi(1, 0, 1) / 2 + phi(1, 2, 1) / 2, phi(0, 1, 4) / 2 + phi(0, 1, 1) / 2]),
)
# and the search climbs: a plain model finds that only two of the inputs matter
p, values, _ = fit(start("plain"), "plain", x, y, rounds=300)
assert (
    np.argsort(-np.asarray(p["stretch"]))[0] == 2
    and float(sum(evidence(p, "plain", x, y)))
    > float(sum(evidence(start("plain"), "plain", x, y))) + 5
)
print("ensembles, and the search")
