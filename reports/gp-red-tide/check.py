"""Every likelihood against scipy, and Laplace's evidence, its gradient and its map against dense algebra, on 60 bottles.

PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python check.py
"""

import json

import casts
import jax
import jax.numpy as jnp
import numpy as np
import softmax
from model import (
    BOUNDS,
    GUESS,
    HERE,
    LIKELIHOODS,
    LIMIT,
    LITRES,
    as_read,
    evidence,
    grad_evidence,
    kernel,
    mode,
    predict,
    prior,
    read,
    slopes,
    student,
)
from salinity import ODD
from scipy import stats
from scipy.special import log_softmax


def against_scipy():
    f, extra, sigma = 11.0, 0.7, np.exp(0.7)
    rate = LITRES * np.exp(f)
    for n in (0, 3, 150, 9000):
        assert np.isclose(
            LIKELIHOODS["poisson"](float(n), f, extra), stats.poisson(rate).logpmf(n)
        )
        assert np.isclose(
            LIKELIHOODS["negbin"](float(n), f, extra),
            stats.nbinom(sigma, sigma / (sigma + rate)).logpmf(n),
        )
    noise = stats.norm(f, sigma)
    assert np.isclose(LIKELIHOODS["censored"](0.0, f, extra), noise.logcdf(LIMIT))
    assert np.isclose(LIKELIHOODS["censored"](12.0, f, extra), noise.logpdf(12.0))
    assert np.isclose(student(9.0, f, extra), stats.t(4, f, sigma).logpdf(9.0))
    chances = np.exp(
        [LIKELIHOODS["ordered"](jnp.array(float(k)), f, extra) for k in range(5)]
    )
    assert np.allclose(chances, np.diff(np.r_[0, noise.cdf(BOUNDS), 1]))


def left(p, K, f, g, w):
    """The largest step that Newton would still take."""
    K, w = np.asarray(K), np.asarray(w)
    return abs(
        np.linalg.solve(np.eye(len(f)) + K * w, np.asarray(p[0] + K @ g - f))
    ).max()


def against_dense(name, b, rows, new):
    log_p, p = LIKELIHOODS[name], jnp.asarray(GUESS[name])
    x, y = jnp.asarray(b.where[rows]), jnp.asarray(as_read(name, b)[rows])
    K = np.asarray(prior(p, x))
    f, _ = mode(log_p, p, x, y)
    g, w = map(np.asarray, slopes(log_p, y, f, p[5]))
    assert left(p, K, f, g, w) < 1e-4, name
    post = np.linalg.inv(np.linalg.inv(K) + np.diag(w))
    likely = float(jax.vmap(log_p, (0, 0, None))(y, f, p[5]).sum())
    want = (
        likely
        + stats.multivariate_normal(np.full(len(y), float(p[0])), K).logpdf(f)
        + 0.5 * len(y) * np.log(2 * np.pi)
        + 0.5 * np.linalg.slogdet(post)[1]
    )
    got, slope = grad_evidence(log_p, p, x, y, f)
    assert np.isclose(got, want, atol=1e-5), (name, got, want)
    for k in range(6):
        step = np.eye(6)[k] * 1e-4
        up, down = (
            float(evidence(log_p, p + s, x, y, mode(log_p, p + s, x, y)[0]))
            for s in (step, -step)
        )
        assert np.isclose(slope[k], (up - down) / 2e-4, rtol=1e-3, atol=1e-3), (
            name,
            k,
            slope[k],
            (up - down) / 2e-4,
        )
    cross = np.asarray(kernel(p, x, new))
    mean, var = predict(log_p, p, x, y, f, new)
    back = np.linalg.solve(K, cross)
    assert np.allclose(mean, p[0] + back.T @ (f - p[0]), atol=1e-3)
    assert np.allclose(
        var,
        np.asarray(kernel(p, new, new)).diagonal()
        - (cross * back).sum(0)
        + (back * (post @ back)).sum(0),
        atol=1e-5,
    )
    print(name, round(float(got), 3))


def softmax_against_dense(b, rows):
    """Five maps that the softmax ties together: the evidence with the whole table of 5N × 5N."""
    p = jnp.array([0.0, 1.0, *np.log([40.0, 15.0, 20.0]), 0.0])
    x, onehot = jnp.asarray(b.where[rows]), jnp.asarray(np.eye(5)[b.kind[rows]])
    f = softmax.mode(p, x, onehot)
    got, _ = softmax.evidence(p, x, onehot, f)
    f, K = np.asarray(f), np.asarray(softmax.covariance(p, x))
    P, whole = np.exp(log_softmax(f, 1)), np.kron(np.eye(5), K)
    W = np.diag(P.T.ravel()) - np.vstack(
        [np.diag(P[:, k]) for k in range(5)]
    ) @ np.hstack([np.diag(P[:, k]) for k in range(5)])
    v = f.T.ravel()
    want = (
        (log_softmax(f, 1) * np.asarray(onehot)).sum()
        - 0.5 * v @ np.linalg.solve(whole, v)
        - 0.5 * np.linalg.slogdet(np.eye(len(v)) + whole @ W)[1]
    )
    assert np.isclose(got, want, atol=1e-4), (got, want)
    print("softmax", round(float(got), 3))


def slope_kernel():
    """The covariances with a slope are the derivatives of the kernel."""
    plain = lambda a, b: casts.matern(
        a[None], jnp.array([False]), b[None], jnp.array([False]), 0.7
    )[0, 0]
    at = lambda a, da, b, db: float(
        casts.matern(
            jnp.array([a]), jnp.array([da]), jnp.array([b]), jnp.array([db]), 0.7
        )[0, 0]
    )
    a, b = 1.3, 2.1
    assert np.isclose(
        at(a, True, b, False), jax.grad(plain)(jnp.array(a), jnp.array(b))
    )
    assert np.isclose(
        at(a, False, b, True), jax.grad(plain, 1)(jnp.array(a), jnp.array(b))
    )
    assert np.isclose(
        at(a, True, b, True), jax.grad(jax.grad(plain), 1)(jnp.array(a), jnp.array(b))
    )


if __name__ == "__main__":
    against_scipy()
    slope_kernel()
    b = read()
    rng = np.random.default_rng(1)
    rows, new = (
        np.sort(rng.choice(len(b.count), 60, replace=False)),
        jnp.asarray(b.where[:20] + 3.0),
    )
    for name in sorted(
        LIKELIHOODS.keys() - {"gaussian", "student"}
    ):  # these two read the salinity
        against_dense(name, b, rows, new)
    softmax_against_dense(b, rows)
    # with the settings that were fitted, the mode is a mode, also for Poisson
    for row in json.loads((HERE / "fits/settings.json").read_text()):
        if row["name"] in LIKELIHOODS:
            log_p, p, x, y = (
                LIKELIHOODS[row["name"]],
                jnp.asarray(row["p"]),
                jnp.asarray(b.where),
                jnp.asarray(as_read(row["name"], b)),
            )
            f, _ = mode(log_p, p, x, y)
            assert left(p, prior(p, x), f, *slopes(log_p, y, f, p[5])) < 0.01, row[
                "name"
            ]
    # what the page says of the readings
    assert len(b.count) == 781 and np.bincount(b.kind).tolist() == [
        259,
        94,
        101,
        147,
        180,
    ]
    assert all(
        ((b.where[:, 2] == day) & (b.salinity == value)).sum() == 1
        for day, value in ODD
    )
    print("fine")
