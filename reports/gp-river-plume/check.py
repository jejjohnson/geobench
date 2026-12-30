"""The four scores and the maps against dense algebra, on 200 readings, and the facts that the page states.

PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python check.py
"""

import jax.numpy as jnp
import numpy as np
from model import (
    MAIN,
    WAYS,
    WINDOWS,
    exact_map,
    exact_score,
    kernel,
    patterns,
    read,
    score,
    sparse_map,
    spread,
)
from places import start
from scipy.stats import multivariate_normal


if __name__ == "__main__":
    day, theta = read(WINDOWS[MAIN]), start()
    rows = np.sort(np.random.default_rng(0).choice(len(day.y), 200, replace=False))
    x, y, new, noise2 = (
        day.where[rows],
        day.y[rows],
        day.where[:50] + 7.0,
        np.exp(2 * theta[4]),
    )
    K = np.asarray(kernel(x, x, theta))
    truth = multivariate_normal(cov=K + noise2 * np.eye(200)).logpdf(y)
    assert np.isclose(exact_score(theta, x, y), truth)
    for count in (10, 40, 120):
        z = x[spread(x, count)]
        U, lost = map(np.asarray, patterns(theta, z, x))
        Q, V = U @ U.T, np.diag(lost)
        dense = lambda D: multivariate_normal(cov=Q + D).logpdf(y)
        sure = noise2 * np.eye(200)
        want = dict(
            vfe=dense(sure) - lost.sum() / (2 * noise2), tight=dense(sure) - 0.5 * np.log1p(lost / noise2).sum(),
            power=dense(sure + V / 2) - 0.5 * np.log1p(lost / noise2 / 2).sum(), fitc=dense(sure + V),
        )  # fmt: skip
        got = {way: float(score(theta, z, x, y, way)) for way in WAYS}
        assert all(np.isclose(got[way], want[way], rtol=1e-9) for way in WAYS), (
            got,
            want,
        )
        assert got["vfe"] <= got["tight"] <= truth
        for way, D in (("vfe", sure), ("fitc", sure + V)):
            u, left = map(np.asarray, patterns(theta, z, new))
            mean, var = sparse_map(theta, z, x, y, way, new)
            assert np.allclose(mean, u @ U.T @ np.linalg.solve(Q + D, y), atol=1e-7)
            assert np.allclose(
                var,
                (u**2).sum(1)
                - np.einsum("ij,ji->i", u @ U.T, np.linalg.solve(Q + D, U @ u.T))
                + left,
                atol=1e-7,
            )
        print(count, {way: round(value - truth, 2) for way, value in got.items()})
    # with a place on every reading, all of them are the exact GP
    assert all(
        np.isclose(score(theta, jnp.asarray(x), x, y, way), truth, atol=0.05)
        for way in WAYS
    )
    mean, var = exact_map(theta, x, y, new)
    assert np.allclose(
        mean, sparse_map(theta, jnp.asarray(x), x, y, "vfe", new)[0], atol=1e-3
    )
    print("fine")
