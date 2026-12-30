"""The rules against closed forms, the sites against dense algebra, and the sampler against a million weighted draws.

PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python check.py
"""

import json
from itertools import product

import jax.numpy as jnp
import numpy as np
from judge import PARTICLES, anneal
from maps import together
from model import (
    END,
    HERE,
    START,
    Prior,
    Sites,
    altimeters,
    ask_buoys,
    buoys,
    by_points,
    by_slope,
    cubature,
    elsewhere,
    fifth,
    hermite,
    matern,
    prior_of,
    recipe,
    regress,
    settings,
    speed,
    squalls,
    unscented,
)
from scipy.special import ive


def moment(k):
    """E[ξᵏ] for a standard normal ξ."""
    return 0.0 if k % 2 else float(np.prod(np.arange(k - 1, 0, -2)))


def degrees():
    """A rule of degree q is right for every product of powers up to q, and wrong for one of degree q + 1."""
    for D, (rule, degree) in product(
        (2, 3, 8),
        ((cubature, 3), (unscented, 3), (fifth, 5), (lambda D: hermite(D, 3), 5)),
    ):
        points, weights = rule(D)
        wrong = {}
        for powers in product(range(7), repeat=2):
            said = weights @ (points[:, 0] ** powers[0] * points[:, 1] ** powers[1])
            wrong[powers] = not np.isclose(
                said, moment(powers[0]) * moment(powers[1]), atol=1e-9
            )
        assert not any(w for k, w in wrong.items() if sum(k) <= degree) and any(
            w for k, w in wrong.items() if sum(k) == degree + 1
        ), (D, degree)
    for order in (1, 2, 5, 9):
        points, weights = hermite(1, order)
        right = [
            np.isclose(weights @ points[:, 0] ** k, moment(k), rtol=1e-8, atol=1e-8)
            for k in range(2 * order + 1)
        ]
        assert all(right[: 2 * order]) and not right[2 * order]


def rice(m, s):
    """The mean length of a vector with mean length m and the standard deviation s in each direction."""
    a = m**2 / 4 / s**2
    return s * np.sqrt(np.pi / 2) * ((1 + 2 * a) * ive(0, a) + 2 * a * ive(1, a))


def one_vector():
    for m, s in ((0.0, 3.0), (4.0, 2.0), (8.0, 1.0)):
        A, b, extra = by_points(hermite(2, 60), jnp.array([m, 0.0]), s**2 * jnp.eye(2))
        assert np.isclose(A @ jnp.array([m, 0.0]) + b, rice(m, s), rtol=2e-3)
        # all of the variance is in the straight line or in the extra part
        assert np.isclose(
            s**2 * (A @ A) + extra, m**2 + 2 * s**2 - rice(m, s) ** 2, rtol=5e-3
        )
        # the slope is the mean slope (Stein)
        assert np.isclose(
            A[0], (rice(m + 1e-3, s) - rice(m - 1e-3, s)) / 2e-3, atol=5e-3
        ), (m, s)
        assert m == 0 or np.allclose(by_slope(jnp.array([m, 0.0]), None)[0], [1, 0])


def dense(p, noise, read, at, said, new, sites):
    """Everything in one table: buoys, pieces, new places."""
    x = np.concatenate([at, read.where.reshape(-1, 3), new])
    B, P, M = len(at), read.where.shape[0] * read.where.shape[1], len(new)
    K = np.zeros((2, B + P + M, B + P + M))
    for c in range(2):
        q = jnp.asarray(p[c])
        K[c] = matern(q, jnp.asarray(x), jnp.asarray(x))
        K[c, B : B + P, B : B + P] += squalls(
            q, jnp.asarray(x[B : B + P]), jnp.asarray(x[B : B + P])
        )
    whole = np.block([[K[0], 0 * K[0]], [0 * K[1], K[1]]])
    H = np.zeros((2 * B + len(read.speed), len(whole)))
    H[np.arange(B), np.arange(B)] = H[B + np.arange(B), B + P + M + np.arange(B)] = 1
    A = np.asarray(sites.A)
    for n in range(len(A)):
        for k, c in product(range(A.shape[1]), range(2)):
            H[2 * B + n, c * (B + P + M) + B + n * A.shape[1] + k] = A[n, k, c]
    middle = np.repeat(p[:, 4], B + P + M)
    y = np.r_[said.T.ravel(), read.speed - np.asarray(sites.b)]
    R = np.r_[np.repeat(noise**2, B), np.asarray(sites.var)]
    gain = np.linalg.solve(H @ whole @ H.T + np.diag(R), H @ whole).T
    mean, cov = middle + gain @ (y - H @ middle), whole - gain @ H @ whole
    last = np.stack([B + P + np.arange(M), 2 * (B + P) + M + np.arange(M)], 1)
    return mean[last], cov[last[:, :, None, None], last[None, None]]


def sites_against_dense():
    p, noise, small = settings()
    read = altimeters(START, START + 24)
    read = type(read)(*[v[::9][:12] for v in read])
    at, said, _ = buoys(START, START + 48)
    field = ask_buoys(p, at, said, noise)
    prior, new = (
        prior_of(field, read.where),
        np.asarray(read.where[:5, 0] + np.array([60.0, -80, 3])),
    )
    belief, *_ = recipe(prior, read.speed, small, fifth(8), 3)
    want, cov = dense(p, noise, read, at, said, new, belief.sites)
    got, S = elsewhere(field, belief, new)
    assert np.allclose(got, want, atol=1e-6) and np.allclose(
        S, cov[np.arange(5), :, np.arange(5)], atol=1e-6
    )
    got, S = together(field, belief, new)
    assert np.allclose(got, want, atol=1e-6) and np.allclose(
        S, cov.reshape(10, 10), atol=1e-6
    )

    # a Gaussian reading is its own site: sites on the buoys give the exact regression back
    q, x = jnp.asarray(p), jnp.asarray(at)
    B = len(at)
    bare = Prior(
        jnp.repeat(x, 2, 0),
        jnp.broadcast_to(q[:, 4], (2 * B, 1, 2)),
        tuple(jnp.kron(matern(q[c], x, x), jnp.ones((2, 2))) for c in range(2)),
    )
    A = jnp.tile(jnp.eye(2), (B, 1)).reshape(2 * B, 1, 2)
    _, mean, *_ = regress(
        bare,
        Sites(A, jnp.zeros(2 * B), jnp.tile(noise**2, B)),
        jnp.asarray(said.ravel()),
    )
    assert np.allclose(mean[::2, 0], field.mean(x), atol=1e-7)


def sampler():
    """One reading: four runs of the sampler against weighted draws from the prior."""
    p, noise, small = settings()
    at, said, _ = buoys(START, END)
    read = altimeters(START, START + 24)
    n = 40
    prior = prior_of(ask_buoys(p, at, said, noise), read.where[n : n + 1])
    y = jnp.asarray(read.speed[n : n + 1])
    runs = [anneal(prior, y, small, seed) for seed in range(8)]
    z = np.random.default_rng(0).standard_normal((1_000_000, 4, 2))
    w = np.stack(
        [
            np.asarray(prior.mean)[0, :, c]
            + z[..., c] @ np.linalg.cholesky(np.asarray(prior.cov[c])).T
            for c in range(2)
        ],
        -1,
    )
    log = -0.5 * ((float(y[0]) - np.asarray(speed(jnp.asarray(w)))) / small) ** 2
    weight = np.exp(log)
    mean = (weight[:, None, None] * w).sum(0) / weight.sum()
    got = np.array([r[0].mean(1) for r in runs])
    assert (
        abs(got.mean(0) - mean)
        < 4 * np.maximum(got.std(0, ddof=1), 3 / np.sqrt(PARTICLES)) / np.sqrt(8)
    ).all(), (got.mean(0), mean)
    assert np.isclose(
        np.mean([r[1] for r in runs]),
        np.log(weight.mean()) - 0.5 * np.log(2 * np.pi * small**2),
        atol=0.15,
    )


if __name__ == "__main__":
    degrees()
    one_vector()
    sites_against_dense()
    sampler()
    # what the page says of the readings
    out = json.loads((HERE / "fits/maps.json").read_text())
    assert (out["readings"], out["buoy_days"]) == (2232, 186), out["readings"]
    assert (
        len(
            np.unique(
                np.round(
                    np.stack(
                        [
                            altimeters(START, END).satellite,
                            altimeters(START, END).where[:, 0, 2] * 3600,
                        ],
                        1,
                    ),
                    0,
                ),
                axis=0,
            )
        )
        == out["readings"]
    )
    print("fine")
