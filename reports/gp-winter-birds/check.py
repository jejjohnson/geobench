"""The two likelihoods against scipy, their slopes and curvatures by autodiff, and every way to a Gaussian against dense algebra.

PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python check.py
"""

import jax
import jax.numpy as jnp
import numpy as np
from model import (
    BIRDS,
    FLOOR,
    NODES,
    NU,
    START,
    WATER,
    WEIGHTS,
    Data,
    birds,
    evidence,
    exact,
    grad_evidence,
    height,
    mode,
    one_step,
    prior,
    smooth,
    spread,
    top,
    water,
)
from scipy import stats


def likelihoods():
    f, known, extra = 1.3, 1.4, 0.6
    alpha, mu, scale = np.exp(extra), known * np.exp(f), np.exp(extra)
    for y in (0.0, 1.0, 52.0):
        assert np.isclose(
            BIRDS.log(y, f, known, extra),
            stats.nbinom(alpha, alpha / (alpha + mu)).logpmf(y),
        )
        assert np.isclose(
            WATER.log(y, f, known, extra), stats.t(NU, f, scale).logpdf(y)
        )
    for lik, ys in ((BIRDS, (0.0, 3.0, 52.0)), (WATER, (-7.7, 1.0, 30.0))):
        for y in ys:
            slope = jax.grad(lik.log, 1)
            g, lam = lik.slopes(y, f, known, extra)
            assert np.isclose(g, slope(y, f, known, extra)) and np.isclose(
                lam, -jax.grad(slope, 1)(y, f, known, extra)
            ), (y, g, lam)
    # Fisher's precision is the mean of the true one over the readings that this f could give
    y = np.arange(5000.0)
    chance = stats.nbinom(alpha, alpha / (alpha + mu)).pmf(y)
    assert np.isclose(
        chance @ np.asarray(BIRDS.slopes(y, f, known, extra)[1]),
        BIRDS.slopes(0.0, f, known, extra, "fisher")[1],
    )
    y = np.linspace(-4000, 4000, 4_000_001)
    assert np.isclose(
        (
            stats.t(NU, f, scale).pdf(y)
            * np.asarray(WATER.slopes(y, f, known, extra)[1])
        ).sum()
        * (y[1] - y[0]),
        WATER.slopes(0.0, f, known, extra, "fisher")[1],
        rtol=1e-4,
    )


def ways(lik, data, name):
    p = jnp.asarray(START[lik])
    x, n = data.where, len(data.y)
    K = np.asarray(prior(p, x))
    back = np.linalg.inv(K)
    _, f, _, _ = mode(lik, p, x, data)
    f = np.asarray(f)
    g, lam = map(np.asarray, lik.slopes(data.y, f, data.known, p[4]))
    # at the summit the pull of the readings and the pull of the prior cancel
    assert abs(K @ g - (f - float(p[0]))).max() < 1e-5
    # one step is Newton's step on the whole table of second derivatives
    start = np.full(n, float(p[0]))
    g0, lam0 = map(
        np.asarray,
        lik.slopes(
            data.y, start, data.known, p[4], "true" if lik is BIRDS else "gauss"
        ),
    )
    want = start + np.linalg.solve(back + np.diag(lam0), g0)
    got = one_step(
        lik,
        jnp.asarray(K),
        p[0],
        jnp.zeros(n),
        jnp.asarray(start),
        data,
        p[4],
        1.0,
        "true" if lik is BIRDS else "gauss",
    )[1]
    assert np.allclose(got, want, atol=1e-5)
    S = np.linalg.inv(back + np.diag(lam))
    assert np.allclose(spread(lik, jnp.asarray(K), f, data, p[4]), S, atol=1e-6)
    likely = float(lik.log(data.y, f, data.known, p[4]).sum())
    want = (
        likely
        + stats.multivariate_normal(start, K).logpdf(f)
        + 0.5 * n * np.log(2 * np.pi)
        + 0.5 * np.linalg.slogdet(S)[1]
    )
    value, slope = grad_evidence(p, lik, x, data, f)
    assert np.isclose(value, want, atol=1e-6), (value, want)
    for k in range(5):
        step = np.eye(5)[k] * 1e-4
        up, down = (
            float(evidence(lik, p + s, x, data, mode(lik, p + s, x, data)[1]))
            for s in (step, -step)
        )
        assert np.isclose(slope[k], (up - down) / 2e-4, rtol=1e-3, atol=1e-3), (
            name,
            k,
            slope[k],
            (up - down) / 2e-4,
        )
    # posterior linearisation stands still where its sites are the averages over their cavities
    nat, lam, m, S, _ = map(np.asarray, smooth(lik, jnp.asarray(K), p[0], data, p[4]))
    assert np.allclose(S, np.linalg.inv(back + np.diag(lam)), atol=1e-6)
    assert np.allclose(m, S @ (back @ start + nat), atol=1e-5)
    v = 1 / (1 / np.diag(S) - lam)
    c = v * (m / np.diag(S) - nat)
    g, h = lik.slopes(
        np.asarray(data.y)[:, None],
        c[:, None] + np.sqrt(v)[:, None] * NODES,
        np.asarray(data.known)[:, None],
        p[4],
    )
    assert np.allclose(np.maximum(np.asarray(h) @ WEIGHTS, FLOOR), lam, atol=1e-5)
    print(name, round(float(value), 3))


def one_reading():
    """With a single reading the posterior is an integral over a line: the sampler against it."""
    data = Data(jnp.zeros((1, 3)), jnp.array([0.0]), jnp.array([1.4]))
    p = jnp.array([1.0, np.log(1.5), 4.0, 2.0, 0.5])
    K = prior(p, data.where)
    _, f, _, _ = top(BIRDS, K, p[0], data, p[4])
    draws = np.asarray(
        exact(BIRDS, jax.random.key(0), f, spread(BIRDS, K, f, data, p[4]), data, p[4])
    )[:, 0]
    grid = np.linspace(-12, 12, 20001)
    w = np.exp(
        np.asarray(BIRDS.log(0.0, grid, 1.4, p[4]))
        - 0.5 * (grid - 1) ** 2 / float(K[0, 0])
    )
    w /= w.sum()
    middle = w @ grid
    assert (
        abs(draws.mean() - middle) < 0.05
        and abs(draws.std() - np.sqrt(w @ (grid - middle) ** 2)) < 0.05
    )
    assert np.isclose(
        height(BIRDS, jnp.zeros(1), p[:1], p[0], data, p[4]),
        BIRDS.log(0.0, 1.0, 1.4, p[4]),
    )


if __name__ == "__main__":
    likelihoods()
    one_reading()
    rng = np.random.default_rng(1)
    for lik, data, name in ((BIRDS, birds(), "birds"), (WATER, water()[0], "water")):
        rows = np.sort(rng.choice(len(data.y), 60, replace=False))
        ways(lik, Data(*(jnp.asarray(v[rows]) for v in data)), name)
    data = birds()
    assert len(data.y) == 358 and (data.y > 0).sum() == 173 and data.y.max() == 22
    print("fine")
