"""The formulas of `model.py` against brute force: integrals on a grid, automatic derivatives, scipy and dense algebra.

PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python check.py
"""

import jax
import jax.numpy as jnp
import numpy as np
from model import (
    Data,
    alone,
    blurred,
    cavity,
    down_ep,
    down_laplace,
    exact,
    full,
    limits,
    moments,
    prior,
    regression,
    reports,
    site,
    sweep,
    top,
    true_evidence,
)
from others import GRID, on_grid
from scipy.stats import multivariate_normal, norm


close = lambda a, b, tol=1e-8: np.testing.assert_allclose(
    np.asarray(a), np.asarray(b), atol=tol, rtol=tol
)
rng = np.random.default_rng(1)

# a report and its limits
assert limits(10.0, False, 10, False) == (9.5, np.inf) and limits(
    10.0, False, 10, True
) == (8.5, np.inf)
assert limits(7.0, False, 10, True) == (6.0, 8.5) and limits(0.25, True, 10, False) == (
    0.0,
    0.25,
)
r = reports(66.0)
assert (
    len(r.name) == 348
    and np.isinf(r.high).sum() == 146
    and (r.low <= r.miles).all()
    and (r.miles <= r.high).all()
)

# the likelihood seen through a cloud: the integral, its two derivatives, and the moments of the tilted distribution
low, high = (
    jnp.log(jnp.array([9.5, 3.5, 1e-300, 0.6])),
    jnp.array([np.inf, np.log(4.5), np.log(3.0), np.log(0.7)]),
)
m, v, s = jnp.array([1.0, 2.5, 2.0, -3.0]), jnp.array([1.0, 0.3, 4.0, 0.5]), 0.38
whole, g, h = blurred(low, high, m, v, s)
log = lambda f: jnp.log(
    jnp.maximum(
        norm_cdf((high[:, None] - f) / s) - norm_cdf((low[:, None] - f) / s), 1e-300
    )
)
norm_cdf = jax.scipy.stats.norm.cdf
a, b, z = on_grid(log, m, v)
close(whole, z, 1e-6), close(m + v * g, a, 1e-6), close(v + v**2 * h, b, 1e-6)
one = lambda k: jax.grad(lambda x: blurred(low[k], high[k], x, v[k], s)[0])
(
    close([one(k)(m[k]) for k in range(4)], g),
    close([jax.grad(one(k))(m[k]) for k in range(4)], h),
)
nat, lam = site(g, h, m, v)
close(1 / (1 / v + lam), b, 1e-6), close((m / v + nat) * b, a, 1e-6)
assert np.isfinite(
    np.asarray(blurred(low, high, jnp.full(4, 30.0), 0.0, s))
).all()  # far away
close(
    blurred(-jnp.inf, jnp.log(3.0), 2.0, 0.0, s)[0], norm.logcdf((np.log(3) - 2.0) / s)
)
close(
    alone(1.0, 2.0, 0.3, 0.4),
    np.log(
        np.trapezoid(
            norm.pdf(np.asarray(GRID) * 40, 1, np.sqrt(2))
            * np.exp(0.3 * GRID * 40 - 0.2 * (GRID * 40) ** 2),
            np.asarray(GRID) * 40,
        )
    ),
    1e-7,
)

# regression on sites, one of them negative, against dense algebra
p = jnp.array([2.2, -0.1, 5.2, -1.0])
pick = rng.choice(348, 40, replace=False)
data = Data(*(jnp.asarray(c[pick]) for c in full(r)))
K = prior(p, data.where)
L = jnp.linalg.cholesky(K)
nat, lam = (
    jnp.asarray(rng.normal(size=40)),
    jnp.asarray(np.r_[-0.05, rng.uniform(0.1, 5, 39)]),
)
mean, S, value = regression(L, p[0], nat, lam)
P = jnp.linalg.inv(K) + jnp.diag(lam)
(
    close(S, jnp.linalg.inv(P), 1e-6),
    close(
        mean, jnp.linalg.solve(P, jnp.linalg.solve(K, p[0] * jnp.ones(40)) + nat), 1e-6
    ),
)
top_, prec = np.asarray(mean), jnp.linalg.inv(K)
direct = (
    -0.5 * (top_ - p[0]) @ prec @ (top_ - p[0])
    + nat @ top_
    - 0.5 * lam @ top_**2
    - 0.5 * jnp.linalg.slogdet(jnp.eye(40) + K * lam)[1]
)
close(value, direct, 1e-7)

# EP: a fixed point, the same from one site after the other, and the evidence with its slope
nat, lam, m, S, value, *_ = moments(L, p, data)
mc, vc = cavity(m, jnp.diag(S), nat, lam)
_, g, h = blurred(data.low, data.high, mc, vc, jnp.exp(p[3]))
close(mc + vc * g, m, 1e-7), close(vc + vc**2 * h, jnp.diag(S), 1e-7)
state = (p[0] * jnp.ones(40), K, jnp.zeros(40), jnp.zeros(40))
for _ in range(40):
    *state, _ = sweep(*state, p, data)
close(state[0], m, 1e-7), close(state[1], S, 1e-7)
score = lambda q: float(
    moments(jnp.linalg.cholesky(prior(q, data.where)), q, data, tol=1e-12, most=2000)[4]
)
steps = [
    (score(p.at[i].add(1e-4)) - score(p.at[i].add(-1e-4))) / 2e-4 for i in range(4)
]
minus, slope = down_ep(p, data, nat, lam)
close(minus, -value), close(-slope, steps, 1e-5)

# Laplace: the slope is zero at the mode, and the evidence with its slope
f, C, value, _, bend = top(L, p, data)
g, h = blurred(data.low, data.high, f, 0.0, jnp.exp(p[3]))[1:]
(
    close(K @ g, f - p[0], 1e-6),
    close(C, jnp.linalg.inv(jnp.linalg.inv(K) + jnp.diag(-h)), 1e-6),
)
score = lambda q: float(top(jnp.linalg.cholesky(prior(q, data.where)), q, data)[2])
steps = [
    (score(p.at[i].add(1e-4)) - score(p.at[i].add(-1e-4))) / 2e-4 for i in range(4)
]
minus, slope = down_laplace(p, data, f)
close(minus, -value, 1e-7), close(-slope, steps, 1e-5)

# the sampler and the true evidence, for yes or no: the chance that all of a Gaussian lies on one side
few = Data(
    data.where[:6],
    jnp.where(jnp.arange(6) < 3, jnp.log(3.0), -jnp.inf),
    jnp.where(jnp.arange(6) < 3, jnp.inf, jnp.log(3.0)),
)
q = jnp.array([1.0, 1.0, 6.0, -1.0])
sign = np.where(np.arange(6) < 3, -1.0, 1.0)
cov = np.asarray(prior(q, few.where) + jnp.exp(2 * q[3]) * jnp.eye(6)) * np.outer(
    sign, sign
)
brute = multivariate_normal.cdf(
    np.zeros(6),
    sign * (float(q[0]) - np.log(3)),
    cov,
    maxpts=4_000_000,
    abseps=1e-9,
    releps=1e-6,
)
said, error = true_evidence(jax.random.key(0), q, few)
print("log p(y): box", np.log(brute), "draws", said, "±", error)
assert abs(said - np.log(brute)) < 4 * error + 2e-3
L6 = jnp.linalg.cholesky(prior(q, few.where))
nat, lam, m, S, value, *_ = moments(L6, q, few)
f, _ = exact(jax.random.key(1), q, m, S, nat, lam, few, keep=8000)
draws = q[0] + np.random.default_rng(2).normal(size=(4_000_000, 6)) @ np.asarray(L6).T
weight = np.exp(
    np.asarray(
        blurred(few.low, few.high, jnp.asarray(draws), 0.0, jnp.exp(q[3]))[0]
    ).sum(1)
)
close(f.mean(0), weight @ draws / weight.sum(), 0.05)
print("EP", float(value), "all checks passed")
