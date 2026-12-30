"""The formulas of `model.py` against brute force: integrals on a grid, automatic derivatives, and dense algebra.

PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python check.py
"""

import jax
import jax.numpy as jnp
import numpy as np
from model import (
    as_report,
    average,
    bound,
    climb_sites,
    look,
    looks,
    minus,
    places,
    prior,
    regression,
    sky,
    smoke,
    solve,
    true_evidence,
)
from month import flat_out, plain
from scipy.stats import norm


close = lambda a, b, tol=1e-8: np.testing.assert_allclose(
    np.asarray(a), np.asarray(b), atol=tol, rtol=tol
)

# the data: every look is what GOES saw at this place on this day
s = sky()
at = places(s)
d = looks(s, at)
assert len(s.lat) == 12096 and len(d.y) == 599 and set(d.y) == {-1.0, 1.0}
for i in (0, 100, 598):
    slot = next(
        t
        for (k, t), seen in zip(s.passes, s.looks, strict=True)
        if k == d.day[i] and seen[at[d.place[i]]]
    )
    assert s.clear[int(d.day[i]), slot, at[d.place[i]]] == (d.y[i] + 1) / 2
assert len(np.unique(np.column_stack([d.day, d.place]), axis=0)) == len(
    d.y
)  # no look twice

# one look: slope, bend and their averages, also far out in the tail
y, f = jnp.array([1.0, -1.0, 1.0, -1.0]), jnp.array([0.3, 1.5, -20.0, 40.0])
value, g, h = look(y, f)
close(value[:2], norm.logcdf(np.asarray(y * f))[:2])
one = lambda k, a: look(y[k], a)[0]
(
    close([jax.grad(lambda a, k=k: one(k, a))(f[k]) for k in range(4)], g, 1e-6),
    close(
        [jax.grad(jax.grad(lambda a, k=k: one(k, a)))(f[k]) for k in range(4)], h, 1e-5
    ),
)
m, v = jnp.array([1.0, 0.2, -2.0, 0.0]), jnp.array([4.0, 0.5, 9.0, 1.0])
grid = np.linspace(-14, 14, 400001)
for k, part in enumerate(average(y, m, v)):
    brute = [
        np.trapezoid(
            norm.pdf(grid) * np.asarray(look(y[i], m[i] + np.sqrt(v[i]) * grid)[k]),
            grid,
        )
        for i in range(4)
    ]
    close(part, brute, 1e-4)
# the slope of the average in the mean is the average slope, and in the variance half the average bend
ell = lambda m, v: average(y, m, v)[0].sum()
(
    close(jax.grad(ell)(m, v), average(y, m, v)[1], 1e-5),
    close(jax.grad(ell, 1)(m, v), average(y, m, v)[2] / 2, 1e-3),
)

# the bound: from the sites, and from its definition with a KL divergence
rng = np.random.default_rng(1)
pick = np.sort(rng.choice(599, 40, replace=False))
x, day, y = (jnp.asarray(c[pick]) for c in d[:3])
p = jnp.array([1.5, 0.5, 3.6, 0.6, 4.4])
K = prior(p, x, day)
L = jnp.linalg.cholesky(K)
kl = lambda m, S: (
    0.5
    * (
        jnp.trace(jnp.linalg.solve(K, S))
        + (m - p[0]) @ jnp.linalg.solve(K, m - p[0])
        - 40
        + jnp.linalg.slogdet(K)[1]
        - jnp.linalg.slogdet(S)[1]
    )
)
nat, lam = jnp.asarray(rng.normal(size=40)), jnp.asarray(rng.uniform(0.1, 2, 40))
m, S, whole = regression(L, p[0], nat, lam)
direct = lambda m, S: average(y, m, jnp.diag(S))[0].sum() - kl(m, S)
close(bound(m, jnp.diag(S), nat, lam, whole, y), direct(m, S), 1e-7)

# the top: no direction goes up, and it is below the exact evidence and above every other Gaussian
nat, lam, m, S, top, _, move = climb_sites(L, p[0], y)
assert move < 1e-8
gm, gS = jax.grad(direct, (0, 1))(m, S)
assert abs(gm).max() < 1e-5 and abs(gS + gS.T).max() < 1e-5
close(jnp.linalg.inv(jnp.linalg.inv(K) + jnp.diag(lam)), S, 1e-7)
adam = plain(L, p, y, True, 0.01, 4000)
assert max(adam) < top + 1e-6 and max(adam) > top - 0.02
assert flat_out(L, p, y, (nat, lam))[2] < top
total, error = true_evidence(jax.random.key(0), L, p, y)
assert top < total + 3 * error and solve("ep", L, p, y)[2] < total + 0.3
# the gap is the KL divergence from the Gaussian to the posterior
some = (
    np.asarray(m)
    + np.random.default_rng(2).normal(size=(200000, 40))
    @ np.linalg.cholesky(np.asarray(S)).T
)
log_q = -0.5 * (
    (
        np.linalg.solve(np.linalg.cholesky(np.asarray(S)), (some - np.asarray(m)).T)
        ** 2
    ).sum(0)
    + 40 * np.log(2 * np.pi)
    + np.linalg.slogdet(np.asarray(S))[1]
)
log_p = -0.5 * (
    (np.linalg.solve(np.asarray(L), (some - float(p[0])).T) ** 2).sum(0)
    + 40 * np.log(2 * np.pi)
    + np.linalg.slogdet(np.asarray(K))[1]
) + norm.logcdf(some * np.asarray(y)).sum(1)
print(
    "bound",
    float(top),
    "exact",
    total,
    "±",
    error,
    "gap",
    total - float(top),
    "KL by draws",
    (log_q - log_p).mean() + total,
)
close((log_p - log_q).mean(), top, 1e-2)

# expectation propagation with a small part of each reading ends at the sites of variational inference
n1, l1, cav_m, cav_v = nat[0], lam[0], m[0], S[0, 0]
alpha = 1e-3
v0 = 1 / (1 / cav_v - alpha * l1)
m0 = v0 * (cav_m / cav_v - alpha * n1)
share = jnp.asarray(norm.pdf(grid)) * jnp.exp(
    alpha * look(y[0], m0 + jnp.sqrt(v0) * grid)[0]
)
share /= share.sum()
mean = share @ (m0 + jnp.sqrt(v0) * grid)
close((1 / (share @ (m0 + jnp.sqrt(v0) * grid - mean) ** 2) - 1 / v0) / alpha, l1, 5e-3)

# the slopes of all three numbers in the settings
prior_of = lambda q: prior(q, x, day)
for w in ("vi", "ep", "laplace"):
    height = lambda q, w=w: float(solve(w, jnp.linalg.cholesky(prior_of(q)), q, y)[2])
    m, _, value, nat, lam, _ = solve(w, L, p, y)
    minus_, slope = jax.value_and_grad(
        lambda q, w=w, m=m, nat=nat, lam=lam: minus(w, prior_of(q), q, y, m, nat, lam)
    )(p)
    (
        close(-minus_, value, 1e-6),
        close(
            -slope,
            [
                (height(p.at[i].add(1e-4)) - height(p.at[i].add(-1e-4))) / 2e-4
                for i in range(5)
            ],
            1e-4,
        ),
    )
# a yes as a report of 11.4 is the same likelihood
q, data = as_report(p, y)
close(smoke.likelihood(data, m, q)[0], look(y, m)[0], 1e-9)
print("all checks passed")
