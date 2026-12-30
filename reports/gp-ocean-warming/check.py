"""The formulas of `model.py` against dense algebra, integrals and answers that are known.

PYTHONPATH=../../src uvx --python 3.13 --with-requirements needs.txt python check.py
"""

import jax.numpy as jnp
import numpy as np
from hide import scored
from model import (
    COLDER,
    DEPTHS,
    HEAT_CAPACITY,
    LEVEL,
    MODELS,
    evidence,
    gls,
    kept,
    layer_depth,
    likelihoods,
    predict,
    prior,
    readings,
    summers,
    turbulent,
)
from scipy.stats import multivariate_normal
from settings import both


close = lambda a, b, tol=1e-8: np.testing.assert_allclose(
    np.asarray(a), np.asarray(b), atol=tol, rtol=0
)
rng = np.random.default_rng(1)
n, theta = 40, np.log([0.4, 4.0, 0.07])
t = np.arange(n, dtype=float)
heat, light, wind = (
    np.cumsum(rng.uniform(1, 5, n)),
    np.cumsum(rng.uniform(1, 4, n)),
    np.cumsum(rng.uniform(0, 1, n)),
)
y = 8 + heat / 20 - 0.2 * wind + 0.3 * np.sin(t / 5)
data = dict(y=y[None], heat=heat[None], light=light[None], wind=wind[None], t=t)

# the evidence is a Gaussian density with the columns inside of the covariance; hidden days drop out
seen = np.ones(n, bool)
seen[[3, 20, 21]] = False
ok = np.flatnonzero(seen)
for physics, windy, drift in MODELS.values():
    K = np.asarray(
        prior(theta, jnp.asarray(t), jnp.asarray(wind), windy * 1.0, drift)
    ) + (0.07**2 + 1e-6) * np.eye(n)
    value = np.asarray(
        likelihoods(
            theta,
            jnp.asarray(np.where(seen, y, 0.0)),
            jnp.asarray(seen),
            jnp.asarray(t),
            jnp.asarray(heat),
            jnp.asarray(light),
            jnp.asarray(wind),
            physics,
            windy * 1.0,
            drift,
        )
    )
    for g in (0, 70, 159):
        M = kept(heat, light, DEPTHS[g]) / DEPTHS[g] if physics else 0 * t
        close(
            value[g],
            multivariate_normal((LEVEL + M)[ok], K[np.ix_(ok, ok)]).logpdf(y[ok]),
            1e-6,
        )
jd = {k: jnp.asarray(v) for k, v in data.items()}
q = np.asarray(
    likelihoods(
        theta,
        jd["y"][0],
        jnp.asarray(seen),
        jd["t"],
        jd["heat"][0],
        jd["light"][0],
        jd["wind"][0],
        True,
        1.0,
        0.0,
    )
)
close(
    evidence(theta, jd, jnp.asarray(seen[None]), True, 1.0, 0.0)[0],
    np.log(np.exp(q - q.max()).mean()) + q.max(),
    1e-8,
)
print("evidence = dense Gaussian density")

# generalised least squares is the limit of a wide prior
B, A = np.stack([np.ones(n), heat], 1), readings(theta, t)
beta, C = gls(y, B, A)
V = A + 1e6 * B @ np.diag([1, 1e-2]) @ B.T
wide = np.diag([1e6, 1e4]) @ B.T
close(wide @ np.linalg.solve(V, y), beta, 1e-4)
close(np.diag([1e6, 1e4]) - wide @ np.linalg.solve(V, wide.T), C, 1e-3)
print("a wide prior = generalised least squares")

# forecasts: conditioning by hand with one h, and the score of a mix
days = np.array([3, 20, 21])
mu, S, w = predict(theta, data, seen[None], "heat, wind", 0, days)
K = np.asarray(prior(theta, jnp.asarray(t), jnp.asarray(wind), 1.0, 0.0)) + (
    0.07**2 + 1e-6
) * np.eye(n)
M = LEVEL + kept(heat, light, DEPTHS[80]) / DEPTHS[80]
close(
    mu[:, 80],
    M[days] + K[np.ix_(days, ok)] @ np.linalg.solve(K[np.ix_(ok, ok)], (y - M)[ok]),
    1e-7,
)
close(
    S,
    K[np.ix_(days, days)]
    - K[np.ix_(days, ok)] @ np.linalg.solve(K[np.ix_(ok, ok)], K[np.ix_(ok, days)]),
    1e-7,
)
_, _, row = scored(mu, S, w, y[days])
close(
    row["together"],
    np.log(
        sum(
            p * multivariate_normal(m, S).pdf(y[days])
            for p, m in zip(w, mu.T, strict=True)
        )
    ),
    1e-6,
)
# p(all) = p(seen) p(hidden | seen)
full = (
    evidence(theta, jd, jnp.ones((1, n), bool), True, 1.0, 0.0)[0]
    - evidence(theta, jd, jnp.asarray(seen[None]), True, 1.0, 0.0)[0]
)
close(row["together"], full, 1e-6)
print("forecasts = conditioning, and the score of a block = a ratio of evidences")

# both likelihoods find the settings of a long record
A = readings(np.log([0.5, 3.0, 0.1]), np.arange(400.0))
B = np.stack([np.ones(400), np.arange(400.0)], 1)
found = both(
    np.linalg.cholesky(A) @ rng.standard_normal((400, 40)), B, np.arange(400.0)
)
assert all(
    abs(np.median(v[2]) - 0.5) < 0.05 and abs(np.median(v[3]) - 3) < 0.6
    for v in found.values()
), found
print("profile and restricted likelihood")

# the layer: warm water of 20 m over cold water, and between two thermometers
z = np.array([1.0, 5, 10, 20, 30, 45, 60, 80, 100])
close(layer_depth(z, np.where(z <= 20, 10.0, 9.0)), 20 + 10 * COLDER)
# the turbulent fluxes: calm neutral air at the same temperature and saturated gives nothing; wind over warm water a
# transfer coefficient of k² / (ln(4 / z₀) ln(3 / z_q)), about 1.4e-3 this close to the water
s, e = turbulent(
    np.array([8.0]),
    np.array([10.0]),
    np.array([10.0 - 0.0098 * 3]),
    np.array([98.0]),
    np.array([1013.0]),
)
assert abs(s[0]) < 0.05 and abs(e[0]) < 1
s, e = turbulent(
    np.array([8.0]),
    np.array([12.0]),
    np.array([10.0]),
    np.array([80.0]),
    np.array([1013.0]),
)
assert 1.3e-3 < s[0] / (1.24 * 1004.67 * 8 * 1.97) < 1.5e-3, s
# 100 W/m² for a day into 1 m
day = np.arange(21000, 21000 + 400)
first = (
    int((np.datetime64("2008-06-01") - np.datetime64("1950-01-01")).astype(int)) - 21000
)
r = dict(
    day=day,
    **{
        k: np.full(400, 100.0)
        for k in ("sea", "layer", "wind", "net", "sun", "humidity")
    },
    water=np.ones((400, 9)),
    depth=z,
)
assert first > 0
close(summers(r, 5, (2008,))["heat"][0], np.arange(5) * 100 * 86400 / HEAT_CAPACITY)
print("layer, fluxes and heat")
