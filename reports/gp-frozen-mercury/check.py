"""Checks of `model.py`: expectation propagation against an exact GP and against sampling.

PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import jax
import numpy as np
from model import (
    CONFIG,
    FROZEN,
    GONE,
    LIMIT,
    NONE,
    SEEN,
    days_of,
    evidence,
    prior,
    sites,
)
from scipy.special import logsumexp, ndtr


rng = np.random.default_rng(0)
p = dict(level=-36.0, bend=15.0, winter=2.0, size=6.0, length=3.0, noise=1.5, lost=0.2)
m0, K = (np.asarray(a) for a in prior(p))
n = CONFIG["days"]

# without a frozen day, it is an ordinary GP
y, kind = m0 + 5 * rng.standard_normal(n), np.where(rng.random(n) < 0.7, SEEN, NONE)
row = kind == SEEN
C, r = K[np.ix_(row, row)] + p["noise"] ** 2 * np.eye(row.sum()), (y - m0)[row]
exact = -0.5 * (r @ np.linalg.solve(C, r) + np.linalg.slogdet(2 * np.pi * C)[1])
print("evidence", float(evidence(y, kind, p)), "exact", exact)
assert abs(float(evidence(y, kind, p)) - exact) < 1e-8

# six days: two numbers, two frozen, and two without a reason, against 2 million draws from the prior
# the last one lies in the warm end of the winter, where its site has a negative precision
days, what = (
    np.array([50, 51, 52, 54, 55, 125]),
    np.array([SEEN, FROZEN, FROZEN, GONE, SEEN, GONE]),
)
kind = np.full(n, NONE)
kind[days] = what
y = np.full(n, -37.0)
f = (
    m0[days]
    + rng.standard_normal((2_000_000, 6)) @ np.linalg.cholesky(K[np.ix_(days, days)]).T
)
seen, frozen = (
    -0.5 * ((y[days] - f) / p["noise"]) ** 2
    - 0.5 * np.log(2 * np.pi * p["noise"] ** 2)
    + np.log1p(-p["lost"]),
    ndtr((LIMIT - f) / p["noise"]),
)
each = np.where(
    what == SEEN,
    seen,
    np.log(
        np.where(what == GONE, p["lost"] + (1 - p["lost"]) * frozen, frozen) + 1e-300
    ),
).sum(1)
w = np.exp(each - logsumexp(each))
mean, var = w @ f, w @ (f - w @ f) ** 2
print(
    "evidence", float(evidence(y, kind, p)), "draws", logsumexp(each) - np.log(len(f))
)
assert abs(float(evidence(y, kind, p)) - logsumexp(each) + np.log(len(f))) < 0.02
got, got_var, *_ = days_of(y, kind, p)
print(
    "means",
    np.asarray(got)[days],
    mean,
    "spreads",
    np.sqrt(np.asarray(got_var)[days]),
    np.sqrt(var),
)
assert (
    abs(np.asarray(got)[days] - mean).max() < 0.1
    and abs(np.sqrt(np.asarray(got_var)[days]) - np.sqrt(var)).max() < 0.1
)

# the slope, which leaves the sites alone, against a difference
step = 1e-4
slope = jax.grad(lambda s: evidence(y, kind, p | dict(size=s)))(p["size"])
difference = (
    evidence(y, kind, p | dict(size=p["size"] + step))
    - evidence(y, kind, p | dict(size=p["size"] - step))
) / (2 * step)
print(
    "slope",
    float(slope),
    "difference",
    float(difference),
    "sites",
    np.asarray(sites(y, kind, p)[0])[days],
)
assert sites(y, kind, p)[0][125] < 0 and abs(float(slope) - float(difference)) < 1e-4
print("all good")
