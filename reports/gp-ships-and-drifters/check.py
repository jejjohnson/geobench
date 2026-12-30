"""The three ways against an answer without any sampling: the posterior of the settings on a grid.

PYTHONPATH=../../src uv run --locked python check.py
"""

import json

import jax.numpy as jnp
import numpy as np
from model import HERE, JITTER, PRIOR, curve, gp, readings


def grid(d, sizes, widths, noises):
    """p(size, width, noise | y) at every point, with the mean integrated out in closed form."""
    days, y = d.T
    out = np.empty((len(sizes), len(widths), len(noises)))
    for j, width in enumerate(widths):
        a = np.sqrt(3) * abs(days[:, None] - days) / width
        for i, size in enumerate(sizes):
            K = (
                size**2 * (1 + a) * np.exp(-a)
                + PRIOR["mean"][1] ** 2
                + JITTER * np.eye(len(y))
            )
            values, vectors = np.linalg.eigh(K)
            v = values[:, None] + noises**2
            out[i, j] = -0.5 * (
                ((vectors.T @ (y - PRIOR["mean"][0])) ** 2)[:, None] / v + np.log(v)
            ).sum(0)
    for axis, (name, x) in enumerate(
        dict(size=sizes, width=widths, noise=noises).items()
    ):
        term = -0.5 * ((np.log(x) - np.log(PRIOR[name][0])) / PRIOR[name][1]) ** 2
        out += term.reshape([-1 if k == axis else 1 for k in range(3)])
    p = np.exp(out - out.max())
    return p / p.sum()


said = json.loads((HERE / "fits/ways.json").read_text())
axes = dict(
    size=np.geomspace(0.3, 14, 60),
    width=np.geomspace(0.3, 70, 60),
    noise=np.geomspace(0.004, 5, 80),
)
for name, d in readings().items():
    p = grid(d, *axes.values())
    for k, (setting, x) in enumerate(axes.items()):
        share = np.cumsum(p.sum(tuple({0, 1, 2} - {k})))
        exact = np.exp(
            np.interp(
                (0.05, 0.5, 0.95), share - 0.5 * np.diff(share, prepend=0), np.log(x)
            )
        )
        for way in ("marginal", "centred", "noncentred"):
            cost = said[f"{name}_{way}"]
            off = np.log(np.array(cost["middle"][setting]) / exact)
            print(
                name,
                setting,
                way,
                exact.round(3),
                np.array(cost["middle"][setting]).round(3),
                "off by",
                off.round(2),
            )
            # the medians, in units of the Monte Carlo error of a median, from the spread and the independent draws
            spread = np.log(exact[2] / exact[0]) / 3.29
            assert (
                abs(off[1]) < 4 * 1.25 * spread / np.sqrt(cost["ess"][setting]) + 0.02
            ), "a median is off"

# the curve and the evidence against dense algebra
days, y = readings()["ships"].T
theta = dict(mean=24.0, size=1.7, width=4.5, noise=1.5)
matern = lambda a, b: (
    1.7**2
    * (1 + np.sqrt(3) * abs(a[:, None] - b) / 4.5)
    * np.exp(-np.sqrt(3) * abs(a[:, None] - b) / 4.5)
)
A = matern(days, days) + (1.5**2 + JITTER) * np.eye(len(y))
new = np.array([3.0, 20.2, 46.9])
m, v = curve(theta, jnp.asarray(days), jnp.asarray(y), jnp.asarray(new))
np.testing.assert_allclose(
    m, 24 + matern(new, days) @ np.linalg.solve(A, y - 24), atol=1e-8
)
np.testing.assert_allclose(
    v,
    1.7**2 - np.sum(matern(new, days) * np.linalg.solve(A, matern(days, new)).T, 1),
    atol=1e-5,
)
dense = -0.5 * (
    (y - 24) @ np.linalg.solve(A, y - 24)
    + np.linalg.slogdet(A)[1]
    + len(y) * np.log(2 * np.pi)
)
np.testing.assert_allclose(
    gp(theta, jnp.asarray(days)).log_marginal(jnp.asarray(y), 1.5**2), dense, atol=1e-8
)

# the errors of the ships are alike from one reading to the next: more than in all but a few of 10,000 shuffled records
ships, drifters = (readings()[name] for name in ("ships", "drifters"))
off = ships[:, 1] - np.interp(ships[:, 0], *drifters.T)
off -= off.mean()
lag = lambda e: (e[1:] * e[:-1]).sum() / (e**2).sum()
rng = np.random.default_rng(0)
chance = np.mean([lag(rng.permutation(off)) >= lag(off) for _ in range(10_000)])
print(
    f"ships minus drifters, correlation of neighbours: {lag(off):.2f}, by chance {chance:.3f}"
)
assert lag(off) > 0.2 and chance < 0.05
print("all good")
