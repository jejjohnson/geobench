"""The settings, from the ten days before the map: nothing here has seen the days that we use later.

Both parts of the prior are fitted to cells of ASCAT with the exact evidence: the weather to 1,400 random cells, and then the
squalls to about 1,400 cells in 90 groups, because from cells far apart nobody can learn what the wind does within 100 km.
We do this five times and take the median. Then we ask how far a buoy and a speed of
an altimeter are from what ASCAT saw at the same place.
"""

import json

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as so
from jax.scipy.linalg import solve_triangular
from model import (
    HERE,
    SEED,
    START,
    altimeters,
    ask_buoys,
    buoys,
    matern,
    scatterometer,
    squalls,
)
from scipy.spatial import cKDTree

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


NAMES = [
    "size",
    "reach_east",
    "reach_north",
    "hours",
    "mean",
    "squall_size",
    "squall_reach",
    "squall_hours",
]
FIRST = np.array(CONFIG["first"])
SCALE = np.array(CONFIG["scale"])  # an hour counts like 25 km
NOISE = CONFIG["noise"]  # m/s, of ASCAT itself


def evidence(p, x, y, nugget):
    root = jnp.linalg.cholesky(
        matern(p, x, x)
        + (squalls(p, x, x) if nugget is None else 0.0)
        + (NOISE if nugget is None else nugget) ** 2 * jnp.eye(len(x))
    )
    r = solve_triangular(root, y - p[4], lower=True)
    return (
        -0.5 * r @ r
        - jnp.log(jnp.diag(root)).sum()
        - 0.5 * len(y) * jnp.log(2 * jnp.pi)
    )


def climb(loss, start):
    down = jax.jit(jax.value_and_grad(loss))
    return so.minimize(
        lambda q: [np.asarray(v, float) for v in down(q)],
        start,
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=100),
    ).x


def weather(x, y):
    """The large part from cells that are far apart, where a squall is only noise of an own size."""
    whole = lambda q: jnp.concatenate([jnp.exp(q[:4]), q[4:5], jnp.array(FIRST[5:])])
    q = climb(
        lambda q: -evidence(whole(q), x, y, jnp.exp(q[5])),
        np.r_[np.log(FIRST[:4]), 0.0, 0.0],
    )
    return np.asarray(whole(jnp.asarray(q)))


def small(p, x, y):
    """Then the squalls from cells that are close to each other, with the large part as it is."""
    whole = lambda q: jnp.concatenate([jnp.asarray(p[:5]), jnp.exp(q)])
    q = climb(lambda q: -evidence(whole(q), x, y, None), np.log(FIRST[5:]))
    return np.asarray(whole(jnp.asarray(q)))


def groups(x, rng):
    tree, picked = cKDTree(x * SCALE), set()
    for centre in rng.choice(len(x), 90, replace=False):
        near = np.array(tree.query_ball_point(x[centre] * SCALE, 400))
        picked |= set(rng.choice(near, min(16, len(near)), replace=False).tolist())
    return np.sort(list(picked))


if __name__ == "__main__":
    x, wind, _ = scatterometer(0.0, START)
    rng = np.random.default_rng(SEED)
    fits = []
    for _ in range(5):
        apart, close = rng.choice(len(x), 1400, replace=False), groups(x, rng)
        fits.append(
            [
                small(
                    weather(jnp.asarray(x[apart]), jnp.asarray(wind[apart, c])),
                    jnp.asarray(x[close]),
                    jnp.asarray(wind[close, c]),
                )
                for c in range(2)
            ]
        )
        print(len(close), np.round(fits[-1], 2).tolist(), flush=True)
    fits = np.array(fits)
    p = np.median(fits, 0)

    # a buoy: what is left between its daily mean and the field that ASCAT saw, less what the field itself doesn't know
    some = rng.choice(len(x), 6000, replace=False)
    field = ask_buoys(p, x[some], wind[some], p[:, 5])
    at, said, _ = buoys(0.0, START)
    known = np.stack(
        [np.diag(field.cov(jnp.asarray(at), jnp.asarray(at))[c]) for c in range(2)], 1
    )
    error = said - np.asarray(field.mean(jnp.asarray(at)))
    buoy = np.sqrt((error**2 - known).mean(0))

    # an altimeter: the mean speed of 200 km against the mean of ASCAT's speeds in the same cells within an hour
    read = altimeters(0.0, START)
    tree = cKDTree(x * SCALE)
    far, near = tree.query(read.where * SCALE)
    met = (far < 32).all(1)
    gap = read.speed[met] - np.hypot(*wind[near[met]].transpose(2, 0, 1)).mean(1)
    out = dict(
        columns=NAMES, east=p[0].round(3).tolist(), north=p[1].round(3).tolist(), fits=fits.round(3).tolist(),
        buoy=buoy.round(3).tolist(), speed=round(float(gap.std()), 3), speed_bias=round(float(gap.mean()), 3), met=int(met.sum()), buoy_days=len(at),
        readings=len(read.speed),
    )  # fmt: skip
    (HERE / "fits").mkdir(exist_ok=True)
    (HERE / "fits/settings.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "fits"})
