"""Checks of the fault, the waves and the emulator, against published numbers, pyrox and random draws.

PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import jax
import jax.numpy as jnp
import kernellib as kl
import numpy as np
from fault import thrust
from misfit import OWN, SPOTS, as_row, compare
from model import BACK, fit, improvement, path, predict
from ocean import G, _run, simulate
from pyrox_gp import GPPrior


# Okada (1985), table 2, case 2: x = 2, y = 3, depth 4, dip 70°, length 3, width 2, dip-slip
assert abs(thrust(2.0, 3.0, 4.0, np.radians(70), 3.0, 2.0) + 3.564e-2) < 1e-5
print("the uplift is Okada's")

# on a flat ocean a hump falls apart in two halves that travel with √(gh), and no water is lost
depth, cell, step = (
    np.full((40, 400), 4000.0, np.float32),
    np.float32(1e4),
    np.float32(20.0),
)
depth[[0, -1]] = 0  # walls, so that waves leave only to the west and east
hump = np.exp(-0.5 * ((np.arange(400) - 200) / 8) ** 2)[None] * np.ones((40, 1))
row = np.arange(400)
numbers = (
    depth,
    np.full((40, 1), cell),
    cell,
    step,
    np.zeros((40, 1), np.float32),
    (np.full(400, 20), row),
)
after = np.asarray(_run(jnp.asarray(hump, jnp.float32), numbers, 3, 71))[-1]
moved = np.sqrt(G * 4000) * 70 * 60 / 1e4
theirs = sum(0.5 * np.exp(-0.5 * ((row - 200 - s * moved) / 8) ** 2) for s in (-1, 1))
assert abs(after - theirs).max() < 0.02 and abs(after.sum() / hump[0].sum() - 1) < 1e-3
print("waves travel as they should")

# the share that is missed, against a least-squares fit
waves = simulate([238.0, 104.0, 395.0, 107.0], "near", SPOTS).astype(float)
share, slip, slower = compare(waves)
x = np.asarray(as_row(waves, slower))
own = np.linalg.lstsq(x[:, None], OWN, rcond=None)[0][0]
assert (
    abs(own - slip) < 1e-6
    and abs(np.linalg.norm(OWN - own * x) - share) < 1e-6
    and abs(np.linalg.norm(OWN) - 1) < 1e-12
)
print("the slip is the best one")

# the emulator with free rows, against pyrox on the runs that are there
rng = np.random.default_rng(0)
X, there = rng.random((14, 4)), np.arange(14) < 9
y = jnp.asarray(np.where(there, np.sin(3 * X).sum(1), 0.0))
X, new = (
    jnp.asarray(np.where(there[:, None], X, 9 + np.arange(14)[:, None])),
    jnp.asarray(rng.random((6, 4))),
)
flat = fit(X, y, jnp.asarray(there))
mean, sd = predict(flat, X, y, jnp.asarray(there), new)
s = BACK(flat)
prior = GPPrior(
    kl.Matern(
        nu=2.5, lengthscale=jnp.exp(s["length"]), variance=jnp.exp(2 * s["size"])
    ),
    X[:9],
    jitter=0.0,
)
theirs = prior.condition(y[:9] - s["mean"], jnp.exp(2 * s["noise"]))
assert (
    abs(mean - s["mean"] - theirs.predict_mean(new)).max() < 1e-6
    and abs(sd**2 - theirs.predict_var(new)).max() < 1e-6
)
print("the emulator is pyrox's")

# draws have the emulator's mean and spread, and the expected improvement is the average one
draws = jax.vmap(lambda key: path(flat, X, y, jnp.asarray(there), new, key))(
    jax.random.split(jax.random.key(1), 4000)
)
assert (abs(draws.mean(0) - mean) < 0.08 * sd + 1e-3).all() and (
    abs(draws.std(0) / sd - 1) < 0.08
).all()
best = float(y[:9].min()) + 0.5
z = jnp.asarray(rng.normal(size=(400000, 1)))
assert (
    abs(
        jnp.maximum(best - mean - sd * z, 0).mean(0) - improvement(mean, sd, best)
    ).max()
    < 0.01 * sd.max()
)
print("all good")
