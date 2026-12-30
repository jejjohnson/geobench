"""Checks of the map and of `model.py`, against small steps, gaussx and dense formulas.

PYTHONPATH=../../src uv run --project ../gp-ships-and-drifters --locked python check.py
"""

import gaussx_infer as gi
import jax.numpy as jnp
import lineax as lx
import numpy as np
from balloons import EARTH, lambert, maps
from model import (
    HEIGHTS,
    WINDS,
    covariance,
    evidence,
    first_settings,
    predict,
    push_of,
    readings,
)


# the map keeps angles, and its scale and its turning are those of small steps
lat, lon, step = np.array([25.0, 40.0, 56.0]), np.array([-125.0, -97.0, -62.0]), 1e-5
x, scale, turn = lambert(lat, lon)
north = (lambert(lat + step, lon)[0] - x) / (EARTH * np.radians(step))
east = (lambert(lat, lon + step)[0] - x) / (
    EARTH * np.cos(np.radians(lat)) * np.radians(step)
)[:, None]
assert (
    abs(np.hypot(*north.T) - scale).max() < 1e-5
    and abs(np.hypot(*east.T) - scale).max() < 1e-5
)
assert (
    abs((north / scale[:, None]) - np.stack([-np.sin(turn), np.cos(turn)], -1)).max()
    < 1e-5
)
assert (
    abs((east / scale[:, None]) - np.stack([np.cos(turn), np.sin(turn)], -1)).max()
    < 1e-5
)
print("the map is conformal, and winds are turned as it says")

# heights and winds: covariances against small steps of the height's kernel
got = maps()
few = {
    k: v[:, :6] if k in ("height", "wind") else v if k == "day" else v[:6]
    for k, v in got.items()
}
x, push = jnp.asarray(few["x"]), push_of(few)
s = first_settings("balance", 1.0) | dict(rest_size=-20.0, other_size=-20.0)
K = covariance("balance", s, x, push)[0]
h = 1e-3
moved = jnp.concatenate(
    [
        x + jnp.array([0, h]),
        x - jnp.array([0, h]),
        x + jnp.array([h, 0]),
        x - jnp.array([h, 0]),
    ]
)
big = covariance("balance", s, jnp.concatenate([x, moved]), jnp.ones(30))[0][:30, :30]
D = np.zeros((18, 30))
D[np.arange(6), np.arange(6)] = 1
for n in range(6):
    D[6 + 2 * n, [6 + n, 12 + n]] = np.array([-1, 1]) * push[n] / (2 * h)
    D[7 + 2 * n, [18 + n, 24 + n]] = np.array([1, -1]) * push[n] / (2 * h)
assert abs(D @ big @ D.T - K).max() < 1e-2 * abs(K).max() ** 0.5
print("winds are the turned slope of the height, times g/f")

# a turned slope is free of divergence, and a slope of rotation: the operators annihilate the covariance with a far reading
for kind, signs in (("turned", (1, 1)), ("slope", (1, -1))):
    s = first_settings(kind, 1.0)
    at = jnp.array([[0.0, 0], [h, 0], [-h, 0], [0, h], [0, -h], [0.7, 0.4]])
    C = np.asarray(covariance(kind, s, at, None)[0]).reshape(6, 2, 6, 2)[:, :, 5]
    first, second = (0, 1) if kind == "turned" else (1, 0)
    total = signs[0] * (C[1, first] - C[2, first]) / (2 * h) + signs[1] * (
        C[3, second] - C[4, second]
    ) / (2 * h)
    assert abs(total).max() < 1e-3 * abs(C[1] - C[2]).max() / (2 * h)
print("no divergence in a turned slope, no rotation in a slope")

# the evidence with missing readings is gaussx's for the readings that are there
for kind in (*WINDS, *HEIGHTS):
    K, noise = covariance(
        kind, first_settings(kind, 1.0), jnp.asarray(got["x"]), push_of(got)
    )
    y = readings(kind, got)[3]
    a = np.isfinite(y)
    dense = np.asarray(K)[np.ix_(a, a)] + np.diag(np.asarray(noise)[a])
    theirs = gi.gaussian_log_prob(
        jnp.zeros(a.sum()),
        lx.MatrixLinearOperator(jnp.asarray(dense), lx.positive_semidefinite_tag),
        jnp.asarray(y[a]),
    )
    assert abs(evidence(K, noise, jnp.asarray(y[None])) - theirs) < 1e-6
    given, asked = np.nonzero(a)[0][5:], np.nonzero(a)[0][:5]
    mean, var = predict(np.asarray(K), np.asarray(noise), y, given, asked)
    precision = np.linalg.inv(dense)[:5]
    assert abs(var - np.diag(np.linalg.inv(precision[:, :5]))).max() < 1e-6
    assert (
        abs(mean + np.linalg.solve(precision[:, :5], precision[:, 5:] @ y[given])).max()
        < 1e-6
    )
print("all good")
