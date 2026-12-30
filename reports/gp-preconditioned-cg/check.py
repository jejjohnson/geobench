"""The fast products, the preconditioner, the solver and the slopes of `fit.py` against dense algebra, on 700 readings.

pixi run python reports/gp-preconditioned-cg/check.py
"""

import model
import numpy as np
from explain import log_determinants
from fit import score
from model import FIRST_GUESS as s


sea = model.ships()
one = sea.pick(np.flatnonzero(sea.year == 2016)[::7])
x, y, N = one.where, model.around(one, model.trend(sea)), len(one.co2)
A = model.kernel(x, x, s) + s.noise**2 * np.eye(N)
rng = np.random.default_rng(0)
Z = rng.normal(size=(N, 3))
assert np.allclose(model.times_readings(x, s, Z), A @ Z, atol=0.02)
assert np.allclose(
    model.times_kernel(x[:90], x, s, Z), model.kernel(x[:90], x, s) @ Z, atol=0.02
)
ready = model.prepare(x, s, 200)
P = ready.factor @ ready.factor.T + s.noise**2 * np.eye(N)
assert np.allclose(ready.solve(Z), np.linalg.solve(P, Z)) and np.isclose(
    ready.logdet(), np.linalg.slogdet(P)[1]
)
dense = np.linalg.solve(A, np.column_stack([y, Z]))
v, left = model.solve(
    lambda q: model.times_readings(x, s, q), ready, np.column_stack([y, Z]), 1e-5
)
print(
    len(left) - 1,
    "steps, largest error of the map",
    np.abs((A - s.noise**2 * np.eye(N)) @ (v - dense)).max(),
)
assert np.abs((A - s.noise**2 * np.eye(N)) @ (v - dense)).max() < 0.01
probes = log_determinants(A, model.prepare(x, s, 500), rng.choice([-1.0, 1.0], (N, 64)))
print(
    "log-determinant",
    probes.mean(),
    "+-",
    probes.std() / 8,
    "exact",
    np.linalg.slogdet(A)[1],
)
assert abs(probes.mean() - np.linalg.slogdet(A)[1]) < 5 * probes.std() / 8
logs = np.log(s)
value, slopes = score(x, y, logs)
assert np.isclose(
    value, -0.5 * (y @ dense[:, 0] + np.linalg.slogdet(A)[1] + N * np.log(2 * np.pi))
)
steps = 1e-5 * np.eye(len(logs))
assert np.allclose(
    slopes,
    [(score(x, y, logs + e)[0] - score(x, y, logs - e)[0]) / 2e-5 for e in steps],
    rtol=1e-4,
)
print("all agree")
