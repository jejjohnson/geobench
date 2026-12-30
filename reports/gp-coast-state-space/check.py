"""The filter, the forecast, the walk back and the jumps against the dense covariance, on 40 invented days.

pixi run python reports/gp-coast-state-space/check.py
"""

import numpy as np
from scipy.linalg import block_diag

import model


rng = np.random.default_rng(0)
sea = model.coast(model.FIRST_GUESS)
T, S, D, G = 40, len(sea.A), len(sea.K), sea.at.shape[1]
F, H = block_diag(sea.A, np.diag(sea.fade)), model.reading(sea)
# the covariance of all days, cov[z_a, z_b] = F^(a − b) K
power = [np.eye(D)]
for _ in range(T):
    power.append(F @ power[-1])
full = np.block(
    [
        [power[a - b] @ sea.K if a >= b else sea.K @ power[b - a].T for b in range(T)]
        for a in range(T)
    ]
)
HH = np.kron(np.eye(T), H)
C = HH @ full @ HH.T + sea.noise**2 * np.eye(T * G)
y = (np.linalg.cholesky(C) @ rng.normal(size=T * G)).reshape(T, G)
y[20:, 7] += 6
y[rng.random(y.shape) < 0.1] = np.nan
y[11] = np.nan  # a day on which nobody calls in
seen = np.isfinite(y).ravel()
Ci = np.linalg.inv(C[np.ix_(seen, seen)])
v = y.ravel()[seen]
dense = -0.5 * (v @ Ci @ v - np.linalg.slogdet(Ci)[1] + seen.sum() * np.log(2 * np.pi))
run = model.filter(sea, y)
print("score", run.score, dense)
assert abs(run.score - dense) < 1e-8
E = np.kron(np.eye(T), np.eye(D)[:S] + np.eye(D)[S : 2 * S])
cross = E @ full @ HH.T[:, seen]
mean, bar = model.smooth(sea, run, y)
prior = np.einsum("ij,jk,ik->i", E, full, E)
print(
    "map",
    abs(mean.ravel() - cross @ Ci @ v).max(),
    abs(bar.ravel() ** 2 - prior + np.einsum("ij,jk,ik->i", cross, Ci, cross)).max(),
)
assert np.allclose(mean.ravel(), cross @ Ci @ v, atol=1e-6)
assert np.allclose(
    bar.ravel() ** 2, prior - np.einsum("ij,jk,ik->i", cross, Ci, cross), atol=1e-6
)
gain, size = model.jumps(sea, run, y)
for g, day in ((7, 20), (0, 3), (11, 30)):
    x = np.zeros((T, G))
    x[day:, g] = 1
    x = x.ravel()[seen]
    r, n = x @ Ci @ v, x @ Ci @ x
    assert np.isclose(
        gain[day, g], 0.5 * (r**2 / (n + 1 / 25) - np.log1p(25 * n))
    ) and np.isclose(size[day, g], r / (n + 1 / 25))
said, bars = model.ahead(sea, model.filter(sea, y[:35]), np.array([34]), 3)
old = seen & (np.arange(T * G) < 35 * G)
Co = np.linalg.inv(C[np.ix_(old, old)])
row = C[37 * G : 38 * G][:, old]
assert np.allclose(said[2, 0], row @ Co @ y.ravel()[old]) and np.allclose(
    bars[2, 0] ** 2, np.diag(C)[:G] - np.einsum("ij,jk,ik->i", row, Co, row)
)
print("all agree")
