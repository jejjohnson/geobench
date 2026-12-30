"""Compare `model.py` and `hide.py` with the dense formulas on every 30th reading of the storm: `pixi run python check.py`.

Needs `data/` and `fits/settings.json`. Takes a few seconds.
"""

import numpy as np
from hide import without_each
from model import (
    STORM,
    Stopped,
    covariance,
    finish,
    kernel,
    readings,
    scaled,
    score,
    settings,
)


theta = settings()
rows, satellite = (part[::30] for part in readings(STORM))
a, height = scaled(theta, rows), rows[:, 3]
y = height / height.mean() - 1
A, places = covariance(theta, a), a[::7] + 0.1
cross = kernel(theta, places, a)
near = dict(rtol=0, atol=1e-9)

# the kernel, entry by entry, with the distance written out
i, j = 3, 200
r = np.sqrt(3 * ((a[i] - a[j]) ** 2).sum())
np.testing.assert_allclose(
    A[i, j], theta["size"] ** 2 * (1 + r) * np.exp(-r), rtol=1e-10
)

# readings first, then steps: directions that are conjugate, and the dense posterior of the sums that they are
solve = Stopped(theta, a, y, 30)
for _ in range(20):
    solve.read()
for _ in range(10):
    solve.step(A)
S = solve.S
np.testing.assert_allclose(S.T @ A @ S, np.eye(30), **near)
C = S @ np.linalg.solve(S.T @ A @ S, S.T)
means, totals = solve.map(cross)
np.testing.assert_allclose(means[:, -1], cross @ C @ y, **near)
np.testing.assert_allclose(
    totals[:, -1],
    theta["size"] ** 2 - np.einsum("gn,nm,gm->g", cross, C, cross),
    **near,
)

# all the directions give the finished answer
whole = Stopped(theta, a, y, len(y))
for _ in y:
    whole.read()
for ours, exact in zip(
    (v[:, -1] for v in whole.map(cross)), finish(theta, a, y, places), strict=True
):
    np.testing.assert_allclose(ours, exact, **near)

# hiding a satellite through the inverse of the whole day, against solving without it
for s, (mean, variance, typical) in without_each(theta, a, height, satellite).items():
    h = satellite == s
    direct = finish(theta, a[~h], height[~h] / height[~h].mean() - 1, a[h])
    np.testing.assert_allclose(typical, height[~h].mean())
    np.testing.assert_allclose(mean, direct[0], **near)
    np.testing.assert_allclose(variance, direct[1], **near)

# the slopes of the score, against differences
value, slopes = score(theta, rows[:, :3], y)
for name, slope in zip(theta, slopes, strict=True):
    up, down = (
        score(theta | {name: theta[name] * np.exp(e)}, rows[:, :3], y)[0]
        for e in (1e-5, -1e-5)
    )
    np.testing.assert_allclose(slope, (up - down) / 2e-5, rtol=1e-4, atol=1e-3)
print("model.py and hide.py agree with the dense formulas")
