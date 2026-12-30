"""Compare `model.py` with the dense formulas on every 60th reading: `pixi run python check.py`.

Needs `data/`. Takes a few seconds.
"""

import numpy as np
from model import (
    GUESS,
    NAMES,
    Fixed,
    Random,
    Weights,
    exact_map,
    exact_score,
    kernel,
    readings,
)


where, hpa, _ = (part[::60] for part in readings())
y = hpa - hpa.mean()
N, places = len(y), where[::7] + 5.0


def slopes_agree(score):
    slopes = score(GUESS)[1]
    for name, slope in zip(NAMES, slopes, strict=True):
        up, down = (
            score(GUESS | {name: GUESS[name] * np.exp(e)})[0] for e in (1e-4, -1e-4)
        )
        np.testing.assert_allclose(slope, (up - down) / 2e-4, rtol=1e-4, atol=1e-3)


def dense(U, U_new):
    """Score, mean and variance from the full table U Uᵀ + σ² I."""
    A = U @ U.T + GUESS["noise"] ** 2 * np.eye(N)
    score = -0.5 * (
        y @ np.linalg.solve(A, y) + np.linalg.slogdet(A)[1] + N * np.log(2 * np.pi)
    )
    cross = U_new @ U.T
    return (
        score,
        cross @ np.linalg.solve(A, y),
        (U_new**2).sum(axis=1)
        - np.einsum("gn,ng->g", cross, np.linalg.solve(A, cross.T)),
    )


fixed, random = Fixed((4510, 4510, 114.6), (6, 6, 9)), Random(300, 0)
sums = fixed.pass_over(where, y)
U, U_new = fixed(GUESS, where), fixed(GUESS, places)
for ours, theirs in (
    ((fixed.score(GUESS, sums)[0], *Weights(U.T @ U, U.T @ y, y @ y, N, GUESS["noise"]).map(U_new)), dense(U, U_new)),
    ((random.score(GUESS, where, y)[0], *Weights(*random.pass_over(GUESS, where, y), GUESS["noise"]).map(random(GUESS, places))), dense(random(GUESS, where), random(GUESS, places))),
):  # fmt: skip
    for a, b in zip(ours, theirs, strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
slopes_agree(lambda theta: fixed.score(theta, sums))
slopes_agree(lambda theta: random.score(theta, where, y))
slopes_agree(lambda theta: exact_score(theta, where, y))

# many waves in a wide box give the kernel back
many = Fixed((6000, 6000, 160), (24, 24, 40))(GUESS, where[:40])
np.testing.assert_allclose(
    many @ many.T, kernel(GUESS, where[:40], where[:40]), atol=2.0
)
mean, variance = exact_map(GUESS, where, y, where)
assert np.abs(mean - y).max() < 5 and (variance > 0).all()
print("model.py agrees with the dense formulas")
