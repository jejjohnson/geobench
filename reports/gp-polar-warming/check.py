"""Compare `model.py` with the dense formulas on every 350th reading: `pixi run python check.py`.

Needs `data/`. Takes a few seconds.
"""

import numpy as np
from model import (
    GUESS,
    NAMES,
    NORTH,
    Cap,
    Summary,
    Waves,
    exact,
    harmonics,
    in_time,
    kernel,
    readings,
    spectrum,
)

from geobench.tutorials.globe import on_globe


places, days, kelvin, _ = (part[::350] for part in readings())
y = kelvin - kelvin.mean()
N, new, new_days = len(y), places[::9][::-1], days[::9]
theta = GUESS | dict(memory=6.0)

# the harmonics are orthonormal, and their spectrum adds up to the kernel
z, w = np.polynomial.legendre.leggauss(12)
grid = on_globe(
    np.repeat(np.degrees(np.arcsin(z)), 24), np.tile(np.arange(24) * 15.0, 12)
)
Y = harmonics(grid, 8)
np.testing.assert_allclose(
    (Y.T * np.repeat(w, 24) * 2 * np.pi / 24) @ Y, np.eye(81), atol=1e-12
)
assert 0.999 < (spectrum(0.45, 25) * (2 * np.arange(26) + 1)).sum() / (4 * np.pi) < 1

# with many waves and room at the ends, the waves give the kernel in time back
waves, days_apart = Waves(-25.0, 50.0, 300), np.linspace(0, 25, 40)
phi = waves(days_apart)
back = phi @ np.linalg.solve(waves.covariance(4.0), phi.T)
np.testing.assert_allclose(
    back, in_time(np.abs(np.subtract.outer(days_apart, days_apart)) / 4.0), atol=1e-3
)


def dense(U, U_new, prior):
    """The bound, and the map, from the full table U Uᵀ + σ² I."""
    noise, size = theta["noise"], theta["size"]
    A = U @ U.T + noise**2 * np.eye(N)
    score = -0.5 * (
        y @ np.linalg.solve(A, y) + np.linalg.slogdet(A)[1] + N * np.log(2 * np.pi)
    )
    lost = N * size**2 - (U**2).sum()
    cross = U_new @ U.T
    variance = (U_new**2).sum(1) - np.einsum(
        "gn,ng->g", cross, np.linalg.solve(A, cross.T)
    )
    if not prior:
        score, variance = (
            score - lost / (2 * noise**2),
            variance + size**2 - (U_new**2).sum(1),
        )
    return score, cross @ np.linalg.solve(A, y), variance


for summary in (Summary(6, Waves(-8.0, 33.0, 4)), Cap(9, Waves(-8.0, 33.0, 4), theta)):
    sums = summary.pass_over(places, days, y)
    U, U_new = (
        summary.whiten(theta, summary.bare(*at))
        for at in ((places, days), (new, new_days))
    )
    for prior in (False, True):
        solved = summary.solve(theta, sums, prior)
        for ours, theirs in zip(
            (solved.score, *solved.map(new, new_days)),
            dense(U, U_new, prior),
            strict=True,
        ):
            np.testing.assert_allclose(ours, theirs, rtol=1e-6, atol=1e-6)
        if isinstance(summary, Cap):
            continue
        for name, slope in zip(NAMES, solved.slopes(), strict=True):
            up, down = (
                summary.solve(
                    theta | {name: theta[name] * np.exp(e)}, sums, prior
                ).score
                for e in (1e-4, -1e-4)
            )
            np.testing.assert_allclose(slope, (up - down) / 2e-4, rtol=1e-4, atol=1e-3)

# the bound is below the exact score, and comes closer with more numbers
top = exact(theta, places, days, y)
gaps = [
    top
    - (s := Summary(L, Waves(-10.0, 35.0, F)))
    .solve(theta, s.pass_over(places, days, y))
    .score
    for L, F in ((4, 4), (8, 8), (14, 12))
]
assert gaps[0] > gaps[1] > gaps[2] > 0, gaps
# in the cap, its mixtures do nearly what all harmonics do
north = places[:, 2] > NORTH
some = [
    s.solve(theta, s.pass_over(places[north], days[north], y[north])).score
    for s in (
        Summary(12, Waves(-8.0, 33.0, 6)),
        Cap(12, Waves(-8.0, 33.0, 6), theta, cut=1e-4),
    )
]
np.testing.assert_allclose(*some, rtol=0.02)
assert (
    kernel(theta, places[:5], days[:5], places[:5], days[:5]).diagonal()
    == theta["size"] ** 2
).all()
print(
    "model.py agrees with the dense formulas; gaps",
    np.round(gaps, 1),
    "cap",
    np.round(some, 1),
)
