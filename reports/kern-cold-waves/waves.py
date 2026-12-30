"""Cold waves near the equator: the line of data, seven buoys, and a kernel of the difference with a tilt."""

from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
EVERY = CONFIG["every"]  # days between two readings of a buoy
BUOYS = slice(*CONFIG["buoys"])  # every 6 degrees
SHORTEST = CONFIG[
    "shortest"
]  # the shortest length that we allow, in degrees: one cell of the table
EQUAL = CONFIG["equal"]  # nats: two settings this close are equally good


def line():
    """Longitudes, days, and the temperature as a table of days by longitudes."""
    with np.load(HERE / "data/line.npz") as d:
        return (
            d["longitude"],
            np.arange(len(d["sea"]), dtype=float),
            d["sea"].astype(float),
        )


def pairs(longitude, days):
    """Every (longitude, day), day by day."""
    return np.stack(np.meshgrid(longitude, days), -1).reshape(-1, 2)


def readings():
    """What the buoys read: inputs, temperatures, and which cells of the table they are."""
    longitude, days, sea = line()
    seen = np.zeros(sea.shape, bool)
    seen[1::EVERY, BUOYS] = True
    return pairs(longitude, days)[seen.ravel()], sea[seen], seen


def hidden():
    """The cells between the first and the last buoy that no buoy has read."""
    longitude, _, _ = line()
    _, _, seen = readings()
    at = longitude[BUOYS]
    return ~seen & (longitude >= at[0]) & (longitude <= at[-1])


def difference(A, B):
    """x - x' for every pair, N x M x 2: longitude and time, with their signs."""
    return A[:, None] - B[None]


def likeness(delta, across, along, speed=0.0):
    """The RBF of a distance: `across` degrees and `along` days, measured in a frame that moves with `speed` degrees a day."""
    return np.exp(
        -0.5
        * (
            ((delta[..., 0] - speed * delta[..., 1]) / across) ** 2
            + (delta[..., 1] / along) ** 2
        )
    )


def guess(settings, X, y, at):
    """The kernel's guess at `at`; settings are size, noise, across, along, speed."""
    size, noise, *shape = settings
    K = size**2 * likeness(difference(X, X), *shape) + noise**2 * np.eye(len(y))
    return y.mean() + size**2 * likeness(difference(at, X), *shape) @ np.linalg.solve(
        K, y - y.mean()
    )


def evidence(settings, X, y):
    size, noise, *shape = settings
    K = size**2 * likeness(difference(X, X), *shape) + noise**2 * np.eye(len(y))
    L, z = cho_factor(K, lower=True), y - y.mean()
    return (
        -0.5 * z @ cho_solve(L, z)
        - np.log(np.diag(L[0])).sum()
        - 0.5 * len(y) * np.log(2 * np.pi)
    )


def fit(X, y, speed=None, moving=False):
    """The settings with the best evidence. `speed` fixes the speed; `moving` looks for it, too. The length in longitude is never shorter than a cell.

    With a fixed speed the evidence can be flat in the length in longitude: any length far below the gap between two buoys
    is equally good. Then we take the longest one that is less than EQUAL nats below the best."""

    def open_(p):
        return [*np.exp(p[:4]), p[4] if moving else (speed or 0.0)]

    def lost(p):
        size, noise, across, *_ = open_(p)
        return (
            1e9
            if noise < 0.05 or size > 10 or across < SHORTEST
            else -evidence(open_(p), X, y)
        )

    best = None
    for across, along in ((1.5, 4.0), (3.0, 8.0), (6.0, 3.0)):
        start = np.log([1.0, 0.3, across, along])
        one = minimize(
            lost,
            [*start, -0.3] if moving else start,
            method="Nelder-Mead",
            options=dict(maxiter=500, xatol=1e-3, fatol=1e-3),
        )
        best = one if best is None or one.fun < best.fun else best
    p, top = best.x.copy(), best.fun
    while not moving and p[2] < np.log(20) and lost(p + [0, 0, 0.02, 0]) < top + EQUAL:
        p[2] += 0.02
    return [float(v) for v in open_(p)], -float(lost(p))
