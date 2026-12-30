"""The crossing as 19 readings, and one prediction computed in four ways: with similarities, features, a covariance and a penalty."""

from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
EVERY = CONFIG[
    "every"
]  # km between two readings: 20 nautical miles, about two hours of this ship
ELL, SIZE, NOISE = CONFIG["ell"], CONFIG["size"], CONFIG["noise"]  # km, °C, °C
RING, WAVES = (
    CONFIG["ring"],
    CONFIG["waves"],
)  # km around the ring of the penalty, and the waves on it
EDGE = CONFIG["edge"] * ELL  # km of bumps beyond both ends


def record():
    """The whole track: km sailed, and the temperature of every minute."""
    with np.load(HERE / "data/brown.npz") as file:
        lat, lon, t = file["lat"], file["lon"], file["temperature"]
    east = np.diff(lon) * 111.2 * np.cos(np.radians(38))
    return np.r_[0, np.cumsum(np.hypot(np.diff(lat) * 111.2, east))], t


def readings(x, t, start=0.0):
    """The minute nearest to every 37 km from `start`."""
    rows = np.array([abs(x - v).argmin() for v in np.arange(start, x[-1], EVERY)])
    return x[rows], t[rows]


def kernel(a, b, ell=ELL, size=SIZE):
    return size**2 * np.exp(
        -0.5 * ((np.asarray(a)[:, None] - np.asarray(b)) / ell) ** 2
    )


def similarity(X, y, new, ell=ELL, size=SIZE, noise=NOISE):
    """One weight per reading, then a sum of similarities. Returns the deviations from the mean of `y` and the weights."""
    alpha = np.linalg.solve(
        kernel(X, X, ell, size) + noise**2 * np.eye(len(X)), y - y.mean()
    )
    return kernel(new, X, ell, size) @ alpha, alpha


def bumps(a, spacing, end, ell=ELL, size=SIZE):
    """Bumps of width ℓ/√2 at even places, scaled so that their products add up to the kernel."""
    centres = np.arange(-EDGE, end + EDGE, spacing)
    return (
        size
        * np.sqrt(spacing)
        * (2 / np.pi / ell**2) ** 0.25
        * np.exp(-(((np.asarray(a)[:, None] - centres) / ell) ** 2))
    )


def features(X, y, new, spacing, noise=NOISE):
    """One weight per bump, by ridge regression."""
    P = bumps(X, spacing, X[-1])
    w = np.linalg.solve(P.T @ P + noise**2 * np.eye(P.shape[1]), P.T @ (y - y.mean()))
    return bumps(new, spacing, X[-1]) @ w


def simulated(X, y, new, draws, seed, noise=NOISE):
    """Draw crossings from the covariance, and learn by least squares how the 19 readings predict the rest."""
    every = np.r_[X, new]
    values, vectors = np.linalg.eigh(kernel(every, every))
    rng, n = np.random.default_rng(seed), len(X)
    F = (
        rng.standard_normal((draws, len(every)))
        @ (vectors * np.sqrt(np.maximum(values, 0))).T
    )
    seen = F[:, :n] + noise * rng.standard_normal((draws, n))
    return (y - y.mean()) @ np.linalg.solve(seen.T @ seen, seen.T @ F[:, n:])


def price(j, ell=ELL, size=SIZE):
    """What one °C² of wave j costs: one over the variance the kernel gives it on the ring."""
    omega = 2 * np.pi * np.asarray(j) / RING
    return (
        RING
        / (size**2 * ell * np.sqrt(2 * np.pi) * np.exp(-0.5 * (omega * ell) ** 2))
        / np.where(np.asarray(j) == 0, 1, 2)
    )


def penalty(X, y, new, noise=NOISE, waves=WAVES):
    """The curve with the smallest misfit plus λN times its price, among sums of waves. Returns it with its misfit and price."""
    j = np.arange(waves + 1)
    W = lambda a: np.concatenate(
        [
            np.cos(np.outer(a, 2 * np.pi * j / RING)),
            np.sin(np.outer(a, 2 * np.pi * j[1:] / RING)),
        ],
        1,
    )
    cost = np.r_[price(j), price(j[1:])]
    B, z = W(X), y - y.mean()
    c = np.linalg.solve(B.T @ B + noise**2 * np.diag(cost), B.T @ z)
    return W(new) @ c, float(((z - B @ c) ** 2).mean()), float(cost @ c**2)


def spread(X, new, ell=ELL, size=SIZE, noise=NOISE):
    """The standard deviation of the curve at `new`, given the readings."""
    C = kernel(new, X, ell, size)
    back = np.linalg.solve(kernel(X, X, ell, size) + noise**2 * np.eye(len(X)), C.T)
    return np.sqrt(np.maximum(size**2 - np.einsum("ij,ji->i", C, back), 0))
