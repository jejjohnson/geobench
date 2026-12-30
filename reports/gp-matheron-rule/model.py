"""Matheron's rule for a map of the sea floor: draw it with an FFT, correct it at the ships.

Depths are in m, distances in km. A map has NY rows (south to north) and NX columns, one arc minute apart.
"""

from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import label
from scipy.optimize import minimize

from geobench.tutorials.kernels import matern
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
NX, NY = CONFIG["nx"], CONFIG["ny"]
FIRST, LAST = (
    CONFIG["first"],
    CONFIG["last"],
)  # the rows of the first and the last crossing: the sill is searched between them
MILE = CONFIG["mile"]  # km in one arc minute of latitude
START = CONFIG["start"]
LOW, HIGH = CONFIG["low"], CONFIG["high"]
SMOOTH = CONFIG["smooth"]


def ships():
    """Where the six crossings read the map, as places in the map as one long vector, (N,)."""
    column = np.tile(np.arange(NX), 6)
    tilt = np.array([4, -4, 4, -4, 4, -4])[:, None] * (np.arange(NX) / (NX - 1) - 0.5)
    row = np.rint(10 + 20 * np.arange(6)[:, None] + tilt).astype(int).ravel()
    return row * NX + column


SEEN = ships()


def steps(south):
    """km between rows and between columns, in the middle of a box."""
    return MILE, 1.8553 * np.cos(np.deg2rad(south + 1.0))


def between(a, b, step):
    """Distances between places a and b of the map, (len(a), len(b))."""
    (ay, ax), (by, bx) = np.divmod(a, NX), np.divmod(b, NX)
    return np.hypot(step[0] * (ay[:, None] - by), step[1] * (ax[:, None] - bx))


def score(theta, y, r, nu=1.5):
    """log p(y; θ) = -½ (yᵀ A⁻¹ y + log |A| + N log 2π), and its slopes by the logarithm of each setting."""
    size, reach, noise = theta
    n, near = len(y), matern(r, reach, nu)
    A = size**2 * near
    A[np.diag_indices(n)] += noise**2
    factor = cho_factor(A, lower=True)
    w = cho_solve(factor, y)
    value = -0.5 * (y @ w + n * np.log(2 * np.pi)) - np.log(np.diag(factor[0])).sum()
    M = np.outer(w, w) - cho_solve(factor, np.eye(n))  # slope = ½ tr(M ∂A)
    a = np.sqrt(2 * nu) * r / reach
    bend = {0.5: a, 1.5: a * a, 2.5: a * a * (1 + a) / 3}[nu] * np.exp(-a)
    return value, np.array(
        [
            (M * near).sum() * size**2,
            0.5 * (M * bend).sum() * size**2,
            np.trace(M) * noise**2,
        ]
    )


def fit(y, step, nu=1.5):
    """The settings with the highest score, that score, and the error bars of their logarithms."""
    r, names = between(SEEN, SEEN, step), list(START)
    low, high = np.log([LOW[k] for k in names]), np.log([HIGH[k] for k in names])
    cost = lambda t: tuple(-v for v in score(np.exp(t), y, r, nu))
    found = min(
        (
            minimize(
                cost,
                np.log([START["size"], reach, START["noise"]]),
                jac=True,
                method="L-BFGS-B",
                bounds=list(zip(low, high)),
            )
            for reach in (10.0, 60.0)
        ),
        key=lambda f: f.fun,
    )
    H = np.stack(
        [(cost(found.x + h)[1] - cost(found.x - h)[1]) / 2e-3 for h in 1e-3 * np.eye(3)]
    )
    bars = np.sqrt(np.abs(np.diag(np.linalg.pinv((H + H.T) / 2))))
    return (
        dict(zip(names, np.exp(found.x).tolist())),
        -float(found.fun),
        dict(zip(names, bars.tolist())),
    )


class Rule:
    """Everything that is done once: the variances of the waves, and one factor of A."""

    def __init__(self, theta, step, nu=1.5):
        self.theta, self.step, self.nu = theta, step, nu
        for double in (
            1,
            2,
            4,
        ):  # a wider torus until (almost) no wave has a negative variance
            self.torus = TY, TX = 256 * double, 192 * double
            north, east = (
                d * np.minimum(np.arange(n), n - np.arange(n))
                for d, n in zip(step, self.torus)
            )
            self.first = theta["size"] ** 2 * matern(
                np.hypot(north[:, None], east), theta["reach"], nu
            )
            s = np.fft.rfft2(self.first).real
            self.lost = (
                np.abs(np.fft.irfft2(np.maximum(s, 0), self.torus) - self.first).max()
                / theta["size"] ** 2
            )
            if self.lost < 1e-3:
                break
        self.s = np.maximum(s, 0)
        self.at = np.divmod(SEEN, NX)
        A = theta["size"] ** 2 * matern(between(SEEN, SEEN, step), theta["reach"], nu)
        self.factor = cho_factor(
            A + theta["noise"] ** 2 * np.eye(len(SEEN)), lower=True
        )

    def filter(self, torus, weights):
        """F⁻¹ (weights ⊙ F torus), and the corner that is our map, (NY, NX)."""
        return np.fft.irfft2(weights * np.fft.rfft2(torus), self.torus)[:NY, :NX]

    def best(self, y):
        """K_*X A⁻¹ y: the weights go to their places on the torus, and an FFT multiplies by K."""
        torus = np.zeros(self.torus)
        torus[self.at] = cho_solve(self.factor, y)
        return self.filter(torus, self.s)

    def draw(self, rng):
        """f₀ ~ 𝒩(0, K), (NY, NX)."""
        return self.filter(rng.normal(size=self.torus), np.sqrt(self.s))

    def sample(self, y, rng):
        """f = f₀ + K_*X A⁻¹ (y - y₀), one possible map, (NY, NX)."""
        f0 = self.draw(rng)
        y0 = f0[self.at] + self.theta["noise"] * rng.normal(size=len(SEEN))
        return f0 + self.best(y - y0)

    def cross(self, places):
        """K_*X for some places, (places, N)."""
        return self.theta["size"] ** 2 * matern(
            between(places, SEEN, self.step), self.theta["reach"], self.nu
        )

    def bars(self):
        """The error bar of each place on its own, (NY, NX)."""
        C = self.cross(np.arange(NX * NY))
        return np.sqrt(
            np.maximum(
                self.theta["size"] ** 2
                - (C * cho_solve(self.factor, C.T).T).sum(axis=1),
                0,
            )
        ).reshape(NY, NX)


def sill(depth):
    """How deep the deepest route from the first crossing to the last one stays, m, and the place (row, column) of its shallowest point."""
    part = depth[FIRST : LAST + 1]
    levels = np.unique(part)
    low, high = 0, len(levels)  # connected at levels[low], not at levels[high]
    while high - low > 1:
        half = (low + high) // 2
        basins, _ = label(part >= levels[half])
        south, north = np.unique(basins[0]), np.unique(basins[-1])
        if np.intersect1d(south[south > 0], north[north > 0]).size:
            low = half
        else:
            high = half
    row, column = np.argwhere(part == levels[low])[0]
    return float(levels[low]), (int(row) + FIRST, int(column))


def floor():
    with np.load(HERE / "data/floor.npz") as file:
        return {k: file[k] for k in file.files}


def readings(depth):
    """The readings of the six ships minus their mean, and the mean."""
    y = depth.ravel()[SEEN].astype(float)
    return y - y.mean(), y.mean()
