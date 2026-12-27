"""The station in the Ligurian Sea, eight base kernels, and ridge regression with each of them."""

from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
YEAR = 365.2422  # days
START, SPLIT = 1950.0, 2002.0  # day 0 of the archive; the cruises before 2002 are fitted, the later ones are hidden
CENTRE = 2000.0  # the year from which the linear and the polynomial kernel measure
ELL, RATIO = 0.2, 0.1  # where the sliders start: a length in years, and (noise / size)²


def matern(nu):
    def k(a, b, ell):
        u = np.sqrt(2 * nu) * abs(a[:, None] - b) / ell
        return np.exp(-u) * {0.5: 1, 1.5: 1 + u, 2.5: 1 + u + u**2 / 3}[nu]

    return k


# every kernel has size one and one length. `a` and `b` are years since CENTRE.
KERNELS = {
    "rbf": lambda a, b, ell: np.exp(-0.5 * ((a[:, None] - b) / ell) ** 2),
    "matern52": matern(2.5),
    "matern32": matern(1.5),
    "matern12": matern(0.5),
    "rq": lambda a, b, ell, alpha: (1 + ((a[:, None] - b) / ell) ** 2 / (2 * alpha)) ** -alpha,
    "periodic": lambda a, b, ell: np.exp(-2 * (np.sin(np.pi * (a[:, None] - b)) / ell) ** 2),
    "linear": lambda a, b, ell: 1 + a[:, None] * b / ell**2,
    "cubic": lambda a, b, ell: (1 + a[:, None] * b / ell**2) ** 3,
}


def cruises(depth=10):
    """Year and temperature of each cruise at one depth, and which of them are fitted."""
    with np.load(HERE / "data/station.npz") as d:
        year, value = START + d["day"] / YEAR, d["temperature"][:, list(d["depth"]).index(depth)]
    good = np.isfinite(value)
    return year[good], value[good], year[good] < SPLIT


def buoy():
    """Hour and temperature. An hour that is more than 2 °C off the median of the readings around it is a fault of the sensor."""
    with np.load(HERE / "data/buoy.npz") as d:
        hour, value = d["hour"], d["surface"].astype(float)
    around = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(value, 6, mode="edge"), 13), axis=1)
    good = abs(value - around) <= 2
    return hour[good], value[good]


def daily():
    """Day and mean temperature of the buoy, for days with at least 12 hours."""
    hour, value = buoy()
    days, where, count = np.unique(hour // 24, return_inverse=True, return_counts=True)
    return days[count >= 12], (np.bincount(where, value) / count)[count >= 12]


def sea():
    """The cruises as the browser wants them: years since 2000, °C, and how many of them are fitted."""
    year, value, mine = cruises()
    return dict(x=(year - CENTRE).round(5).tolist(), y=value.round(3).tolist(), fitted=int(mine.sum()))


class Ridge:
    """Kernel ridge regression around the mean. `ratio` is λN when the kernel has size one: (noise / size)²."""

    def __init__(self, k, x, y, ratio):
        self.k, self.x, self.mean = k, x, y.mean()
        G = np.linalg.inv(k(x, x) + ratio * np.eye(len(x)))
        self.alpha = G @ (y - self.mean)
        self.size = np.sqrt((y - self.mean) @ self.alpha / len(x))  # the size for which such readings are most likely
        self.noise = self.size * np.sqrt(ratio)
        # leave one out: without reading n, and with the mean of the others, the error at n is this
        others = (y.sum() - y) / (len(y) - 1)
        self.left_out = (G @ y - others * G.sum(1)) / np.diag(G)

    def __call__(self, new):
        return self.mean + self.k(new, self.x) @ self.alpha


def harmonics(year, pairs=2):
    """A constant and the waves of one year, half a year, …"""
    return np.column_stack([np.ones(len(year)), *(f(2 * np.pi * j * year) for j in range(1, pairs + 1) for f in (np.cos, np.sin))])
