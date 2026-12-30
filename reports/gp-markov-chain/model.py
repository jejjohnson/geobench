"""A Gaussian process in time, written as a Markov chain: a precision with three diagonals.

The anomaly of the sea follows f[t+1] = ρ f[t] + kick, with ρ = exp(−1 / memory). Every reading adds one
number to the diagonal of the precision, so one sweep forward and one back give the mean, the error bars,
the score and its slopes, for any number of days.

The settings, all as logarithms: the size of the anomaly (°C), its memory (days), and the noise of the
buoy and of the satellite (°C).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.optimize import minimize
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
GOOD = CONFIG["good"]  # the satellite's quality level, from 0 to 5
NOISE_FLOOR_C = CONFIG[
    "noise_floor_c"
]  # the accuracy PMEL gives for the buoy's better thermometers: https://pmel.noaa.gov/gtmba/node/18
FIRST_GUESS = np.log(CONFIG["first_guess"])
NAMES = ["size_c", "memory_days", "noise_buoy_c", "noise_satellite_c"]
PAGE = slice(
    "2012-01-01", "2013-12-31"
)  # the two years of the page, with the long silence
HALVES = {name: slice(*ends) for name, ends in CONFIG["halves"].items()}


def readings():
    """One row per day, °C, NaN on a day without a reading: the buoy at 1 m and the satellite at night."""
    buoy = pd.read_csv(HERE / "data/buoy.csv", index_col="date", parse_dates=True)
    night = pd.read_csv(HERE / "data/satellite.csv", index_col="date", parse_dates=True)
    days = pd.date_range("1998-01-01", "2023-12-31")
    good = night["temperature"].where(night["quality"] >= GOOD)
    return pd.DataFrame(
        {"buoy": buoy["temperature"].reindex(days), "satellite": good.reindex(days)}
    )


def waves(days):
    """The mean, a yearly and a half-yearly wave."""
    angle = 2 * np.pi * (days - pd.Timestamp("2012-01-01")).days.to_numpy() / 365.25
    pairs = [f(k * angle) for k in (1, 2) for f in (np.cos, np.sin)]
    return np.stack([np.ones(len(angle)), *pairs], axis=1)


def usual(buoy):
    """The usual temperature of every day, from the days on which the buoy has one."""
    seen, shape = buoy.notna().to_numpy(), waves(buoy.index)
    amounts = np.linalg.lstsq(shape[seen], buoy.to_numpy()[seen], rcond=None)[0]
    return pd.Series(shape @ amounts, index=buoy.index)


def anomalies(table, season, offset):
    """(2, days): what is left of the buoy and of the satellite, whose offset is taken off."""
    return np.stack([table["buoy"] - season, table["satellite"] - season - offset])


def sweep(diagonal, beside, info):
    """Solve a matrix of three diagonals: mean, variances, covariances of neighbours, log-determinant."""
    band = np.stack([diagonal, np.append(beside, 0.0)])
    factor = cholesky_banded(band, lower=True)
    mean = cho_solve_banded((factor, True), info)
    pivot, below = factor
    gain, own = (-below[:-1] / pivot[:-1]).tolist(), (1 / pivot**2).tolist()
    variance = own.copy()
    for t in range(len(gain) - 1, -1, -1):
        variance[t] += gain[t] ** 2 * variance[t + 1]
    variance = np.array(variance)
    return mean, variance, np.array(gain) * variance[1:], 2 * np.log(pivot).sum()


def posterior(y, theta):
    """The chain after the readings `y` (2, days), its score, and the slopes of the score by `theta`."""
    size, memory, *noise = np.exp(theta)
    rho, days = np.exp(-1 / memory), y.shape[1]
    kick = size**2 * (1 - rho**2)
    diagonal = np.full(days, (1 + rho**2) / kick)
    diagonal[[0, -1]] = 1 / kick
    info, misfit = np.zeros(days), 0.0
    seen = np.isfinite(y)
    for one, here, sd in zip(y, seen, noise):
        diagonal[here] += 1 / sd**2
        info[here] += one[here] / sd**2
        misfit += np.sum(one[here] ** 2) / sd**2 + here.sum() * np.log(
            2 * np.pi * sd**2
        )
    mean, variance, both, after = sweep(diagonal, np.full(days - 1, -rho / kick), info)
    before = -np.log(size**2) - (days - 1) * np.log(kick)
    score = 0.5 * (before - after + info @ mean - misfit)
    # Fisher's identity: the slope is the mean slope of log p(y, f) under the posterior
    square = variance + mean**2
    cross = both + mean[:-1] * mean[1:]
    first, now, then = square[0], square[:-1].sum(), square[1:].sum()
    kicks = then - 2 * rho * cross.sum() + rho**2 * now
    by_kick = 0.5 * (kicks / kick - (days - 1))  # by log(kick)
    by_rho = (cross.sum() - rho * now) / kick
    slope = [
        first / size**2 - 1 + 2 * by_kick,
        (by_rho - by_kick * 2 * rho / (1 - rho**2)) * rho / memory,
    ]
    for one, here, sd in zip(y, seen, noise):
        left = np.sum((one[here] - mean[here]) ** 2 + variance[here])
        slope.append(left / sd**2 - here.sum())
    return mean, variance, score, np.array(slope)


def fit(y, start=FIRST_GUESS):
    """The settings with the highest score."""

    def cost(theta):
        _, _, score, slope = posterior(y, theta)
        return -score, -slope

    limits = [
        (None, None),
        (None, np.log(1000)),
        (np.log(NOISE_FLOOR_C), None),
        (np.log(NOISE_FLOOR_C), None),
    ]
    found = minimize(cost, start, jac=True, method="L-BFGS-B", bounds=limits)
    assert found.success, found.message
    return found.x, -found.fun
