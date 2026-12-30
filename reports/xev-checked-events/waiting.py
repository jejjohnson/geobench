"""The mean wait until the next storm in València, when the rate of storms follows the year.

At time t the wait is longer than w with probability S(w) = exp(−[Λ(t + w) − Λ(t)]), and its mean is m(t) = ∫₀^∞ S(w) dw. If the rate repeats every year, so does S, up to the factor e^(−Λ₁) with Λ₁ the storms of a year, and one year of the integral is enough. Times are in years.
"""

from pathlib import Path

import numpy as np
from season import CONFIG as SEASON, waves

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
MANY = CONFIG["grid"]
EDGES = np.arange(MANY + 1) / MANY
MIDDLE = (EDGES[1:] + EDGES[:-1]) / 2
BASIS = np.asarray(waves(MIDDLE, SEASON["waves"]))
DAYS = 365.0


def rate_of(beta):
    """The storms a year at the middle of each step of the grid, for one set of coefficients or for many."""
    return np.exp(np.asarray(beta) @ BASIS.T)


def clock(rate):
    """Λ at the edges of the grid, the storms expected since New Year."""
    steps = np.cumsum(rate, -1) / MANY
    return np.concatenate([np.zeros((*rate.shape[:-1], 1)), steps], -1)


def mean_wait(rate):
    """m(t) in years at each edge of the grid but the last, from one year of S and the factor e^(−Λ₁): m(t) = ∫₀¹ S(w) dw / (1 − e^(−Λ₁))."""
    now = clock(rate)
    whole = now[..., -1:]
    # over two years; the rate is constant in each step, so its integral of S has a closed form
    twice = np.concatenate([now[..., :-1], now + whole], -1)
    left = np.exp(-twice)
    size = np.diff(twice, axis=-1)
    steps = left[..., :-1] * -np.expm1(-size) / size / MANY
    total = np.cumsum(steps, -1)
    total = np.concatenate([np.zeros((*rate.shape[:-1], 1)), total], -1)
    ahead = total[..., MANY : 2 * MANY] - total[..., :MANY]
    return ahead / left[..., :MANY] / -np.expm1(-whole)


def wait_quantile(rate, share):
    """The wait that a share of the waits stays below, in years, from each edge of the grid but the last."""
    now = clock(rate)
    aim = now[:-1] - np.log1p(-share)
    years = np.floor(aim / now[-1])
    return years + np.interp(aim - years * now[-1], now, EDGES) - EDGES[:-1]


def place_of(phase):
    """The edge of the grid that is nearest to a time of the year."""
    return np.round(np.asarray(phase) * MANY).astype(int) % MANY


def real_waits(times, start, years):
    """The wait from the same date in each year until the next of the storms, in years. The last ones without a storm after them are left out."""
    ask = np.arange(years) + start
    place = np.searchsorted(times, ask)
    good = place < len(times)
    return times[place[good]] - ask[good]


def make(rate, years, rng):
    """The times of made storms, in years."""
    now = clock(rate)
    last = years * now[-1]
    ticks = np.sort(rng.uniform(0, last, rng.poisson(last)))
    whole = np.floor(ticks / now[-1])
    return whole + np.interp(ticks - whole * now[-1], now, EDGES)
