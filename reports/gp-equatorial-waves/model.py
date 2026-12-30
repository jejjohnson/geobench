"""The cloudiness around the equator as a sum of travelling waves, a slow part and red noise.

    a(m, ω) = Σ_i s_i(m, ω) + noise²

A table Y holds one row for each day and one column for each box of longitude. On a grid that closes in both
directions the waves cos(mλ - 2πωt) are independent under every stationary covariance, so the model is a table
of variances: `spectra` writes one for each part. The rest is one FFT and sums over the waves. `check.py`
compares all of it with the dense covariance on a small grid.

m counts the waves around the Earth, positive to the east, and ω ≥ 0 is in cycles a day.
"""

import datetime as dt
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
FIRST = dt.date(*CONFIG["first"])
EARTH, BETA, DAY = 6.371e6, CONFIG["beta"], 86400.0  # m, 1/(m s), s
KNOTS = np.array(
    CONFIG["knots"]
)  # waves around the Earth where the red noise has its settings
TEMPOS = np.array(CONFIG["tempos"])  # cycles a day, for one product
NOISE = "noise"
# The settings of each part and where a fit starts:
PARTS = dict(
    # its size (W/m²), where its bump is (waves around the Earth, days) and how wide it is
    mjo=dict(
        mjo=6.0,
        mjo_waves=1.8,
        mjo_period=45.0,
        mjo_waves_width=1.2,
        mjo_freq_width=0.006,
    ),
    # their size, how many waves they reach, and the width of the band around the curve (cycles a day);
    # the speed c of the Kelvin waves (m/s) gives both curves
    kelvin=dict(kelvin=4.0, kelvin_reach=5.0, kelvin_width=0.012, speed=15.0),
    rossby=dict(rossby=5.0, rossby_reach=5.0, rossby_width=0.008, speed=15.0),
    # its size, its width in frequency, its waves around the Earth and how many
    slow=dict(slow=4.0, slow_freq=1 / 500, slow_waves=1.5, slow_waves_width=1.0),
    # its size (W/m² a wave) and memory (days) at each knot, and how fast it drifts to the west (m/s)
    red={
        **{f"red_{k}": 40 / (1 + k / 6) for k in KNOTS},
        **{f"days_{k}": 6 / (1 + k / 6) for k in KNOTS},
        "drift": 2.0,
    },
)
# Two simpler kinds of red noise, both one product: a chain in time and an exponential kernel in longitude, and
# the most that one product can do, a free size at every width and at every tempo
CHAIN = CONFIG["chain"]
PRODUCT = {
    **{f"wide_{k}": 40 / (1 + k / 6) for k in KNOTS},
    **{f"tempo_{j}": 1 / (1 + j / 3) for j in range(1, len(TEMPOS))},
}
START = {name: v for part in PARTS.values() for name, v in part.items()} | {NOISE: 2.0}
WAVES = ("mjo", "kelvin", "rossby")
# The boxes of the usual way (Wheeler and Kiladis 1999): waves around the Earth from and to, period in days from
# and to, and for the Kelvin and Rossby waves the range of equivalent depths (m)
BOXES = CONFIG["boxes"]


def readings():
    """The radiation of every day and box, W/m²."""
    return np.load(HERE / "data/olr.npz")["olr"].astype(float)


def usual_year(days):
    """A mean and three waves over the year, for days counted from the first reading."""
    turn = 2 * np.pi * np.asarray(days)[:, None] * np.arange(1, 4) / 365.25
    return np.hstack([np.ones((len(turn), 1)), np.cos(turn), np.sin(turn)])


def anomalies(y, seen=None):
    """The readings without the usual year of each box, which is fitted to the first `seen` days."""
    X = usual_year(np.arange(len(y)))
    return y - X @ np.linalg.lstsq(X[:seen], y[:seen], rcond=None)[0]


def grid(n_t, n_l):
    """m and ω of every entry of a 2-D FFT. A wave and its mirror image get the same name."""
    f, j = np.fft.fftfreq(n_t)[:, None], np.fft.fftfreq(n_l, 1 / n_l)[None]
    return np.where(f > 0, -j, j) + 0 * f, np.abs(f) + 0 * j


def bell(x, width):
    return np.exp(-0.5 * (x / width) ** 2)


def curves(m, speed):
    """The frequency of Kelvin waves and of the longest Rossby waves, cycles a day."""
    k = m / EARTH
    return speed * k * DAY / (2 * np.pi), -BETA * k / (
        k**2 + 3 * BETA / speed
    ) * DAY / (2 * np.pi)


def chain(w, memory):
    """The spectrum of a chain that remembers for `memory` days, with variance 1."""
    rho = np.exp(-1 / memory)
    return (1 - rho**2) / (1 - 2 * rho * np.cos(2 * np.pi * w) + rho**2)


def between(m, knots, values):
    """Values at the knots and straight lines between them, in the logarithms of both."""
    return np.exp(np.interp(np.log1p(np.abs(m)), np.log1p(knots), np.log(values)))


def shape(part, s, m, w):
    """The spectrum of one part up to its size; the red noise has its size in it."""
    a, (kelvin, rossby) = np.abs(m), curves(m, s.get("speed", 1.0))
    match part:
        case "mjo":
            # only to the east: a bump with a tail to the west also takes what stands still, and calls it MJO
            return (
                (m > 0)
                * bell(m - s["mjo_waves"], s["mjo_waves_width"])
                * bell(w - 1 / s["mjo_period"], s["mjo_freq_width"])
            )
        case "kelvin":
            return (
                (m > 0)
                * np.exp(-a / s["kelvin_reach"])
                * bell(w - kelvin, s["kelvin_width"])
            )
        case "rossby":
            return (
                (m < 0)
                * np.exp(-a / s["rossby_reach"])
                * bell(w - rossby, s["rossby_width"])
            )
        case "slow":
            return bell(w, s["slow_freq"]) * bell(
                a - s["slow_waves"], s["slow_waves_width"]
            )
        case "red":  # w + ... is the frequency for somebody who drifts along
            size, days = (
                between(m[:1], KNOTS, [s[f"{kind}_{k}"] for k in KNOTS])
                for kind in ("red", "days")
            )
            return size**2 * chain(w + curves(m, s["drift"])[0], days)
        case "chain":
            return chain(w, s["chain_days"]) / (1 + (a / s["chain_reach"]) ** 2)
        case "product":
            size = between(m[:1], KNOTS, [s[f"wide_{k}"] for k in KNOTS])
            tempo = [1.0] + [s[f"tempo_{j}"] for j in range(1, len(TEMPOS))]
            return (size * between(1000 * w[:, :1], 1000 * TEMPOS, tempo)) ** 2


def spectrum(part, s, m, w, count):
    """The variance of every wave in one part, (W/m²)². `count` says how many waves an entry stands for."""
    out = shape(part, s, m, w)
    # a wave that stands still, or that the grid cannot tell from its mirror image, has no direction
    rows = np.isin(w[:, 0], (0, 0.5)), slice(None)
    columns = slice(None), (np.abs(m[0]) == np.abs(m[0]).max()) & (m.shape[1] % 2 == 0)
    for at in (rows, columns):
        out[at] = 0.5 * (shape(part, s, m[at], w[at]) + shape(part, s, -m[at], w[at]))
    return (
        out
        if part in ("red", "product")
        else s[part] ** 2 * out / (np.sum(out * count) / np.sum(count + 0 * m))
    )


def parts_of(s):
    """The parts that a set of settings describes."""
    return (
        [p for p in ("mjo", "kelvin", "rossby", "slow", "chain") if p in s]
        + ["red"] * ("red_0" in s)
        + ["product"] * ("wide_0" in s)
    )


def spectra(s, m, w, count=1.0):
    return {part: spectrum(part, s, m, w, count) for part in parts_of(s)}


def total(s, m, w, count=1.0):
    return sum(spectra(s, m, w, count).values()) + s[NOISE] ** 2


def gather(Y):
    """The periodogram of a table, with neighbouring frequencies averaged: all that a fit needs.

    Returns the mean power, the number of waves, m and ω. The spectra are smooth over a few days in 38 years, so
    the score changes little, and it takes a millisecond instead of a tenth of a second."""
    n_t, n_l = Y.shape
    half = n_t // 2 + 1
    power = np.abs(np.fft.fft2(Y, norm="ortho")[:half]) ** 2
    edges = [0, 1]
    while edges[-1] < half:
        edges.append(
            min(half, edges[-1] + max(1, int(min(0.03 * edges[-1], 0.0015 * n_t))))
        )
    copies = np.full(half, 2.0)
    copies[0] = 1
    if n_t % 2 == 0:
        copies[-1] = 1
    start, f = edges[:-1], np.arange(half) / n_t
    count = np.add.reduceat(copies, start)[:, None]
    mean = np.add.reduceat(power * copies[:, None], start, axis=0) / count
    w = np.add.reduceat(f * copies, start)[:, None] / count
    j = np.fft.fftfreq(n_l, 1 / n_l)
    m = np.tile(-j, (len(w), 1))
    m[0] = j
    return mean, count, m, w + 0 * m


def score(s, gathered):
    """log p(Y), from the periodogram."""
    power, count, m, w = gathered
    a = total(s, m, w, count)
    return -0.5 * np.sum(count * (power / a + np.log(2 * np.pi * a)))


def whole_score(s, Y):
    """log p(Y) from every wave."""
    m, w = grid(*Y.shape)
    return score(s, (np.abs(np.fft.fft2(Y, norm="ortho")) ** 2, np.ones_like(m), m, w))


def fit(gathered, start=None):
    """The settings with the highest score, and a weak prior: each within a factor of e or so of its start."""
    start = START if start is None else start
    names, step = list(start), 1e-4
    centre = np.log([start[name] for name in names])
    power, count, m, w = gathered
    at = lambda x: dict(zip(names, np.exp(x), strict=True))  # noqa: E731
    all_settings = {**PARTS, "chain": CHAIN, "product": PRODUCT}
    users = {
        name: [p for p in parts_of(start) if name in all_settings[p]] for name in names
    }

    def loss(x):
        """The loss, and its slope: from the table of variances by hand, and from there only the parts that a
        setting changes, by a small step to both sides."""
        s = at(x)
        a = total(s, m, w, count)
        value = 0.5 * np.sum(
            count * (power / a + np.log(2 * np.pi * a))
        ) + 0.5 * np.sum((x - centre) ** 2)
        pull = 0.5 * count * (1 / a - power / a**2)
        slope = x - centre
        for i, name in enumerate(names):
            if name == NOISE:
                slope[i] += np.sum(pull) * 2 * s[NOISE] ** 2
            for part in users[name]:
                up, down = ({**s, name: s[name] * np.exp(d)} for d in (step, -step))
                slope[i] += np.sum(
                    pull
                    * (
                        spectrum(part, up, m, w, count)
                        - spectrum(part, down, m, w, count)
                    )
                ) / (2 * step)
        return value, slope

    bounds = [(c - 3, c + 3) for c in centre]
    found = minimize(
        loss,
        centre,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options=dict(maxiter=1000, maxcor=30),
    )
    return {name: float(v) for name, v in at(found.x).items()}, found


def read(s, Y):
    """Every part at every day and box, its error bar (one for the whole map), and how the errors go together."""
    parts = spectra(s, *grid(*Y.shape))
    a = sum(parts.values()) + s[NOISE] ** 2
    waves = np.fft.fft2(Y, norm="ortho") / a
    means = {
        name: np.fft.ifft2(table * waves, norm="ortho").real
        for name, table in parts.items()
    }
    bars = {
        name: float(np.sqrt(np.mean(table - table**2 / a)))
        for name, table in parts.items()
    }
    trade = {
        f"{p} {q}": float(-np.mean(parts[p] * parts[q] / a) / bars[p] / bars[q])
        for p in parts
        for q in parts
        if p < q
    }
    return means, bars, trade


class Ahead:
    """Forecasts from the last days of a record: an FFT in longitude, where the grid is a circle, and one system for
    each m in days. `names` are the parts that we want; the factors serve every day that we stand at."""

    def __init__(self, s, past, ahead, names, n_l=120, long=8192):
        parts = spectra(s, *grid(long, n_l))
        lags = lambda table: np.fft.ifft(table, axis=0)  # noqa: E731
        whole, wanted = (
            lags(sum(parts.values()) + s[NOISE] ** 2),
            lags(sum(parts[name] for name in names)),
        )
        old, new = np.arange(past), past + np.arange(ahead)
        self.weights, left = np.empty((n_l, ahead, past), complex), np.zeros(ahead)
        for j in range(n_l):
            cross = wanted[new[:, None] - old, j]
            self.weights[j] = (
                cho_solve(cho_factor(whole[old[:, None] - old, j]), cross.conj().T)
                .conj()
                .T
            )
            left += (
                wanted[0, j].real - np.sum(self.weights[j] * cross.conj(), axis=1).real
            )
        self.sd = np.sqrt(left / n_l)  # of the parts themselves, at each day ahead
        self.past = past

    def __call__(self, Y):
        """(past, boxes) → (ahead, boxes)"""
        waves = np.fft.fft(Y[-self.past :], axis=1)
        return np.fft.ifft(np.einsum("jap,pj->aj", self.weights, waves), axis=1).real


def in_box(name, m, w):
    """The waves that the usual way calls by this name."""
    west, east, short, long, depths = BOXES[name]
    inside = (m >= west) & (m <= east) & (w >= 1 / long) & (w <= 1 / short)
    if depths:
        low, high = (curves(m, np.sqrt(9.81 * h))[name == "rossby"] for h in depths)
        inside &= (w >= low) & (w <= high)
    return inside


def boxes(Y):
    """The usual way: keep every wave in the box and drop the rest."""
    m, w = grid(*Y.shape)
    waves = np.fft.fft2(Y, norm="ortho")
    sides = {name: in_box(name, m, w) for name in WAVES}
    mirror = lambda x: np.roll(x[::-1, ::-1], (1, 1), axis=(0, 1))  # noqa: E731
    return {
        name: np.fft.ifft2((keep | mirror(keep)) * waves, norm="ortho").real
        for name, keep in sides.items()
    }
