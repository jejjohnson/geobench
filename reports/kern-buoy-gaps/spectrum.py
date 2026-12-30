"""Hourly temperature of the sea surface, and kernels made by putting weight on frequencies. Time is in days, frequency in cycles per day."""

import sys
from pathlib import Path

import numpy as np

from geobench.tutorials.kernels import KERNELS
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
sys.path.insert(1, str(HERE.parent / "kern-ligurian-sea"))
from model import START, YEAR, buoy  # noqa: E402


CONFIG = read_settings(__file__)


LONG, GAP = (
    CONFIG["long"],
    slice(*CONFIG["gap"]),
)  # hours: a window of ten days, and the 36 hours in its middle that we hide
SUMMER = CONFIG["summer"]  # June to the middle of September, as parts of a year
LEARN, TEST = CONFIG["learn"], CONFIG["test"]
LATITUDE = CONFIG["latitude"]  # °N, the buoy
INERTIAL = (
    2 * np.sin(np.deg2rad(LATITUDE)) * 24 / 23.9345
)  # cycles per day: how often a current turns because the Earth does


def rough(a, b, size, ell):
    """A Matérn 1/2: weight that falls slowly, as 1/f²."""
    return size**2 * KERNELS["matern12"](a, b, ell)


def bump(a, b, size, ell, f):
    """A bump of weight around the frequency f, of width 1 / (2π ell): an RBF times a cosine."""
    return (
        size**2 * KERNELS["rbf"](a, b, ell) * np.cos(2 * np.pi * f * (a[:, None] - b))
    )


def beat(a, b, size, ell):
    """A narrow peak at one cycle per day, with the shape of a Matérn 1/2."""
    return rough(a, b, size, ell) * np.cos(2 * np.pi * (a[:, None] - b))


def clock(a, b, along, across, ell, hour):
    """The daily cycle with a favourite hour: `along` is the size of the wave that has its top at this hour, `across` of the wave six hours later."""
    wave = lambda t, h: np.cos(2 * np.pi * (t - h / 24))
    both = along**2 * np.outer(wave(a, hour), wave(b, hour)) + across**2 * np.outer(
        wave(a, hour + 6), wave(b, hour + 6)
    )
    return KERNELS["matern12"](a, b, ell) * both


# name: kernel, where the search for its settings starts (more than once, if it gets stuck). The noise is always the last setting.
MODELS = {
    "rbf": (lambda a, b, s, m: bump(a, b, s, m, 0), CONFIG["models_starts"]["rbf"]),
    "matern": (rough, CONFIG["models_starts"]["matern"]),
    "day": (
        lambda a, b, s, m, s1, m1: rough(a, b, s, m) + beat(a, b, s1, m1),
        CONFIG["models_starts"]["day"],
    ),
    "turn": (
        lambda a, b, s, m, s1, m1, s2, m2, f: (
            rough(a, b, s, m) + beat(a, b, s1, m1) + bump(a, b, s2, m2, f)
        ),
        CONFIG["models_starts"]["turn"],
    ),
    "bumps": (
        lambda a, b, s0, m0, s1, m1, s2, m2, f: (
            bump(a, b, s0, m0, 0) + bump(a, b, s1, m1, 1) + bump(a, b, s2, m2, f)
        ),
        *CONFIG["models_starts"]["bumps"],
    ),
    "clock": (
        lambda a, b, s, m, along, across, m1, hour: (
            rough(a, b, s, m) + clock(a, b, along, across, m1, hour)
        ),
        CONFIG["models_starts"]["clock"],
    ),
}


def record():
    """The buoy as one long row, an hour a cell: hours since 1950, and the temperature or NaN."""
    hour, value = buoy()
    row = np.full(hour[-1] - hour[0] + 1, np.nan)
    row[hour - hour[0]] = value
    return np.arange(len(row)) + hour[0], row


def windows(years, part=SUMMER, step=LONG, long=LONG):
    """Windows that start at midnight (UTC) and miss at most 2 % of their hours."""
    hour, row = record()
    year = START + hour / 24 / YEAR
    out = []
    for y in years:
        inside = np.flatnonzero((year >= y + part[0]) & (year < y + part[1]))
        if len(inside) == 0:
            continue
        first = inside[0] + (-hour[inside[0]]) % 24
        for a in range(first, inside[-1] - long + 2, step):
            if np.isfinite(row[a : a + long]).mean() >= 0.98:
                out.append((int(hour[a]), row[a : a + long]))
    return out
