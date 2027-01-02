"""How often TROPOMI saw each square of the globe in 2021, and what it found there."""

import numpy as np
from orbits import HERE, months

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
WIDE = 360  # squares of one degree around the globe


def looks():
    """The number of days on which each square of one degree had a clear look, south to
    north and west to east: one with a good share of the readings that the square has on
    its best days, so that a square with a coast can have one too."""
    best, parts = np.zeros(180 * WIDE), []
    for month in months():
        d = np.load(HERE / f"data/year/{month}.npz")
        square, seen, ends = d["square"], d["seen"], np.append(0, d["square_ends"])
        day = np.repeat([int(s[8:10]) for s in d["start"]], np.diff(ends))
        # orbits that overlap on one day count as one look
        _, one = np.unique(day * 1_000_000 + square, return_inverse=True)
        most = np.zeros(one.max() + 1)
        np.maximum.at(most, one, seen)
        place = np.zeros(one.max() + 1, int)
        place[one] = square
        parts.append((place, most))
        np.maximum.at(best, place, most)
    place, most = (np.concatenate(k) for k in zip(*parts, strict=True))
    clear = place[most >= np.maximum(CONFIG["share"] * best[place], CONFIG["readings"])]
    return np.bincount(clear, minlength=len(best)).reshape(180, WIDE)


def square_of(latitude, longitude):
    """The square of one degree that each place lies in."""
    row = np.floor(np.asarray(latitude, float) + 90).astype(int).clip(0, 179)
    return row * WIDE + np.floor(np.asarray(longitude, float) + 180).astype(int) % WIDE
