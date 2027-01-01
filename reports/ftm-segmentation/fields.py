"""Leaks whose source and wind are kept, in clean places of a scene."""

import numpy as np
from worlds import HERE, look  # noqa: F401  (sets the path to chapter 16)
from puffs import ragged

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def one_leak(scene, rng, rate=1.0):
    """The gas of a leak on a box with its source in the middle, ppm m for each kg/h,
    and the direction that it drifts in, in radians from the columns to the rows."""
    box = CONFIG["reach"]
    gas = ragged(rng, scene.unit, scene.size, CONFIG["wind"], box)
    gas[gas < CONFIG["own"] * gas.max()] = 0
    rows, columns = np.indices(gas.shape) - (box - 1) / 2
    angle = np.arctan2((gas * rows).sum(), (gas * columns).sum())
    return rate * gas, float(angle)


def put(scene, rng, count, make):
    """`count` groups of leaks in clean places that don't touch. `make(rng)` gives the
    leaks of a group: [(gas on a box, row and column of its source in the box), ...].
    Returns the gas of every leak, each as (slices, gas), and the sources."""
    taken, groups, tries = ~scene.clean, [], 0
    group = make(rng)
    while len(groups) < count and tries < CONFIG["tries"]:
        tries += 1
        total = sum(g for g, _ in group) > 0
        on = np.argwhere(total)
        (top, left), (bottom, right) = on.min(0), on.max(0) + 1
        if bottom - top > scene.shape[0] - 2 or right - left > scene.shape[1] - 2:
            group = make(rng)
            continue
        r = rng.integers(0, scene.shape[0] - (bottom - top) + 1)
        c = rng.integers(0, scene.shape[1] - (right - left) + 1)
        place = slice(r, r + bottom - top), slice(c, c + right - left)
        cut = slice(top, bottom), slice(left, right)
        if (taken[place] & total[cut]).any():
            continue
        taken[place] |= total[cut]
        groups.append(
            [(place, g[cut], (at[0] - top + r, at[1] - left + c)) for g, at in group]
        )
        group = make(rng)
    return groups
