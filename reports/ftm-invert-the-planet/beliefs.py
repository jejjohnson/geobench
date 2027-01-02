"""How wrong the maps may be, box by box and month by month, and what follows for the
regions: the prior covariance that every way of inverting shares."""

from functools import lru_cache

import numpy as np
from world import COLUMNS, ROWS, field, maps, month_sum, regions, sources, unknowns

from geobench.tutorials.globe import on_globe
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


def far(a, b):
    """How far places [degrees north, east] are from each other   [km], (a, b)."""
    a, b = (on_globe(v[:, 0], v[:, 1]) for v in (a, b))
    return 6371 * np.arccos(np.clip(a @ b.T, -1, 1))


@lru_cache
def apart():
    """The same for all pairs of boxes   (3312, 3312)."""
    lat, lon = np.meshgrid(ROWS, COLUMNS, indexing="ij")
    at = np.stack([lat.ravel(), lon.ravel()], 1)
    return far(at, at)


def sizes(kind):
    """One sigma of each box   [Tg a month], from its mean month."""
    return CONFIG[kind]["size"] * sources()[kind].mean(0).ravel()


def in_space(kind):
    """How alike the errors of two boxes are   (3312, 3312)."""
    return np.exp(-apart() / CONFIG[kind]["km"])


def in_time(kind):
    """How alike the errors of two months are   (12, 12)."""
    gap = np.abs(np.subtract.outer(np.arange(12), np.arange(12)))
    return np.exp(-gap / CONFIG[kind]["months"])


def of_regions():
    """The covariance of the regions' sources   [Tg²], for `unknowns()` times twelve
    months: what the beliefs about the boxes add up to."""
    jobs = unknowns()
    out = np.zeros((len(jobs), 12, len(jobs), 12))
    for kind in ("rest", "wetlands"):
        which = [n for n, (k, _) in enumerate(jobs) if k == kind]
        inside = np.stack([(regions() == jobs[n][1]).ravel() for n in which])
        spread = inside * sizes(kind)
        space = spread @ in_space(kind) @ spread.T
        out[np.ix_(which, range(12), which, range(12))] = np.einsum(
            "ab,mn->ambn", space, in_time(kind)
        )
    return out.reshape(len(jobs) * 12, -1)


def tents(x, knots=CONFIG["belts"]):
    """What one at each knot, with straight lines between them, does at `x`
    (len(x), knots). The satellite's offsets have knots in latitude."""
    return np.stack([np.interp(x, knots, row) for row in np.eye(len(knots))], 1)


__all__ = [
    "CONFIG",
    "apart",
    "far",
    "field",
    "maps",
    "month_sum",
    "of_regions",
    "tents",
]
