"""How wrong the maps may be, box by box and month by month, and what follows for the
regions: the prior covariance that every way of inverting shares."""

from functools import lru_cache

import numpy as np
from world import COLUMNS, ROWS, field, maps, month_sum, regions, sources, unknowns

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


@lru_cache
def apart():
    """How far the boxes are from each other   [km], (3312, 3312)."""
    lat, lon = (
        np.deg2rad(v).ravel() for v in np.meshgrid(ROWS, COLUMNS, indexing="ij")
    )
    at = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    return 6371 * np.arccos(np.clip(at.T @ at, -1, 1))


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


def tents(lat):
    """What an offset at each belt does to a column at `lat`   (len(lat), belts)."""
    belts = CONFIG["belts"]
    return np.stack([np.interp(lat, belts, row) for row in np.eye(len(belts))], 1)


__all__ = ["CONFIG", "apart", "field", "maps", "month_sum", "of_regions", "tents"]
