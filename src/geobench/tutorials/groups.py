"""Groups of touching pixels: what a plume's map leaves above a line."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import label


TOUCH = np.ones((3, 3))  # pixels that share a corner touch


def touching_groups(mask: np.ndarray, least: int = 1) -> tuple[np.ndarray, int]:
    """The groups of at least ``least`` touching pixels of a mask.

    Pixels that share an edge or a corner touch. Returns the number of each pixel's
    group, zero outside them, and how many groups there are. The numbers of groups that
    are too small aren't used again, so the largest can exceed the count.
    """
    names, count = label(mask, TOUCH)
    keep = np.bincount(names.ravel(), minlength=count + 1) >= least
    keep[0] = False
    return np.where(keep[names], names, 0), int(keep.sum())
