"""How well a score tells two kinds of tiles apart, and groups of tiles by place."""

import numpy as np


def caught(score, y, false):
    """The share of the tiles with y = 1 above the line that a share `false` of the
    others passes."""
    y = np.asarray(y, bool)
    return [float((score[y] > np.quantile(score[~y], 1 - f)).mean()) for f in false]


def blocks(latitude, longitude, size):
    """A number for the square of `size` degrees that the middle of a tile lies in."""
    middle = latitude.shape[-1] // 2
    place = [np.floor(a[:, middle, middle] / size) for a in (latitude, longitude)]
    return (place[0] * 1000 + place[1]).astype(int)
