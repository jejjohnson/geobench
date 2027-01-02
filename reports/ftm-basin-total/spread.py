"""What the fits of chapter 29 share about ranges: the middle and the 90 % range of some
draws, and how far several totals lie apart beyond the errors they state."""

import numpy as np
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PARTS = (0.05, 0.5, 0.95)
NINETY = float(norm.ppf(PARTS[-1]))  # from a spread to half of a 90 % range


def ranged(values):
    """The middle and the 90 % range."""
    return [float(v) for v in np.quantile(values, PARTS)]


def hidden_spread(logs, errors):
    """Several logarithms with errors, around one mean: how much more they spread than
    their errors say. Gives a grid of this extra spread, the chance of each value (a bell
    around zero before the data), and the mean and its error under each."""
    grid = np.linspace(*CONFIG["grid"][:2], int(CONFIG["grid"][2]))
    wide = grid[:, None] ** 2 + np.asarray(errors) ** 2
    weight = (1 / wide).sum(1)
    mean = (logs / wide).sum(1) / weight
    score = -0.5 * (np.log(wide) + (logs - mean[:, None]) ** 2 / wide).sum(1)
    score -= 0.5 * np.log(weight)  # the mean is unknown too
    score -= 0.5 * (grid / CONFIG["usual"]) ** 2
    p = np.exp(score - score.max())
    return grid, p / p.sum(), mean, 1 / np.sqrt(weight)
