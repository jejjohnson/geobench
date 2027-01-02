"""What the fits of chapter 29 share about ranges: the middle and the 90 % range of some
draws, and how far several totals lie apart beyond the errors they state."""

import numpy as np
from scipy.stats import norm

from geobench.tutorials.hidden import hidden_spread
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PARTS = (0.05, 0.5, 0.95)
NINETY = float(norm.ppf(PARTS[-1]))  # from a spread to half of a 90 % range


def ranged(values):
    """The middle and the 90 % range."""
    return [float(v) for v in np.quantile(values, PARTS)]


def hidden(logs, errors):
    """`hidden_spread` on the grid and with the guess of this chapter: the grid, the chance
    of each value, and the mean and its error under each."""
    low, high, count = CONFIG["grid"]
    grid = np.linspace(low, high, int(count))
    return grid, *hidden_spread(logs, errors, grid, CONFIG["usual"])
