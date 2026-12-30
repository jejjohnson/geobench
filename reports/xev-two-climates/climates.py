"""What the pages of chapter 9 share: the chance of an event in a climate, and how to compare two of them when one says "never"."""

from pathlib import Path

import numpy as np
from laws import ENDS

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
NEVER = CONFIG["never"]


def ratio(now, before):
    """How many times more likely, for each draw: p₁ / p₀, infinite where the climate before (practically) never brings the event."""
    now, before = np.asarray(now), np.asarray(before)
    with np.errstate(divide="ignore", invalid="ignore"):
        found = np.where(before > NEVER, now / before, np.inf)
    # an event that neither climate brings says nothing about them
    return np.where(now > NEVER, found, np.nan)


def ends(values):
    """Median and the two ends of the range, None where it is infinite. Each one is a value of the list, so that infinite ones can take part."""
    found = np.nanquantile(
        np.asarray(values, float), ENDS, method="inverted_cdf", axis=0
    )
    return [float(v) if np.isfinite(v) else None for v in found]
