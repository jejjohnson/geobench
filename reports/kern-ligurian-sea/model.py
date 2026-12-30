"""The station in the Ligurian Sea, eight base kernels, and ridge regression with each of them."""

from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
YEAR = CONFIG["year"]  # days
START, SPLIT = (
    CONFIG["start"],
    CONFIG["split"],
)  # day 0 of the archive; the cruises before 2002 are fitted, the later ones are hidden
CENTRE = CONFIG[
    "centre"
]  # the year from which the linear and the polynomial kernel measure
ELL, RATIO = (
    CONFIG["ell"],
    CONFIG["ratio"],
)  # where the sliders start: a length in years, and (noise / size)²


def cruises(depth=10):
    """Year and temperature of each cruise at one depth, and which of them are fitted."""
    with np.load(HERE / "data/station.npz") as d:
        year, value = (
            START + d["day"] / YEAR,
            d["temperature"][:, list(d["depth"]).index(depth)],
        )
    good = np.isfinite(value)
    return year[good], value[good], year[good] < SPLIT


def buoy():
    """Hour and temperature. An hour that is more than 2 °C off the median of the readings around it is a fault of the sensor."""
    with np.load(HERE / "data/buoy.npz") as d:
        hour, value = d["hour"], d["surface"].astype(float)
    around = np.median(
        np.lib.stride_tricks.sliding_window_view(np.pad(value, 6, mode="edge"), 13),
        axis=1,
    )
    good = abs(value - around) <= 2
    return hour[good], value[good]


def daily():
    """Day and mean temperature of the buoy, for days with at least 12 hours."""
    hour, value = buoy()
    days, where, count = np.unique(hour // 24, return_inverse=True, return_counts=True)
    return days[count >= 12], (np.bincount(where, value) / count)[count >= 12]


def sea():
    """The cruises as the browser wants them: years since 2000, °C, and how many of them are fitted."""
    year, value, mine = cruises()
    return dict(
        x=(year - CENTRE).round(5).tolist(),
        y=value.round(3).tolist(),
        fitted=int(mine.sum()),
    )
