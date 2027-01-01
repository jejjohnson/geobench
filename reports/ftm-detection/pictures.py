"""Sentinel-2 over the two test sites: a map of noises for each picture, and if there is
gas near a place that we know."""

import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from geobench.tutorials.groups import touching_groups
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
ELEVEN, TWELVE = 2, 3  # the bands 11 and 12 in the saved pictures


def spread(x):
    """Half of the range that holds the middle 68 %."""
    low, high = np.quantile(x, [0.16, 0.84])
    return float(high - low) / 2


class Site:
    """All pictures of a place. `bands` is (day, band, row, column), `about` says what
    is known of each day."""

    def __init__(self, name):
        self.name = name
        self.bands = np.load(HERE / f"data/{name}.npz")["bands"].astype(float)
        self.about = json.loads((HERE / f"data/{name}.json").read_text())
        self.day = [a["day"] for a in self.about]
        self.source = CONFIG["sources"][name]
        self.ratio = np.stack([self.dark(b[ELEVEN], b[TWELVE]) for b in self.bands])
        self.open = [d in CONFIG["open"][name] for d in self.day]
        # a picture is clear if it looks like the others of its orbit
        self.clear = [self.scatter(k) < CONFIG["calm"] for k in range(len(self.day))]

    @staticmethod
    def dark(eleven, twelve):
        """ln(B12 / B11) less its middle: methane makes it smaller."""
        ratio = np.log(twelve / eleven)
        return ratio - np.median(ratio)

    def others(self, k, ready=True):
        """The nearest pictures without gas of the same orbit."""
        same = [
            j
            for j, a in enumerate(self.about)
            if j != k
            and a["orbit"] == self.about[k]["orbit"]
            and a["clouds"] <= CONFIG["clouds"]
            and not self.open[j]
            and (not ready or self.clear[j])
        ]
        number = lambda j: np.datetime64(
            f"{self.day[j][:4]}-{self.day[j][4:6]}-{self.day[j][6:]}"
        )
        far = lambda j: abs((number(j) - number(k)).astype(int))
        return sorted(same, key=far)[: CONFIG["before"]]

    def scatter(self, k):
        rest = self.ratio[self.others(k, ready=False)]
        return spread(self.ratio[k] - np.median(rest, 0))

    def noises(self, k, ratio=None):
        """How much darker each pixel is than in the other pictures, in noises. A pixel
        that changes from week to week has more noise."""
        rest = self.ratio[self.others(k)]
        ratio = self.ratio[k] if ratio is None else ratio
        left = ratio - np.median(rest, 0)
        own = 1.48 * np.median(np.abs(rest - np.median(rest, 0)), 0)
        own = np.sqrt(
            CONFIG["least"] ** 2 + gaussian_filter(own, CONFIG["blur_own"]) ** 2
        )
        map_ = gaussian_filter(-left / own, CONFIG["blur"])
        map_ -= np.median(map_)
        return map_ / spread(map_)


def strongest(map_, source):
    """The highest line that still gives a find near the source: `touch` touching pixels
    above it, one of them within `near` pixels."""
    row, column = source
    y, x = np.indices(map_.shape)
    near = np.hypot(y - row, x - column) <= CONFIG["near"]
    low, high = 0.0, float(map_[near].max())
    for _ in range(CONFIG["halvings"]):
        middle = (low + high) / 2
        names, _ = touching_groups(map_ > middle, CONFIG["touch"])
        if names[near].any():
            low = middle
        else:
            high = middle
    return low


def empties(site):
    """The days without gas that are clear."""
    return [
        k
        for k, about in enumerate(site.about)
        if site.clear[k] and not site.open[k] and about["clouds"] <= CONFIG["clouds"]
    ]


def somewhere(site, rng):
    """A place near the pad."""
    far = CONFIG["about"]
    return tuple(int(s + rng.integers(-far, far + 1)) for s in site.source)
