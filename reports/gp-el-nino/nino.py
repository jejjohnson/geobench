"""The index, month by month, and the months that are forecast."""

from pathlib import Path

import numpy as np

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)


class Record:
    """`y` the index [°C], `month` from 0 (January) to 11, `time` in years; `train` marks the months of the fit."""

    def __init__(self):
        with np.load(HERE / "data/nino34.npz") as f:
            self.year, self.month, self.y = f["year"], f["month"] - 1, f["index"]
        self.time = self.year + (self.month + 0.5) / 12
        self.train = (self.year >= CONFIG["train"][0]) & (
            self.year <= CONFIG["train"][1]
        )
        # how much the index varies in each calendar month, over the years of the fit; its average is 1
        spread = np.array(
            [self.y[self.train & (self.month == m)].std() for m in range(12)]
        )
        self.season = spread / spread.mean()

    def starts(self, leads):
        """The last month that a forecast sees, for each forecast of `leads` months that can be checked."""
        year, month = CONFIG["last_test"]
        last = int(np.flatnonzero((self.year == year) & (self.month == month - 1))[0])
        return np.arange(
            int(np.flatnonzero(self.year == CONFIG["tested"])[0]) - 1, last - leads + 1
        )
