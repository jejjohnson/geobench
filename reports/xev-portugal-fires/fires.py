"""The fires, the land in cells of 2 km, and maps of where fires start."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

from geobench.kb.backends.numpy.clustering import square_cells
from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
SIDE = CONFIG["cell"]


class Land:
    """The mainland in square cells, and the fires of its summers.

    Attributes:
        table: What the land is like in each cell.
        area: The land in each cell   [km2].
        fires: The fires of the summers, with their ``year`` and ``cell``.
    """

    def __init__(self):
        self.table = pd.read_csv(HERE / "data/cells.csv")
        self.middle = self.table[["x", "y"]].to_numpy()
        self.area = self.table.land.to_numpy() * SIDE**2
        self.low = self.middle.min(0) - SIDE / 2
        at = np.floor((self.middle - self.low) / SIDE).astype(int)
        self.at, self.shape = tuple(at.T), tuple(at.max(0) + 1)
        self.tree = cKDTree(self.middle)
        fires = pd.read_csv(HERE / "data/fires.csv", parse_dates=["when"])
        fires = fires[fires.when.dt.month.between(*CONFIG["months"])].reset_index(
            drop=True
        )
        self.fires = fires.assign(
            year=fires.when.dt.year, cell=self.cell(fires[["x", "y"]])
        )

    def cell(self, places):
        """The nearest cell with land, for each place."""
        return self.tree.query(np.asarray(places))[1]

    def raster(self, values):
        """Values of the cells as a map, zero in the sea; axis 0 goes east."""
        out = np.zeros(self.shape)
        out[self.at] = values
        return out

    def counts(self, fires=None):
        """How many fires started in each cell."""
        cells = (self.fires if fires is None else fires).cell
        return np.bincount(cells, minlength=len(self.area)).astype(float)

    def smooth(self, counts, km, share=CONFIG["anywhere"], seen=None):
        """A map of where fires start, from counts and a Gaussian of width `km`.

        The fires near a border count for the land that is there. A small `share` is
        spread over the whole country, so no cell has a chance of zero. `seen` are the
        cells whose counts are known; the others count as sea, so a hidden place gets
        the rate of the land round it, and the mean rate where nothing is near.

        Returns:
            The density at each cell, which sums to 1 over the land   [1/km2].
        """
        wide = dict(sigma=km / SIDE, mode="constant", truncate=CONFIG["truncate"])
        near = gaussian_filter(self.raster(counts), **wide)[self.at]
        known = self.area if seen is None else self.area * seen
        land = gaussian_filter(self.raster(known), **wide)[self.at]
        rate = np.where(
            land > 0, near / np.where(land > 0, land, 1), counts.sum() / known.sum()
        )
        return (1 - share) * rate / (rate * self.area).sum() + share / self.area.sum()

    def filled(self, counts, km, seen):
        """The same map as a rate, for places that were hidden: fires for each km2 of the land that was seen."""
        density = self.smooth(np.where(seen, counts, 0), km, seen=seen)
        return density * counts[seen].sum() / (density * self.area)[seen].sum()

    def scatter(self, density, n, rng):
        """`n` places drawn from a density, spread evenly inside their cells."""
        chance = density * self.area
        cells = rng.choice(len(chance), n, p=chance / chance.sum())
        return self.middle[cells] + rng.uniform(-SIDE / 2, SIDE / 2, (n, 2))


def squares(places, side):
    """The square of a coarse grid that each place is in: a number from 0."""
    return square_cells(np.asarray(places), side, 0.0)


def ranged(total, count, again, ends):
    """A mean over fires, from the sums in each square, and its range when the squares are drawn again."""
    return rounded(
        [
            total.sum() / count.sum(),
            *np.quantile([total[i].sum() / count[i].sum() for i in again], ends),
        ],
        4,
    )


def features(table, land):
    """What a cell is like, in numbers with mean 0 and spread 1 over the land.

    People and the rough ground span factors of ten, so they go in as logarithms.

    Returns:
        One column for each name in the settings, and the spread that each was divided by.
    """
    raw = dict(
        people=np.log1p(table.people / land.area),
        trees=np.log1p(table.trees),
        steep=np.log1p(table.rough),
        height=table.height / 1000,
        crops=np.sqrt(table.crops),
    )
    columns = np.column_stack([raw[name] for name in CONFIG["features"]])
    middle = np.average(columns, axis=0, weights=land.area)
    spread = np.sqrt(np.average((columns - middle) ** 2, axis=0, weights=land.area))
    return (columns - middle) / spread, spread


def fit_rate(X, counts, area):
    """A log-linear intensity by Newton's method: log rate = X beta, with normal priors.

    Args:
        X: The columns, the first one a constant   [cell column].
        counts: Fires in each cell.
        area: Land (times summers) in each cell   [km2].

    Returns:
        The best coefficients and their covariance (Laplace).
    """
    wide = (
        1
        / np.r_[
            CONFIG["prior"]["level"], np.full(X.shape[1] - 1, CONFIG["prior"]["slope"])
        ]
        ** 2
    )
    beta = np.r_[np.log(counts.sum() / area.sum()), np.zeros(X.shape[1] - 1)]
    middle = np.r_[CONFIG["prior"]["middle"], np.zeros(X.shape[1] - 1)]
    for _ in range(CONFIG["newton"]["steps"]):
        rate = area * np.exp(X @ beta)
        slope = X.T @ (counts - rate) - wide * (beta - middle)
        curve = (X.T * rate) @ X + np.diag(wide)
        step = np.linalg.solve(curve, slope)
        beta = beta + step
        if np.abs(step).max() < CONFIG["newton"]["enough"]:
            return beta, np.linalg.inv(curve)
    raise RuntimeError("the search has not ended")


def gain(density, counts, land):
    """How much better a density places fires than an even one: nats a fire."""
    return float((counts * np.log(density * land.area.sum())).sum() / counts.sum())
