"""The fires of Portugal by box of the weather and by day, 2001 to 2015, and log-linear rates on that table.

The fires and the land are those of chapter 21 (`../xev-portugal-fires`), here with every month of the year. The weather is ERA5, in boxes of 0.25 degrees.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from fires import HERE as OLD, Land, ranged

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(__file__)
START = pd.Timestamp(CONFIG["start"])


class Days:
    """The fires in a table of boxes and days.

    Attributes:
        land: The mainland in squares of 2 km.
        fires: Every fire, with its ``day`` from 0, its ``cell`` of 2 km and its ``box``.
        box: The box of each square.
        area: The land in each box   [km2].
        places: The latitude and longitude of each box.
        north, east: The middle of the land in each box   [km].
        counts: Fires   [box day].
        weather: `heat`, `thirst`, `wind`, `rain`, each [box day].
        known: Which days the models learn from; the others are hidden.
    """

    def __init__(self):
        self.land = land = Land()
        weather = xr.open_dataset(HERE / "data/weather.nc")
        where = pd.read_csv(HERE / "data/boxes.csv")
        names, self.box = np.unique(where.to_numpy(), axis=0, return_inverse=True)
        self.places, self.box = names, self.box.ravel()  # latitude and longitude of each box
        self.dates = pd.DatetimeIndex(weather.time.values)
        fires = pd.read_csv(OLD / "data/fires.csv", parse_dates=["when"])
        cell = land.cell(fires[["x", "y"]])
        self.fires = fires.assign(
            day=(fires.when.dt.normalize() - START).dt.days, cell=cell, box=self.box[cell]
        )
        self.area = np.bincount(self.box, land.area)
        self.east, self.north = (
            np.bincount(self.box, land.area * v) / self.area for v in land.middle.T
        )
        self.counts = np.zeros((len(names), len(self.dates)))
        np.add.at(self.counts, (self.fires.box, self.fires.day), 1)
        at = dict(
            latitude=xr.DataArray(names[:, 0], dims="box"),
            longitude=xr.DataArray(names[:, 1], dims="box"),
        )
        self.weather = {
            k: v.sel(at).transpose("box", "time").to_numpy().astype(float)
            for k, v in weather.items()
        }
        self.known = np.asarray(self.dates.year <= CONFIG["known"])

    def nearest(self, latitude, longitude):
        """The box whose middle is nearest to a place, in degrees."""
        away = (self.places[:, 0] - latitude) ** 2 + (np.cos(np.radians(latitude)) * (self.places[:, 1] - longitude)) ** 2
        return int(np.argmin(away))

    def map(self, days, km):
        """Where fires start, from the fires of some days and bumps of `km`: the density at each square   [1/km2]."""
        some = self.fires[days[self.fires.day]]
        return self.land.smooth(self.land.counts(some), km)

    def share(self, density):
        """The share of the fires that a density puts into each box."""
        return np.bincount(self.box, density * self.land.area)

    def scaled(self, values):
        """Values with mean 0 and spread 1 over the known days."""
        some = values[..., self.known]
        return (values - some.mean()) / some.std()

    def season(self, waves):
        """Waves of a year: rows of [day]."""
        turn = 2 * np.pi * (self.dates.dayofyear.to_numpy() - 1) / 365.25
        return [f(k * turn) for k in range(1, waves + 1) for f in (np.sin, np.cos)]

    def season_by_place(self):
        """The waves of a year, times a plane and its bends over the country: [box day] each."""
        x, y = ((v - v.mean()) / v.std() for v in (self.east, self.north))
        planes = [x, y, x * y, x * x, y * y]
        return [p[:, None] * w for p in planes for w in self.season(CONFIG["place_waves"])]

    def today(self, dry="thirst"):
        """The weather of the day: how dry the air is, the wind and the rain, and the bends of the first two.

        Args:
            dry: `heat` puts the hottest hour in the place of the thirst of the air.
        """
        w, tail = self.weather, CONFIG["tail"]
        dry, wind, rain = (
            self.scaled(v)
            for v in (
                w["heat"] if dry == "heat" else np.log(w["thirst"] + tail),
                w["wind"],
                np.log(w["rain"] + tail),
            )
        )
        return [dry, wind, rain, dry**2, wind**2, dry * wind]


def grouped(values, groups):
    """Which of so many groups of the same size each value falls into, from the lowest to the highest."""
    return np.argsort(np.argsort(values, kind="stable")) * groups // len(values)


def fit(days, columns, offset, use=None):
    """A log-linear rate by Newton's method, with an offset, no prior on the level and steps of a limited length (`fires.fit_rate` has none of these): the log of the fires expected in each box and day is the offset plus the columns times their slopes.

    Args:
        columns: The first is a constant, whose slope has no prior; each broadcasts to [box day].
        offset: The log of a rate that is given   [box or box day].
        use: Days to learn from, or the known ones.

    Returns:
        The slopes, and the covariance of the fit (Laplace).
    """
    use = days.known if use is None else use
    y = days.counts[:, use]
    pick = lambda c: np.broadcast_to(c, days.counts.shape)[:, use].ravel()
    X = np.stack([pick(c) for c in columns], 1)
    base, y = pick(offset), y.ravel()
    wide = np.r_[0.0, np.full(X.shape[1] - 1, CONFIG["prior"] ** -2.0)]
    beta = np.zeros(X.shape[1])
    beta[0] = np.log(y.sum() / np.exp(base).sum())
    newton = CONFIG["newton"]
    for _ in range(newton["steps"]):
        rate = np.exp(X @ beta + base)
        curve = (X.T * rate) @ X + np.diag(wide)
        step = np.linalg.solve(curve, X.T @ (y - rate) - wide * beta)
        beta = beta + step * min(1.0, newton["stride"] / np.abs(step).max())
        if np.abs(step).max() < newton["enough"]:
            return beta, np.linalg.inv(curve)
    raise RuntimeError("the search has not ended")


def log_rate(days, columns, offset, beta):
    """The log of the fires expected in each box and day."""
    return sum(b * np.broadcast_to(c, days.counts.shape) for b, c in zip(beta, columns, strict=True)) + offset


class Gain:
    """What a rate gains on the hidden years over the same rate everywhere and always, in nats a fire."""

    def __init__(self, days):
        self.days, hidden = days, ~days.known
        self.hidden = hidden
        self.counts = days.counts[:, hidden]
        self.flat = days.counts[:, days.known].sum() / days.known.sum()
        self.piece = np.arange(hidden.sum()) // CONFIG["span"]
        rng = np.random.default_rng(CONFIG["seed"])
        n = self.piece.max() + 1
        self.again = rng.integers(n, size=(CONFIG["redraws"], n))
        self.many = np.bincount(self.piece, self.counts.sum(0))

    def __call__(self, log_rates, fine=None):
        """Three sums for each piece of time: from when, from where among the boxes, and from where inside them.

        Args:
            log_rates: [box day].
            fine: The density of the map inside the boxes, for each fire that is hidden, against an even one: the log of the ratio   [fire].
        """
        rate = np.exp(log_rates[:, self.hidden])
        total, came = rate.sum(0), self.counts.sum(0)
        even = np.log(self.days.area / self.days.area.sum())
        when = came * np.log(total / self.flat) - (total - self.flat)
        where = (self.counts * (np.log(rate / total) - even[:, None])).sum(0)
        out = [np.bincount(self.piece, v) for v in (when, where)]
        if fine is not None:
            day = self.days.fires.day.to_numpy()
            some = self.hidden[day]
            place = np.cumsum(self.hidden)[day[some]] - 1
            out[1] = out[1] + np.bincount(self.piece[place], fine[some], len(self.many))
        return np.stack(out)

    def said(self, sums):
        """The gain from when, from where and from both, each with its range."""
        return dict(when=self.ranged(sums[0]), where=self.ranged(sums[1]), total=self.ranged(sums.sum(0)))

    def ranged(self, sums):
        """The mean of a sum over fires, and its range when pieces of the hidden time are drawn again."""
        return ranged(sums, self.many, self.again, CONFIG["quantiles"])
