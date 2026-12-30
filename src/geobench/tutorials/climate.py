"""Made-up years with the season, the scatter and the memory of a daily record, whose
extremes are known: to test whether a range holds the truth."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from scipy.signal import lfilter
from scipy.stats import genpareto, norm


if TYPE_CHECKING:
    from jaxtyping import Float, Int


class SimulatedClimate:
    """Seasons like those of a record: the mean and spread of each day of the year, the
    law of the anomalies, and a memory from one day to the next. Every year is like the
    others.

    Attributes:
        day: The days of the year that are simulated.
        mean: The mean of each of them, in the unit of the record.
        sd: Their spread, in the same unit.
        shape: The shape of the generalised Pareto law in the upper tail.

    Args:
        when: The day of the year of each value of the record.
        values: The record.
        season: The first and the last day of the year to simulate.
        waves: The degree of the polynomial through the means.
        tail: The share of the anomalies above which their law is a generalised Pareto.
        memory: The correlation of one day with the next, in normal scores.
        settle: Days before the first one, for the memory to forget its start.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> days = np.tile(np.arange(1, 101), 50)
        >>> climate = SimulatedClimate(
        ...     days,
        ...     20 + rng.normal(size=days.size),
        ...     season=(1, 100),
        ...     waves=2,
        ...     tail=0.95,
        ...     memory=0.8,
        ...     settle=40,
        ... )
        >>> years = climate.draw(200, rng)
        >>> years.shape, round(float(years.mean()))
        ((200, 100), 20)
    """

    def __init__(
        self,
        when: Int[np.ndarray, " value"],
        values: Float[np.ndarray, " value"],
        *,
        season: tuple[int, int],
        waves: int,
        tail: float,
        memory: float,
        settle: int,
    ) -> None:
        inside = (when >= season[0]) & (when <= season[1])
        t, y = when[inside].astype(float), values[inside]
        mean = np.polynomial.Polynomial.fit(t, y, waves)
        spread = np.polynomial.Polynomial.fit(t, (y - mean(t)) ** 2, waves // 2)
        self.day = np.arange(season[0], season[1] + 1.0)
        self.mean, self.sd = mean(self.day), np.sqrt(spread(self.day))
        self.tail, self.memory, self.settle = tail, memory, settle
        self._sorted = np.sort((y - mean(t)) / np.sqrt(spread(t)))
        self._start = np.quantile(self._sorted, tail)
        self.shape, _, self._scale = genpareto.fit(
            self._sorted[self._sorted > self._start] - self._start, floc=0
        )

    def anomaly(self, u: Float[np.ndarray, "*shape"]) -> Float[np.ndarray, "*shape"]:
        """The anomaly that a share u of the days stays below, in spreads: that of the
        record, and a generalised Pareto law at the top."""
        many = len(self._sorted)
        middle = np.interp(u, (np.arange(many) + 0.5) / many, self._sorted)
        rest = np.maximum(u - self.tail, 0) / (1 - self.tail)
        top = self._start + genpareto.ppf(rest, self.shape, scale=self._scale)
        return np.where(rest > 0, top, middle)

    def draw_anomalies(
        self, years: int, days: int, rng: np.random.Generator
    ) -> Float[np.ndarray, "year day"]:
        """Anomalies of days in a row, in spreads, with the memory and no season."""
        a = self.memory
        steps = rng.standard_normal((years, self.settle + days)) * np.sqrt(1 - a**2)
        scores = lfilter([1], [1, -a], steps, axis=1)[:, self.settle :]
        return self.anomaly(norm.cdf(scores))

    def draw(
        self, years: int, rng: np.random.Generator
    ) -> Float[np.ndarray, "year day"]:
        """The simulated days of so many years, in the unit of the record."""
        return self.mean + self.sd * self.draw_anomalies(years, len(self.day), rng)
