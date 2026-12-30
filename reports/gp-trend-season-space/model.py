"""Trend, spells, season and weather over the Mediterranean as a sum of two Kronecker products.

    A = (K_trend + K_years + K_season) ⊗ S_slow + K_fast ⊗ (S_weather + noise I)

A table Y holds one row for each month and one column for each box, and vec(Y) puts its rows one after the
other. A is never built: the slow product is made diagonal in the units of the fast one (`Solved`), which
takes one eigendecomposition in time and one in space. gaussx solves the same sum (`SumOfKroneckers` with `solve`
and `logdet`) but keeps W and γ to itself, and the error bars here need them. `check.py` compares all of it with
the dense covariance.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import cholesky, eigh, solve_triangular
from scipy.optimize import minimize
from scipy.special import i0e, i1e

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
KM = np.pi * 6371.0 / 180  # km in a degree
# The settings and where a fit starts. We expect each within a factor of e or so of its value here:
#   the size (°C) and memory (years) of the trend
#   the size (°C), the smoothness within a year and the memory (years) of the season
#   what a single place adds to what the whole sea does, as a fraction of it, and the width (km) of that
#   the size (°C) and width (km) of the wide and of the narrow weather, and their memory (years)
#   the noise (°C)
#   the size (°C) and memory (years) of spells of a few years, if they are a part of their own
START = CONFIG["start"]  # fmt: skip
# The two choices that the comparison (`compare.py`) turns on: a part of its own for spells of a few years, and a
# season that keeps its mean over the year (1) and so can hold a trend as well
LINE = CONFIG[
    "line"
]  # °C a year: how steep a straight line shared by the whole sea may be, where one is added
OFF = CONFIG["off"]


def readings():
    """The boxes, the time of every month (years) and the temperature (months, boxes), °C."""
    boxes = pd.read_csv(HERE / "data/boxes.csv")
    table = pd.read_csv(HERE / "data/monthly.csv", index_col="month")
    return boxes, 1982 + (np.arange(len(table)) + 0.5) / 12, table.to_numpy()


def distances(boxes):
    """Great-circle distances between the boxes, km."""
    lon, lat = np.radians(boxes["lon"].to_numpy()), np.radians(boxes["lat"].to_numpy())
    cosine = np.sin(lat[:, None]) * np.sin(lat) + np.cos(lat[:, None]) * np.cos(
        lat
    ) * np.cos(lon[:, None] - lon)
    return 6371.0 * np.arccos(np.clip(cosine, -1, 1))


def whole_sea(boxes):
    """The weights that average the boxes over the area of the sea."""
    area = (np.cos(np.radians(boxes["lat"])) * boxes["sea_cells"]).to_numpy()
    return area / area.sum()


def matern(distance, width):
    """Matérn-3/2 with variance 1, and its derivative with respect to log width."""
    r = np.sqrt(3) * distance / width
    return (1 + r) * np.exp(-r), r**2 * np.exp(-r)


def parts(s, lag):
    """The four covariances in time, and the derivative of each with respect to the logs of its settings."""
    trend = s["trend"] ** 2 * np.exp(-0.5 * (lag / s["trend_years"]) ** 2)
    years, years_slope = (s["years"] ** 2 * M for M in matern(lag, s["years_long"]))
    # a kernel that repeats every year, minus its mean over a year: else the season can hold a trend as well
    sharp, turn = s["season_smooth"] ** -2, np.cos(2 * np.pi * lag) - 1
    out = 1 - s["season_mean"]
    level, level_slope = out * i0e(sharp), out * (i1e(sharp) - i0e(sharp))
    year = (np.exp(sharp * turn) - level) / (1 - level)
    year_slope = ((turn * np.exp(sharp * turn) - level_slope) + year * level_slope) / (
        1 - level
    )
    slowly = s["season"] ** 2 * np.exp(-0.5 * (lag / s["season_years"]) ** 2)
    season = slowly * year
    fast = np.exp(-lag / s["weather_years"])
    slopes = dict(
        trend=2 * trend, trend_years=trend * (lag / s["trend_years"]) ** 2,
        years=2 * years, years_long=years_slope,
        season=2 * season, season_smooth=-2 * sharp * slowly * year_slope, season_years=season * (lag / s["season_years"]) ** 2,
        weather_years=fast * lag / s["weather_years"],
    )  # fmt: skip
    return trend, years, season, fast, slopes


def both(fast, slow):
    """W and γ with Wᵀ fast W = I and Wᵀ slow W = diag(γ), and log|fast|."""
    lower = cholesky(fast, lower=True)
    half = solve_triangular(lower, slow, lower=True)
    white = solve_triangular(lower, half.T, lower=True)
    gamma, turn = eigh((white + white.T) / 2)
    return (
        solve_triangular(lower, turn, lower=True, trans="T"),
        np.clip(gamma, 0, None),
        2 * np.log(np.diag(lower)).sum(),
    )


@dataclass
class Solved:
    """The model at one choice of settings, conditioned on a table of readings."""

    settings: dict
    lag: np.ndarray
    distance: np.ndarray
    Y: np.ndarray
    line: np.ndarray | None = (
        None  # years from the middle: adds one straight line that the whole sea shares
    )

    def __post_init__(self):
        s = self.settings
        self.K_trend, self.K_years, self.K_season, self.K_fast, self.slopes = parts(
            s, self.lag
        )
        self.local, self.wide, self.narrow = (
            [s[n] ** 2 * M for M in matern(self.distance, s[f"{n}_km"])]
            for n in ("local", "wide", "narrow")
        )
        self.S_slow = (
            1 + self.local[0]
        )  # the whole sea together, and each place on its own
        self.S_weather = self.wide[0] + self.narrow[0]
        self.S_fast = self.S_weather + s["noise"] ** 2 * np.eye(len(self.distance))
        self.K_slow = self.K_trend + self.K_years + self.K_season
        self.W_t, self.gamma_t, logdet_t = both(self.K_fast, self.K_slow)
        self.W_s, self.gamma_s, logdet_s = both(self.S_fast, self.S_slow)
        self.total = np.outer(self.gamma_t, self.gamma_s) + 1
        self.V = self.solve(self.Y)
        n_t, n_s = self.Y.shape
        logdet = np.log(self.total).sum() + n_s * logdet_t + n_t * logdet_s
        self.score = -0.5 * (
            np.sum(self.Y * self.V) + logdet + self.Y.size * np.log(2 * np.pi)
        )
        if (
            self.line is not None
        ):  # one more vector, L = line ⊗ 1, with an unknown slope: a rank-one update of A
            L = np.outer(self.line, np.ones(n_s))
            self.U = self.solve(L)
            seen = LINE**-2 + np.sum(L * self.U)
            self.slope, self.slope_sd = np.sum(self.U * self.Y) / seen, seen**-0.5
            self.score += 0.5 * self.slope**2 * seen - 0.5 * np.log(LINE**2 * seen)
            self.V = self.V - self.slope * self.U

    def solve(self, table):
        """The covariance (without the straight line) solved against a table."""
        return self.W_t @ ((self.W_t.T @ table @ self.W_s) / self.total) @ self.W_s.T

    def gradient(self):
        """The derivatives of the score with respect to the log of every setting, without that of an eigenvector."""
        eye = 2 * self.settings["noise"] ** 2 * np.eye(len(self.S_slow))
        change = {name: (dK, self.S_slow) for name, dK in self.slopes.items()}
        change["weather_years"] = (self.slopes["weather_years"], self.S_fast)
        change["noise"] = (self.K_fast, eye)
        for name, K in (
            ("local", self.K_slow),
            ("wide", self.K_fast),
            ("narrow", self.K_fast),
        ):
            value, slope = getattr(self, name)
            change |= {name: (K, 2 * value), f"{name}_km": (K, slope)}
        out = {}
        for name, (dK, dS) in change.items():
            fit = np.sum(self.V * (dK @ self.V @ dS))
            trace = (
                np.sum(self.W_t * (dK @ self.W_t), axis=0)
                @ (1 / self.total)
                @ np.sum(self.W_s * (dS @ self.W_s), axis=0)
            )
            if self.line is not None:
                trace -= self.slope_sd**2 * np.sum(self.U * (dK @ self.U @ dS))
            out[name] = 0.5 * (fit - trace)
        return out

    def means(self, lag=None):
        """The best guess of the trend, the years, the season and the weather, at the months themselves or at others
        (`lag` between those and the ones we read), °C."""
        trend, years, season, fast = (
            (self.K_trend, self.K_years, self.K_season, self.K_fast)
            if lag is None
            else parts(self.settings, lag)[:4]
        )
        return dict(
            trend=trend @ self.V @ self.S_slow,
            years=years @ self.V @ self.S_slow,
            season=season @ self.V @ self.S_slow,
            weather=fast @ self.V @ self.S_weather,
        )

    # `variance`, `warming` and `draws` are for the sum without the straight line
    def variance(self, rows, prior, slow=True):
        """The variance of a slow part, or of the weather: `rows` (M, months) is its covariance in time with the
        readings, and `prior` (M,) its own variance there."""
        S = self.S_slow if slow else self.S_weather
        return (
            np.outer(prior, np.diag(S))
            - (rows @ self.W_t) ** 2 @ (1 / self.total) @ ((S @ self.W_s) ** 2).T
        )

    def warming(self, over, where, K=None):
        """A contrast of the trend (or of the slow part with the covariance `K` in time), `over` (K, months) and `where` (L, boxes): the best guess and its standard
        deviation, both (K, L), °C."""
        rows, maps = over @ (self.K_trend if K is None else K), where @ self.S_slow
        prior = np.outer(np.sum(rows * over, axis=1), np.sum(maps * where, axis=1))
        shrunk = (rows @ self.W_t) ** 2 @ (1 / self.total) @ ((maps @ self.W_s) ** 2).T
        return rows @ self.V @ maps.T, np.sqrt(prior - shrunk)

    def forecast(self, lag, line=None):
        """New readings at other months: their best guess and standard deviation, °C. `line` is the years of
        those months from the same middle as `self.line`."""
        trend, years, season, fast = parts(self.settings, lag)[:4]
        slow = trend + years + season
        # Cov[y*, Y] W = (slow W_t) ⊗ (S_slow W_s) + (fast W_t) ⊗ (S_fast W_s): the square of a sum of two products
        a, b, p, q = (
            slow @ self.W_t,
            fast @ self.W_t,
            self.S_slow @ self.W_s,
            self.S_fast @ self.W_s,
        )
        inner = 1 / self.total
        shrunk = (
            a**2 @ inner @ (p**2).T
            + b**2 @ inner @ (q**2).T
            + 2 * (a * b) @ inner @ (p * q).T
        )
        prior = sum(
            self.settings[name] ** 2 for name in ("trend", "years", "season")
        ) * np.diag(self.S_slow) + np.diag(self.S_fast)
        guess, variance = (
            slow @ self.V @ self.S_slow + fast @ self.V @ self.S_fast,
            prior - shrunk,
        )
        if self.line is not None:
            guess = guess + self.slope * line[:, None]
            variance = (
                variance
                + self.slope_sd**2
                * (
                    line[:, None]
                    - slow @ self.U @ self.S_slow
                    - fast @ self.U @ self.S_fast
                )
                ** 2
            )
        return guess, np.sqrt(variance)

    def draws(self, rng, count, boxes):
        """Versions of the four parts that explain the readings equally well (Matheron's rule), at some boxes."""
        n_t, n_s = self.Y.shape
        half = lambda K: cholesky(K + 1e-9 * np.eye(len(K)), lower=True)  # noqa: E731
        slow, fast, noise = (
            half(self.S_slow),
            half(self.S_weather),
            self.settings["noise"],
        )
        times = {
            "trend": half(self.K_trend),
            "years": half(self.K_years),
            "season": half(self.K_season),
            "weather": half(self.K_fast),
        }
        out = {name: [] for name in times}
        for _ in range(count):
            prior = {
                name: L
                @ rng.normal(size=(n_t, n_s))
                @ (fast if name == "weather" else slow).T
                for name, L in times.items()
            }
            error = noise * times["weather"] @ rng.normal(size=(n_t, n_s))
            left = self.Y - sum(prior.values()) - error
            V = self.solve(left)
            for name, K, S in (
                ("trend", self.K_trend, self.S_slow),
                ("years", self.K_years, self.S_slow),
                ("season", self.K_season, self.S_slow),
                ("weather", self.K_fast, self.S_weather),
            ):
                out[name].append((prior[name] + K @ V @ S)[:, boxes])
        return {name: np.stack(values) for name, values in out.items()}


def fit(lag, distance, Y, start=None, fixed=OFF, line=None):
    """The settings with the highest score plus their weak prior. The `fixed` ones stay as they are."""
    names = [name for name in START if name not in fixed]
    centre = np.log([START[name] for name in names])

    def loss(x):
        try:
            solved = Solved(
                {**OFF, **fixed, **dict(zip(names, np.exp(x), strict=True))},
                lag,
                distance,
                Y,
                line,
            )
        except np.linalg.LinAlgError:
            return 1e12, np.zeros(len(x))
        slope = solved.gradient()
        return -solved.score + 0.5 * (x - centre) @ (x - centre), np.array(
            [-slope[name] for name in names]
        ) + x - centre

    first = centre if start is None else np.log([start[name] for name in names])
    found = minimize(
        loss,
        first,
        jac=True,
        method="L-BFGS-B",
        bounds=[(c - 3, c + 3) for c in centre],
        options=dict(maxiter=600, ftol=1e-9),
    )
    return {
        **OFF,
        **fixed,
        **{name: float(v) for name, v in zip(names, np.exp(found.x), strict=True)},
    }, found


def usual(t, Y, t_new):
    """The usual way: the mean of each calendar month, then a straight line for each box, with the error
    bars of ordinary least squares. Predictions at `t_new`, their standard deviation, and the slope with its own."""
    month, new = (
        np.round((t % 1) * 12 - 0.5).astype(int),
        np.round((t_new % 1) * 12 - 0.5).astype(int),
    )
    X = np.hstack([np.eye(12)[month], (t - t.mean())[:, None]])
    X_new = np.hstack([np.eye(12)[new], (t_new - t.mean())[:, None]])
    inverse = np.linalg.inv(X.T @ X)
    weights = inverse @ X.T @ Y
    left = Y - X @ weights
    noise = np.sqrt((left**2).sum(axis=0) / (len(t) - 13))
    sd = np.sqrt(1 + np.einsum("ij,jk,ik->i", X_new, inverse, X_new))[:, None] * noise
    return X_new @ weights, sd, weights[-1], np.sqrt(inverse[-1, -1]) * noise
