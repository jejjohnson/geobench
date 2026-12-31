"""What the pages of chapter 14 share: the days of heat and rain at the long stations of Spain, their ranks, the Gaussian copula, and years drawn again."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import owens_t
from scipy.stats import norm

from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
FIRST, LAST = read_settings(HERE / "fetch_days.py")["years"]
YEARS = np.arange(FIRST, LAST + 1)


def stations():
    """Where the stations are, with the names that people use."""
    where = pd.read_csv(HERE / "data/stations.csv", index_col="id")
    where["name"] = [CONFIG["names"][i] for i in where.index]
    return where


def distances(where):
    """The distance between every two stations, km."""
    a, b = np.radians(where.lat.to_numpy()), np.radians(where.lon.to_numpy())
    h = (
        np.sin((a[:, None] - a) / 2) ** 2
        + np.cos(a[:, None]) * np.cos(a) * np.sin((b[:, None] - b) / 2) ** 2
    )
    return 2 * 6371.0 * np.arcsin(np.sqrt(h))


def days(kind):
    """Every day of a record, °C or mm, nan where there is none: the dates, and (day, station)."""
    with np.load(HERE / "data/days.npz") as f:
        raw = f[kind]
    when = pd.date_range(f"{FIRST}-01-01", f"{LAST}-12-31")
    return when, np.where(raw == -999, np.nan, raw / 10)


def anomalies(when, x):
    """Each station's days without the course of the season and the trend: what a parabola in the date and one in the year leave."""
    c, w = CONFIG["centre"], CONFIG["width"]
    a = (when.dayofyear.to_numpy() - c["day"]) / w["day"]
    b = (when.year.to_numpy() - c["year"]) / w["year"]
    basis = np.stack([np.ones(len(a)), a, a**2, b, b**2], 1)
    out = np.full(x.shape, np.nan)
    for s in range(x.shape[1]):
        seen = np.isfinite(x[:, s])
        fit = np.linalg.lstsq(basis[seen], x[seen, s], rcond=None)[0]
        out[seen, s] = x[seen, s] - basis[seen] @ fit
    return out


def season(kind):
    """The season in which a page asks for extremes: the year of each day, and the days of summer without season and trend (heat), or those of autumn as they are (rain)."""
    when, x = days(kind)
    keep = when.month.isin(CONFIG["summer" if kind == "heat" else "autumn"])
    when, x = when[keep], x[keep]
    return when.year.to_numpy(), anomalies(when, x) if kind == "heat" else x


def ranks(x):
    """Each column on the uniform scale, rank / (n + 1), nan where nothing was observed."""
    table = pd.DataFrame(x)
    return (table.rank() / (table.notna().sum() + 1)).to_numpy()


def pairs(where):
    """The two stations of every pair, and their distance, km."""
    i, j = np.triu_indices(len(where), 1)
    return i, j, distances(where)[i, j]


def classes(away):
    """Which pairs lie in each class of distances: (class, pair)."""
    b = CONFIG["bins"]
    return np.array(
        [(away > lo) & (away <= hi) for lo, hi in zip(b, b[1:], strict=False)]
    )


def by_year(year, u, levels, i, j):
    """For each year and pair, the days that both have, and by level the days on which the first, the second, and both pass it: (year, pair) and (year, pair, level, 3)."""
    n = np.zeros((len(YEARS), len(i)), "i4")
    over = np.zeros((len(YEARS), len(i), len(levels), 3), "i4")
    for t, y in enumerate(YEARS):
        now = u[year == y]
        seen = np.isfinite(now).astype("f8")
        n[t] = (seen.T @ seen)[i, j]
        for k, q in enumerate(levels):
            up = np.where(np.isfinite(now), now > q, 0).astype("f8")
            one = up.T @ seen
            over[t, :, k] = np.stack([one[i, j], one[j, i], (up.T @ up)[i, j]], -1)
    return n, over


def redraw(seed, many=CONFIG["redrawn"]):
    """How often each year is drawn when as many years are drawn again: (draw, year)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(len(YEARS), np.full(len(YEARS), 1 / len(YEARS)), many)


def measures(n, over):
    """The chance that the other station passes the level too, χ(q) and χ̄(q), from counts summed over years: (..., pair, level) each."""
    n = n[..., None]
    a, b, both = (over[..., k] / n for k in range(3))
    with np.errstate(divide="ignore", invalid="ignore"):
        too = 2 * both / (a + b)
        chi = 2 - 2 * np.log(1 - a - b + both) / (np.log1p(-a) + np.log1p(-b))
        bar = (np.log(a) + np.log(b)) / np.log(both) - 1
    return too, chi, np.where(both > 0, bar, -1.0)


def range_of(draws):
    """The ends of the range of draws along the first axis, on the last axis."""
    return np.moveaxis(np.nanquantile(draws, CONFIG["ends"], axis=0), 0, -1)


RHO = np.linspace(CONFIG["lowest"], CONFIG["steepest"], CONFIG["grid"])


def gaussian_too(q, rho):
    """P(V > q | U > q) of a Gaussian copula: 1 - 2 T(a, √((1-ρ)/(1+ρ))) / (1-q), with Owen's T and a the normal score of q."""
    a = norm.ppf(q)
    return 1 - 2 * owens_t(a, np.sqrt((1 - rho) / (1 + rho))) / norm.sf(a)


def gaussian_match(q, too):
    """The correlation with which a Gaussian copula has this chance at the level q."""
    return np.interp(too, gaussian_too(q, RHO), RHO)


def gumbel_too(q, theta):
    """P(V > q | U > q) of an extreme-value copula with extremal coefficient θ: (1 - 2q + q^θ) / (1-q)."""
    return (1 - 2 * q + q**theta) / (1 - q)


def gumbel_match(q, too):
    """The extremal coefficient with which such a copula has this chance at the level q."""
    return np.log(too * (1 - q) + 2 * q - 1) / np.log(q)
