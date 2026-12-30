"""Tutorial 7.4: the wettest day of each month in Valencia, in a GEV whose location and scale go round with the year. Writes `fits/harmonics.json`."""

import json

import jax
import numpy as np
import pandas as pd
from laws import (
    HERE,
    at_least,
    both,
    foreseen,
    level,
    posterior,
    posteriors,
    shift,
    three,
)
from pyrox_xtreme.primitives import design_matrix, gev_cdf, gev_return_level
from scores import hidden_years

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR, PERIOD, FOLDS = CONFIG["prior"], CONFIG["period"], CONFIG["folds"]
FIRST, LAST = CONFIG["years"]
MONTHS = np.arange(1, 13)
KEY = jax.random.PRNGKey(CONFIG["seed"])
RECORD = HERE.parent / "xev-valencia-wettest-day/data/noaa.csv"


def checked(v, worth):
    """The draws, if they are worth enough independent ones."""
    if not (np.asarray(worth) >= CONFIG["least"]).all():
        raise RuntimeError("The draws of a fit are worth too little.")
    return np.asarray(v)


def days():
    """The rain of each day, mm, without the missing days."""
    table = pd.read_csv(RECORD, parse_dates=["day"]).dropna().set_index("day").rain
    return table.loc[str(FIRST) : str(LAST)]


def wettest_of_months():
    """The wettest day of each month with enough days: year, month, mm."""
    rain = days()
    of = rain.groupby([rain.index.year, rain.index.month])
    top = of.max()[of.count() >= CONFIG["least_days"]]
    year, month = (top.index.get_level_values(i).to_numpy() for i in (0, 1))
    return year, month, top.to_numpy()


def waves(month, many):
    """cos and sin of the year and of its fractions: (value, 2 many). The columns next to the ones, and none for no waves; `season.py` of xev-valencia-rain-season has them with the ones, in JAX."""
    turn = 2 * np.pi * (np.asarray(month) - 1) / 12
    columns = [f(k * turn) for k in range(1, many + 1) for f in (np.cos, np.sin)]
    return np.array(columns).reshape(2 * many, len(month)).T


def numbers(v, many):
    """μ, σ and ξ of the twelve months for each draw: (draw, month), (draw, month), (draw, 1)."""
    loc, scale, shape = jax.vmap(lambda u: both(u, waves(MONTHS, many)))(v)
    return np.asarray(loc), np.asarray(scale), np.asarray(shape)[:, None]


def below(value, law):
    """The chance that each month stays below a value: (draw, month)."""
    return np.asarray(gev_cdf(np.asarray(value), *law))


def level_of_year(period, law):
    """The level that the wettest day of the year passes once in so many years: no month passes it, with a chance of 1 - 1 / period."""
    low, high, steps = CONFIG["search"]
    low, high = (np.full((len(law[0]), 1), v) for v in (low, high))
    for _ in range(int(steps)):
        middle = np.sqrt(low * high)
        rare = below(middle, law).prod(1, keepdims=True) > 1 - 1 / period
        low, high = np.where(rare, low, middle), np.where(rare, middle, high)
    return np.sqrt(low * high)[:, 0]


def fit(y, month, year, many, low):
    """The fit with so many waves, and what the hidden years say about it."""
    terms, x, y = at_least(low), waves(month, many), np.maximum(y, low)
    how = dict(prior=PRIOR, law=both, terms=terms)
    v, worth = posterior(KEY, y, x, **how)
    score = hidden_years(
        KEY, y, x[None], FOLDS, year=year - FIRST, least=CONFIG["least"], **how
    )
    return checked(v, worth), float(worth), float(score[0])


def month_by_month(y, month, year):
    """Twelve GEVs that know nothing of each other."""
    low = CONFIG["low"]
    how, score = dict(prior=PRIOR, terms=at_least(low)), 0.0
    place = (year - FIRST, month - 1)
    table, seen = np.full((LAST - FIRST + 1, 12), low), np.zeros((LAST - FIRST + 1, 12))
    table[place], seen[place] = np.maximum(y, low), 1.0
    none = np.zeros((12, len(table), 0))
    v = checked(*posteriors(jax.random.split(KEY, 12), table.T, none, seen.T, **how))
    part = np.arange(len(table)) % FOLDS
    for fold in range(FOLDS):
        left = seen.T * (part != fold)
        u = checked(*posteriors(jax.random.split(KEY, 12), table.T, none, left, **how))
        for m in range(12):
            given = foreseen(u[m], table[:, m], none[m], shift, at_least(low))
            score += given[(part == fold) & (seen[:, m] > 0)].sum()
    return v, float(score)


def spread(shapes):
    """How far the shapes of the months, (month, draw), are from one shape: a χ² with 11 degrees of freedom."""
    middle, weight = shapes.mean(1), 1 / shapes.var(1)
    same = (weight * middle).sum() / weight.sum()
    return float((weight * (middle - same) ** 2).sum())


if __name__ == "__main__":
    year, month, y = wettest_of_months()
    storm, autumn = CONFIG["storm"], np.isin(MONTHS, CONFIG["autumn"])
    counts = np.bincount(month, minlength=13)[1:]

    fits, draws = {}, {}
    for many in range(CONFIG["most_waves"] + 1):
        v, worth, score = fit(y, month, year, many, CONFIG["low"])
        law = numbers(v, many)
        draws[many] = v
        over = (1 - below(storm, law)) * counts
        fits[many] = dict(
            unknowns=int(v.shape[1]),
            worth=worth,
            hidden=score,
            shape=three(v[:, -1]),
            location=three(law[0]),
            scale=three(law[1]),
            month=three(
                np.stack([level(PERIOD, v, x, both) for x in waves(MONTHS, many)], 1)
            ),
            year=three(level_of_year(PERIOD, law)),
            storms=dict(autumn=three(over[:, autumn].sum(1)), all=three(over.sum(1))),
        )
    single, score = month_by_month(y, month, year)
    alone = dict(
        unknowns=single.shape[0] * single.shape[2],
        hidden=score,
        location=[three(v[:, 0]) for v in single],
        shape=[three(v[:, -1]) for v in single],
        month=[three(level(PERIOD, v, [])) for v in single],
        spread=spread(single[:, :, -1]),
        year=three(
            level_of_year(
                PERIOD,
                (single[:, :, 0].T, np.exp(single[:, :, 1]).T, single[:, :, 2].T),
            )
        ),
    )

    # what the line below which a month counts as dry does to the rare storms
    lines = {}
    for low in CONFIG["lows"]:
        x, how = waves(month, CONFIG["waves"]), dict(prior=PRIOR, law=both)
        v = checked(*posterior(KEY, np.maximum(y, low), x, terms=at_least(low), **how))
        lines[str(low)] = dict(
            dry=int((y <= low).sum()),
            shape=three(v[:, -1]),
            year=three(level_of_year(PERIOD, numbers(v, CONFIG["waves"]))),
        )

    # the wettest day of the year, by one GEV
    yearly = pd.Series(y).groupby(year).max()
    none = np.zeros((len(yearly), 0))
    v = checked(*posterior(KEY, yearly.to_numpy(), none, prior=CONFIG["yearly"]))
    axis = CONFIG["periods"]
    periods = np.sort(np.append(np.geomspace(axis[0], axis[1], axis[2]), PERIOD))
    chosen = numbers(draws[CONFIG["waves"]], CONFIG["waves"])

    # which month brings a storm above a level, if there is one: the chances of the months, as shares
    levels = np.linspace(*CONFIG["levels"])
    share = []
    for z in levels:
        over = 1 - below(z, chosen)
        share.append((over / over.sum(1, keepdims=True)).mean(0).tolist())

    # do the months of a year know of each other?
    table = pd.Series(y, index=[year, month]).unstack()
    ranks = table.rank().to_numpy()
    next_to = [np.corrcoef(ranks[:, m], ranks[:, m + 1])[0, 1] for m in range(11)]
    out = dict(
        years=[FIRST, LAST],
        months=dict(year=year.tolist(), month=month.tolist(), rain=y.tolist()),
        zeros=[int(((y == 0) & (month == m)).sum()) for m in MONTHS],
        mean=[float(y[month == m].mean()) for m in MONTHS],
        storms=[int(((y > storm) & (month == m)).sum()) for m in MONTHS],
        design=np.asarray(design_matrix(waves(MONTHS, CONFIG["waves"]))).tolist(),
        fits=fits,
        alone=alone,
        lines=lines,
        kept=draws[CONFIG["waves"]][: CONFIG["kept"]].tolist(),
        yearly=dict(
            maxima=yearly.tolist(),
            shape=three(v[:, -1]),
            level=three(gev_return_level(PERIOD, v[:, 0], np.exp(v[:, 1]), v[:, 2])),
            curve=[
                three(gev_return_level(t, v[:, 0], np.exp(v[:, 1]), v[:, 2]))
                for t in periods
            ],
        ),
        periods=periods.tolist(),
        curve=[three(level_of_year(t, chosen)) for t in periods],
        levels=levels.tolist(),
        share=share,
        next_to=float(np.mean(next_to)),
    )
    (HERE / "fits/harmonics.json").write_text(json.dumps(out, indent=1))
    for k in ("months", "design", "kept", "periods", "curve", "levels", "share"):
        out.pop(k)
    out["yearly"].pop("maxima"), out["yearly"].pop("curve")
    print(json.dumps(out))
