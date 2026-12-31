"""Tutorial 7.6: does a warm sea off Valencia make the heaviest rain of the next month heavier? One gauge, and 22 gauges along the coast. Writes `fits/local_sea.json`."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from fit_harmonics import days, level_of_year
from laws import HERE, at_least, factor, foreseen, posterior, posteriors, three
from maps import warming

from geobench.tutorials.globe import local_map
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
PRIOR, FOLDS, LOW = CONFIG["prior"], CONFIG["folds"], CONFIG["low"]
FIRST, LAST = CONFIG["years"]
KEY = jax.random.PRNGKey(CONFIG["seed"])
TERMS = at_least(LOW)
HOW = dict(prior=PRIOR, law=factor, terms=TERMS)


def checked(v, worth):
    """The draws, if they are worth enough independent ones."""
    if not (np.asarray(worth) >= CONFIG["least"]).all():
        raise RuntimeError(f"the draws of a fit are worth too few: {np.min(worth)}")
    return np.asarray(v)


def unusual(series, usual, of):
    """A series less what is usual at the same time of the year."""
    kept = series.loc[str(usual[0]) : str(usual[1])]
    mean = kept.groupby(of(kept.index)).mean()
    return series - mean.reindex(of(series.index)).to_numpy()


def days_with_a_low():
    """The days of each month with a low within reach of the coast, in steps of six hours."""
    lows, asked = (
        pd.read_csv(
            HERE.parent / "xev-valencia-rain-drivers/data/lows.csv",
            parse_dates=["time"],
        ),
        CONFIG["lows"],
    )
    away = np.linalg.norm(local_map(lows.lat, lows.lon, asked["centre"]), axis=-1)
    near = lows[away < asked["reach"]].time
    return near.groupby(near.dt.to_period("M")).nunique() / 4


def record():
    """Every gauge and autumn month: the wettest day over the mean of its month at that gauge, and the drivers."""
    table = pd.read_csv(HERE / "sea/gauges.csv", dtype={"station_id": str})
    table["mean"] = table.groupby(["station_id", "month"]).top.transform("mean")
    table["y"] = table.top / table["mean"]
    month = pd.PeriodIndex.from_fields(year=table.year, month=table.month, freq="M")
    water = pd.read_csv(HERE / "sea/water.csv", index_col="month").sst
    water.index = pd.PeriodIndex(water.index, freq="M")
    sea = unusual(water, CONFIG["usual"], lambda t: t.month)
    globe = warming()
    table["raw"] = water.loc[month - 1].to_numpy()
    table["sea"] = sea.loc[month - 1].to_numpy()
    table["calendar"] = table.raw - table.sea
    table["same"] = sea.loc[month].to_numpy()
    table["globe"] = (globe - globe.mean())[table.year - FIRST]
    table["low"] = days_with_a_low().reindex(month, fill_value=0.0).to_numpy()
    return table, sea


def pushes(table, y, x):
    """How far each year pushes the effect of the first column, and the variance of the effect if all values were independent."""
    v = jnp.median(posterior(KEY, y, x, **HOW)[0], 0)
    logs = lambda u: TERMS(u, jnp.asarray(y), jnp.asarray(x), factor)
    year = jnp.asarray((table.year - FIRST).to_numpy())
    slopes = jax.ops.segment_sum(jax.jacfwd(logs)(v), year, LAST - FIRST + 1)
    inverse = jnp.linalg.inv(-jax.hessian(lambda u: logs(u).sum())(v))
    return np.asarray((slopes - slopes.mean(0)) @ inverse[1]), float(inverse[1, 1])


def votes(table, y, x):
    """How much one value counts, since one storm wets many gauges: the variance of the effect if all values were independent, over the variance that the years show (Chandler and Bate, 2007)."""
    push, alone = pushes(table, y, x)
    return min(1.0, alone / float((push**2).sum()))


def study(table, columns, y=None, vote=None):
    """The effects of the columns, % for one unit, and the draws behind them."""
    x, y = table[columns].to_numpy(float), table.y.to_numpy() if y is None else y
    middle = x.mean(0)
    vote = votes(table, y, x - middle) if vote is None else vote
    v = checked(*posterior(KEY, y, x - middle, np.full(len(y), vote), **HOW))
    effects = {c: three(100 * np.expm1(v[:, 1 + j])) for j, c in enumerate(columns)}
    return dict(
        months=len(y),
        vote=vote,
        effects=effects,
        shape=three(v[:, -1]),
        above=float((v[:, 1] > 0).mean()),
    ), v


def hidden(table, columns, vote):
    """The log-score of every value, from a fit that didn't see its year, each counted `vote` times."""
    y, x = table.y.to_numpy(), table[columns].to_numpy(float).reshape(len(table), -1)
    x, part = x - x.mean(0), (table.year.to_numpy() - FIRST) % FOLDS
    seen = np.stack([part != f for f in range(FOLDS)])
    v, worth = posteriors(
        jax.random.split(KEY, FOLDS),
        np.tile(y, (FOLDS, 1)),
        np.tile(x, (FOLDS, 1, 1)),
        vote * seen,
        **HOW,
    )
    fits = np.stack([foreseen(u, y, x, factor, TERMS) for u in checked(v, worth)])
    return vote * fits[part, np.arange(len(y))]


def gain(table, columns, against, vote):
    """What hidden years gain by the columns, and the standard error from the scatter of the years."""
    more = hidden(table, columns, vote) - hidden(table, against, vote)
    yearly = pd.Series(more).groupby(table.year.to_numpy()).sum()
    return [float(yearly.sum()), float(yearly.std() * np.sqrt(len(yearly)))]


def shuffled(table, vote, found):
    """The effect if every year gets the sea of another year, for the month before and the same month: how often is the larger one as large as ours?"""
    rng, years = np.random.default_rng(CONFIG["seed"]), np.arange(FIRST, LAST + 1)
    of = {
        c: table.pivot_table(index="year", columns="month", values=c)
        .loc[years]
        .to_numpy()
        for c in ("sea", "same")
    }
    row, column = (
        table.year.to_numpy() - FIRST,
        table.month.to_numpy() - CONFIG["autumn"][0],
    )
    many, y = CONFIG["shuffles"], table.y.to_numpy()
    orders = [rng.permutation(len(years)) for _ in range(many)]
    out = []
    for c in of.values():
        x = np.stack([c[o][row, column] for o in orders])[:, :, None]
        v, _ = posteriors(
            jax.random.split(KEY, many),
            np.tile(y, (many, 1)),
            x,
            np.full((many, len(y)), vote),
            many=CONFIG["shuffle_draws"],
            **HOW,
        )
        out.append(100 * np.expm1(np.median(np.asarray(v)[:, :, 1], 1)))
    return dict(
        effects=out[0].tolist(),
        one=float((out[0] >= found).mean()),
        two=float((np.maximum(*out) >= found).mean()),
    )


def twice(city, others, v_city, v_others):
    """What not to do: the word of the other gauges times that of Valencia, as if they had different storms. The effect with its range, how much the errors of the two have in common, and the spread that is claimed and the real one, on the logarithm."""
    one, two = (
        pushes(t, t.y.to_numpy(), t[["sea"]].to_numpy() - t.sea.mean())[0]
        for t in (city, others)
    )
    common = float(one @ two / np.sqrt((one @ one) * (two @ two)))
    (m1, s1), (m2, s2) = ((v[:, 1].mean(), v[:, 1].std()) for v in (v_city, v_others))
    share = s2**2 / (s1**2 + s2**2)  # of Valencia
    middle, claimed = share * m1 + (1 - share) * m2, s1 * s2 / np.hypot(s1, s2)
    a, b = share * s1, (1 - share) * s2
    draws = middle + claimed * np.random.default_rng(CONFIG["seed"]).normal(
        size=len(v_city)
    )
    return dict(
        effect=three(100 * np.expm1(draws)),
        common=common,
        others=float(s2),
        claimed=float(claimed),
        real=float(np.sqrt(a**2 + b**2 + 2 * common * a * b)),
    )


def level_of_autumn(v, means, sea):
    """The height that the wettest day of an autumn passes once in so many years, if the sea is `sea` °C from the usual in all three months: mm, for each draw."""
    by = np.exp(v[:, 1:2] * sea) * means
    return level_of_year(
        CONFIG["period"], (v[:, :1] * by, np.exp(v[:, 2:3]) * by, v[:, 3:])
    )


def before_the_storm(table):
    """The sea on the days round the wettest day of each autumn in Valencia since 1982, day by day, and what the calendar does to it."""
    asked, cells = (
        CONFIG["daily"],
        np.load(HERE.parent / "xev-seven-cases/data/sea.npz"),
    )
    south, north, west, east = asked["box"]
    lat, lon = cells["latitude"], cells["longitude"]
    box = (lat > south) & (lat < north) & (lon > west) & (lon < east)
    weight = np.cos(np.radians(lat[box]))
    sst = pd.Series(
        cells["sst"][:, box] @ weight / weight.sum() / 100,
        pd.DatetimeIndex(cells["day"]),
    )
    usual = sst.loc[str(asked["usual"][0]) : str(asked["usual"][1])]
    usual = usual.groupby(usual.index.dayofyear).mean()
    usual = usual.rolling(asked["smooth"], center=True, min_periods=1).mean()
    odd = sst - usual.reindex(sst.index.dayofyear).to_numpy()
    rain = days()
    rain = rain[rain.index.month.isin(CONFIG["autumn"])]
    top = rain.groupby(rain.index.year).idxmax().loc[sst.index.year.min() : LAST]
    mean = lambda s, t: float(
        s.loc[t - pd.Timedelta(days=asked["before"]) : t - pd.Timedelta(days=1)].mean()
    )
    raw, off = (np.array([mean(s, t) for t in top]) for s in (sst, odd))
    date = top.dt.dayofyear.to_numpy()
    rank = lambda a, b: float(pd.Series(a).corr(pd.Series(b), method="spearman"))
    steps = np.arange(-asked["round"], asked["round"] + 1)
    course = np.array(
        [odd.reindex(t + pd.to_timedelta(steps, "D")).to_numpy() for t in top]
    )
    a, b = asked["level"]
    course -= course[:, (steps >= a) & (steps <= b)].mean(1, keepdims=True)
    error = course.std(0, ddof=1) / np.sqrt(len(course))
    return dict(
        year=top.index.tolist(),
        date=date.tolist(),
        rain=rain.loc[top].tolist(),
        raw=raw.tolist(),
        odd=off.tolist(),
        calendar=[[int(d), float(usual[d])] for d in range(*asked["drawn"])],
        with_date=dict(raw=rank(raw, date), odd=rank(off, date)),
        with_rain=dict(
            raw=rank(raw, rain.loc[top].to_numpy()),
            odd=rank(off, rain.loc[top].to_numpy()),
        ),
        steps=steps.tolist(),
        course=course.mean(0).tolist(),
        error=error.tolist(),
        monthly=odd.resample("MS").mean(),
    )


if __name__ == "__main__":
    table, sea = record()
    city, others = (
        table[table.station_id == CONFIG["city"]],
        table[table.station_id != CONFIG["city"]],
    )
    storm = before_the_storm(table)
    monthly = storm.pop("monthly")
    monthly.index = monthly.index.to_period("M")
    autumn = monthly.index.month.isin(CONFIG["autumn"]) & (monthly.index.year <= LAST)
    storm["agrees"] = float(
        np.corrcoef(monthly[autumn], sea.loc[monthly.index[autumn]])[0, 1]
    )

    # one gauge
    alone, v_city = study(city, ["sea"], vote=1.0)
    alone["gain"] = gain(city, ["sea"], [], 1.0)
    one = dict(sea=alone, globe=study(city, ["sea", "globe"], vote=1.0)[0])

    # the coast
    fits, vote = {}, None
    for name, columns in dict(
        sea=["sea"],
        both=["sea", "globe"],
        globe=["globe"],
        same=["same"],
        months=["sea", "same"],
    ).items():
        fits[name], draws = study(table, columns)
        if name == "sea":
            v_coast, vote = draws, fits[name]["vote"]
    old = table[table.year <= CONFIG["lows"]["last"]]
    fits["lows"] = study(old, ["sea", "globe", "low"])[0]
    late = table.year >= CONFIG["halves"]
    fits["first"], fits["second"] = (
        study(table[~late], ["sea"])[0],
        study(table[late], ["sea"])[0],
    )
    for m in CONFIG["autumn"]:
        fits[f"month{m}"] = study(table[table.month == m], ["sea"])[0]
    fits["others"], v_others = study(others, ["sea"])
    # the trap: the sea as it is, and one level for all three months of a gauge
    flat = table.top / table.groupby("station_id").top.transform("mean")
    for name in ("raw", "calendar"):
        fits[name] = study(table, [name], y=flat.to_numpy())[0]
    against = {
        k: gain(table, c, a, vote)
        for k, c, a in (
            ("sea", ["sea"], []),
            ("globe", ["globe"], []),
            ("next", ["sea", "globe"], ["globe"]),
        )
    }
    chance = shuffled(table, vote, fits["sea"]["effects"]["sea"][0])

    # each gauge by itself
    ids = table.station_id.unique()
    longest = table.groupby("station_id").size().max()
    y, x, w = (
        np.ones((len(ids), longest)),
        np.zeros((len(ids), longest, 1)),
        np.zeros((len(ids), longest)),
    )
    for i, k in enumerate(ids):
        g = table[table.station_id == k]
        y[i, : len(g)], x[i, : len(g), 0], w[i, : len(g)] = g.y, g.sea, 1.0
    each = checked(*posteriors(jax.random.split(KEY, len(ids)), y, x, w, **HOW))
    gauges = [
        dict(
            name=str(g["name"].iloc[0]),
            at=[float(g.lat.iloc[0]), float(g.lon.iloc[0])],
            years=int(g.year.nunique()),
            effect=three(100 * np.expm1(each[i][:, 1])),
        )
        for i, g in ((i, table[table.station_id == k]) for i, k in enumerate(ids))
    ]

    # the sea of every autumn, for the made records of `fit_local_power.py`
    months = [
        [pd.Period(year=t, month=m - 1, freq="M") for m in CONFIG["autumn"]]
        for t in range(FIRST, LAST + 1)
    ]
    autumns = np.array([sea.loc[row].to_numpy() for row in months])

    # Valencia with the effect of the coast: its storms are in there already, so its own record gives the rest of the law
    v = v_city.copy()
    v[:, 1] = v_coast[: len(v), 1]
    means = city.groupby("month")["mean"].first().loc[list(CONFIG["autumn"])].to_numpy()
    axis = np.linspace(*CONFIG["sea"][:2], int(CONFIG["sea"][2]))
    levels = {
        k: [three(level_of_autumn(d, means, s)) for s in axis]
        for k, d in (("coast", v), ("alone", v_city))
    }
    change = lambda d: three(
        level_of_autumn(d, means, 1.0) / level_of_autumn(d, means, 0.0) * 100 - 100
    )
    out = dict(
        years=[FIRST, LAST],
        storm=storm,
        one=one,
        coast=fits,
        gain=against,
        chance=chance,
        gauges=gauges,
        autumns=autumns.tolist(),
        law=np.median(v_coast, 0).tolist(),
        twice=twice(city, others, v_city, v_others),
        together=dict(
            globe=float(
                table.drop_duplicates(["year", "month"])[["sea", "globe"]]
                .corr()
                .iloc[0, 1]
            ),
            same=float(
                table.drop_duplicates(["year", "month"])[["sea", "same"]]
                .corr()
                .iloc[0, 1]
            ),
            low=float(
                old.drop_duplicates(["year", "month"])[["sea", "low"]].corr().iloc[0, 1]
            ),
        ),
        city=dict(
            year=city.year.tolist(),
            month=city.month.tolist(),
            top=city.top.tolist(),
            sea=city.sea.tolist(),
            means=means.tolist(),
            effect=three(100 * np.expm1(v[:, 1])),
            shape=three(v[:, -1]),
            axis=axis.tolist(),
            levels=levels,
            change=change(v),
            alone=np.median(v_city, 0).tolist(),
            shared=np.median(v, 0).tolist(),
        ),
        lines=dict(
            coast=v_coast[: CONFIG["kept"], 1].tolist(),
            alone=v_city[: CONFIG["kept"], 1].tolist(),
        ),
        spread=float(autumns.std()),
    )
    (HERE / "fits/local_sea.json").write_text(json.dumps(out, indent=1))
    print(
        json.dumps({k: out[k] for k in ("one", "coast", "gain", "together", "spread")})
    )
