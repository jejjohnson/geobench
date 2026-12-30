"""Tutorial 7.3: the Pacific and the slow Atlantic as drivers of the extremes of Iberia, a search over seasons and lags with its price, and made-up slow series. Writes `fits/far.json` and `fits/far.npz`."""

import json

import jax
import numpy as np
import pandas as pd
from laws import ENDS, HERE, foreseen, posterior, posteriors, three
from maps import by_month, cell_of, heat, hottest, warming
from rain import daily, wettest
from scores import hidden_years
from scipy.stats import rankdata, t as student

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIRST, LAST = CONFIG["years"]
YEARS = np.arange(FIRST, LAST + 1)
MANY = len(YEARS)
LAGS = np.arange(CONFIG["lags"] + 1)
FOLDS = CONFIG["folds"]
KEY = jax.random.PRNGKey(CONFIG["seed"])


def pacific():
    """Niño 3.4 of each month, °C from what is usual in that month."""
    water = by_month("indices").nina34
    first, last = CONFIG["usual"]
    usual = water.loc[str(first) : str(last)]
    usual = usual.groupby(usual.index.month).mean()
    return water - usual.loc[water.index.month].to_numpy()


def lagged(index, end, lags=LAGS):
    """The mean of an index over the months up to `end` of each year, and up to so many months before: (year, lag). NaN before the record begins."""
    smooth = index.rolling(CONFIG["mean"]).mean()
    months = [pd.Period(year=int(y), month=end, freq="M") for y in YEARS]
    return np.array(
        [[smooth.get(m - int(lag), np.nan) for lag in lags] for m in months]
    )


def standard_ranks(values):
    """Ranks along the years, with mean 0 and spread 1."""
    r = rankdata(values, axis=0)
    return (r - r.mean(0)) / r.std(0)


def without(tops, driver):
    """What is left of each column after a straight line in the driver."""
    line = np.c_[np.ones(len(driver)), driver]
    return tops - line @ np.linalg.lstsq(line, tops, rcond=None)[0]


def search(tops, index):
    """How much the map follows the index at each lag, against years in random order.

    The number for a season and a lag is the mean over the cells of the squared rank correlation.
    """
    drivers = {k: lagged(index, m[-1]) for k, m in CONFIG["seasons"].items()}
    whole = np.isfinite(np.concatenate([*drivers.values()], 1)).all(1)
    n, rng = int(whole.sum()), np.random.default_rng(CONFIG["seed"])
    x = {k: standard_ranks(d[whole]) for k, d in drivers.items()}
    y = {k: standard_ranks(tops[k][whole]) for k in drivers}
    follows = lambda order: np.array(
        [((x[k].T @ y[k][order] / n) ** 2).mean(1) for k in drivers]
    )
    found = follows(np.arange(n))
    chance = np.array([follows(rng.permutation(n)) for _ in range(CONFIG["shuffles"])])
    high = ENDS[2]
    single = np.quantile(chance, high, axis=0)
    out = dict(
        years=n,
        any_lag=((chance > single).any(2)).mean(0).tolist(),
        any=float((chance > single).any((1, 2)).mean()),
        all_line=float(np.quantile(chance.max((1, 2)), high)),
        seasons={},
    )
    for i, k in enumerate(drivers):
        best = int(found[i].argmax())
        top = found[i, best]
        out["seasons"][k] = dict(
            found=found[i].tolist(),
            line=single[i].tolist(),
            lag_line=float(np.quantile(chance[:, i].max(1), high)),
            best=best,
            p_one=float((chance[:, i, best] >= top).mean()),
            p_lags=float((chance[:, i].max(1) >= top).mean()),
            p_all=float((chance.max((1, 2)) >= top).mean()),
        )
    return out


def made_up(like, rng):
    """Series with the waves of `like`, each wave starting at a random time: as slow as it, and with no meaning."""
    waves = np.abs(np.fft.rfft(like - like.mean()))
    turn = np.exp(2j * np.pi * rng.random((CONFIG["made"]["series"], len(waves))))
    series = np.fft.irfft(waves * turn, len(like))
    return series / series.std(1, keepdims=True)


def rain_of_autumn(y, index):
    """Seville: the effect of the Pacific at each lag, what hidden autumns say, and the halves of the record."""
    prior, end = CONFIG["rain"], CONFIG["seasons"]["autumn"][-1]
    x = lagged(index, end)
    still = hidden_years(KEY, y, np.zeros((1, MANY, 0)), FOLDS, prior=prior)[0]
    gain = hidden_years(KEY, y, x.T[:, :, None], FOLDS, prior=prior) - still
    effect = [three(posterior(KEY, y, x[:, [j]], prior=prior)[0][:, 1]) for j in LAGS]
    chosen = x[:, [CONFIG["lag"]]]
    late = (CONFIG["halves"] <= YEARS).astype(float)
    v, _ = posterior(KEY, y, chosen, prior=prior)
    first, _ = posterior(KEY, y, chosen, 1 - late, prior=prior)
    second, _ = posterior(KEY, y, chosen, late, prior=prior)
    none, _ = posterior(KEY, y, chosen[:, :0], 1 - late, prior=prior)
    # fitted on the first half, asked about the second
    ahead = foreseen(first, y, chosen) - foreseen(none, y, chosen[:, :0])
    return dict(
        index=x[:, CONFIG["lag"]].tolist(),
        same=x[:, 0].tolist(),
        effect=effect,
        gain=gain.tolist(),
        halves=dict(first=three(first[:, 1]), second=three(second[:, 1])),
        weaker=float(
            (np.asarray(second[:, 1])[:, None] < np.asarray(first[:, 1])).mean()
        ),
        ahead=float(ahead[late > 0].sum()),
        kept=np.asarray(v)[: CONFIG["kept"]].tolist(),
    )


def slow_atlantic(y):
    """Madrid: the hottest day with the slow Atlantic, the globe, or both, and with made-up series that are as slow as the Atlantic."""
    prior, asked = CONFIG["heat"], CONFIG["made"]
    water = by_month("indices").amo
    water = water.groupby(water.index.year).mean().loc[FIRST:LAST].to_numpy()
    globe = warming()[-MANY:]
    globe = globe - globe.mean()
    sets = dict(
        still=np.zeros((MANY, 0)),
        atlantic=water[:, None],
        globe=globe[:, None],
        both=np.c_[water, globe],
    )
    fits = {}
    for name, x in sets.items():
        v = np.asarray(posterior(KEY, y, x, prior=prior)[0])
        fits[name] = dict(
            effects=[three(v[:, 1 + j]) for j in range(x.shape[1])],
            hidden=float(hidden_years(KEY, y, x[None], FOLDS, prior=prior)[0]),
            middle=np.median(v, 0).tolist(),
        )
    rng = np.random.default_rng(CONFIG["seed"])
    slow = made_up(water, rng)
    fast = rng.standard_normal(slow.shape)
    fast = (fast - fast.mean(1, keepdims=True)) / fast.std(1, keepdims=True)
    r = lambda s: s @ (y - y.mean()) / y.std() / MANY
    # the correlation that pure noise passes in 5 % of the cases, by the formula for independent years
    quantile = student.isf(0.025, MANY - 2)
    line = quantile / np.sqrt(MANY - 2 + quantile**2)
    score = lambda x: hidden_years(KEY, y, x, FOLDS, prior=prior, many=asked["draws"])
    alone = fits["still"]["hidden"]
    beside = np.stack([np.c_[s, globe] for s in slow])
    gains = dict(
        slow=score(slow[:, :, None]) - alone,
        fast=score(fast[:, :, None]) - alone,
        beside=score(beside) - fits["globe"]["hidden"],
    )
    return dict(
        water=water.tolist(),
        globe=globe.tolist(),
        together=float(np.corrcoef(water, globe)[0, 1]),
        fits=fits,
        line=float(line),
        passes=dict(
            slow=float((abs(r(slow)) > line).mean()),
            fast=float((abs(r(fast)) > line).mean()),
        ),
        gains={k: g.tolist() for k, g in gains.items()},
        convincing={k: float((g > asked["clear"]).mean()) for k, g in gains.items()},
        better={k: float((g > 0).mean()) for k, g in gains.items()},
        series=slow.tolist(),
        slopes=[float(np.polyfit(s, y, 1)[0]) for s in slow],
    )


def every_place(tops, x):
    """The effect of the Pacific in every cell, from the whole record and from its halves."""
    y, many = (tops / tops.mean(0)).T, tops.shape[1]
    late = (CONFIG["halves"] <= YEARS).astype(float)
    out, least = {}, np.inf
    for name, w in (("whole", np.ones(MANY)), ("first", 1 - late), ("second", late)):
        v, worth = posteriors(
            jax.random.split(KEY, many),
            y,
            np.broadcast_to(x[:, None], (many, MANY, 1)),
            np.tile(w, (many, 1)),
            prior=CONFIG["rain"],
            many=CONFIG["map_draws"],
        )
        out[name] = np.quantile(v[:, :, 1], ENDS, axis=1).T
        least = min(least, float(worth.min()))
    if least < CONFIG["least"]:
        raise RuntimeError(f"the draws of a cell are worth too few: {least}")
    return out, least


if __name__ == "__main__":
    index = pacific()
    rain, when = daily()
    tops = {
        k: wettest(rain, when, m, YEARS)
        for k, m in CONFIG["seasons"].items()
        if k != "heat"
    }
    days, dates = heat()
    hot = hottest(days, dates)[-MANY:]
    tops["heat"] = without(hot, warming()[-MANY:])
    here = tops["autumn"][:, cell_of(CONFIG["place"])]
    autumn = rain_of_autumn(here / here.mean(), index)
    madrid = hot[:, cell_of(CONFIG["hot"])]
    cube, least = every_place(tops["autumn"], np.array(autumn["index"]))
    summer, fall = np.array(autumn["index"]), np.array(autumn["same"])
    out = dict(
        years=[FIRST, LAST],
        unit=float(here.mean()),
        rain=here.tolist(),
        heat=madrid.tolist(),
        autumn=autumn,
        persists=float(np.corrcoef(summer, fall)[0, 1]),
        search=search(tops, index),
        atlantic=slow_atlantic(madrid),
        map=dict(
            worth=least,
            **{
                k: dict(
                    effect=np.quantile(e[:, 0], ENDS).tolist(),
                    wetter=float((e[:, 1] > 0).mean()),
                    drier=float((e[:, 2] < 0).mean()),
                )
                for k, e in cube.items()
            },
        ),
    )
    (HERE / "fits/far.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(HERE / "fits/far.npz", **cube)
    for k in ("index", "same", "kept"):
        out["autumn"].pop(k)
    for k in ("water", "globe", "series", "gains", "slopes"):
        out["atlantic"].pop(k)
    out.pop("rain"), out.pop("heat")
    print(json.dumps(out))
