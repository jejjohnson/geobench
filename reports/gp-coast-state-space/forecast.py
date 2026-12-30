"""Six years that the fit has not seen: forecasts from every evening, and one gauge hidden at a time.

pixi run python reports/gp-coast-state-space/forecast.py
"""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import model
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


LEAD = CONFIG["lead"]
NORTH = slice(*CONFIG["north"])  # the six northern gauges, Arena Cove to Neah Bay
BLOCK = CONFIG[
    "block"
]  # days that are drawn together for the error bar of a difference
WARM_UP = CONFIG["warm_up"]  # the filter starts here when a gauge is hidden


def forecasts(way, y, days, settings):
    """What one of the models says, and its error bars: twice (lead, days, gauges)."""
    if way == "scaled":
        unit = np.array(settings[way]["unit"])
        sea = model.coast(settings[way]["settings"])
        return tuple(
            unit * part
            for part in model.ahead(sea, model.filter(sea, y / unit), days, LEAD)
        )
    if way != "alone":
        sea = model.coast(settings[way]["settings"])
        return model.ahead(sea, model.filter(sea, y), days, LEAD)
    return model.one_by_one(
        settings, y, lambda sea, run, _: model.ahead(sea, run, days, LEAD), axis=2
    )


def today(y, days):
    """The last reading of each gauge stays."""
    return np.repeat(pd.DataFrame(y).ffill().to_numpy()[days][None], LEAD, axis=0)


def rmse(error):
    return float(np.sqrt(np.nanmean(error**2)))


def difference(a, b, rng):
    """The 95 % range of RMSE(a) - RMSE(b), with blocks of days drawn again; both are (days, gauges)."""
    parts = [
        (np.array([np.nansum(e[i : i + BLOCK] ** 2) for i in range(0, len(e), BLOCK)]))
        for e in (a, b)
    ]
    counts = np.array(
        [np.isfinite(a[i : i + BLOCK]).sum() for i in range(0, len(a), BLOCK)]
    )
    pick = rng.integers(len(counts), size=(4000, len(counts)))
    gaps = [np.sqrt(p[pick].sum(axis=1) / counts[pick].sum(axis=1)) for p in parts]
    return np.percentile(gaps[0] - gaps[1], [2.5, 97.5]).round(3).tolist()


def hidden(job):
    """The six years of one gauge from the other eleven: the reading that the map expects, and its error bar."""
    way, g, settings = job
    table = model.anomalies().loc[WARM_UP:]
    y = table.to_numpy().copy()
    test = table.index > model.LAST_FIT_DAY
    truth = y[:, g].copy()
    y[:, g] = np.nan
    theta = settings[way]["settings"]
    sea = model.coast(theta)
    mean, bar = model.smooth(sea, model.filter(sea, y), y)
    place = sea.at[0, g]
    wide = np.sqrt(bar[test, place] ** 2 + theta["own_size"] ** 2 + theta["noise"] ** 2)
    error = truth[test] - mean[test, place]
    return dict(
        way=way,
        gauge=table.columns[g],
        rmse=rmse(error),
        inside=float(
            np.nanmean(np.abs(error[np.isfinite(error)]) < 2 * wide[np.isfinite(error)])
        ),
    )


def neighbours(g):
    """A straight line along the coast between the two neighbours, or the only neighbour at an end."""
    table = model.anomalies().loc[model.LAST_FIT_DAY :].iloc[1:]
    y, others = table.to_numpy(), [i for i in range(len(model.KM)) if i != g]
    guess = [
        np.interp(
            model.KM[g],
            model.KM[[i for i in others if np.isfinite(row[i])]],
            [row[i] for i in others if np.isfinite(row[i])],
        )
        for row in y
    ]
    return dict(
        way="line", gauge=table.columns[g], rmse=rmse(y[:, g] - guess), inside=np.nan
    )


def by_month(table, theta):
    """The squared surprise of a reading over its variance, for every month of the hidden years: 1 if the bars are right."""
    y, sea = table.to_numpy(), model.coast(theta)
    square, _, seen = model.surprises(sea, model.filter(sea, y), y).T
    out = square / seen
    test = table.index > model.LAST_FIT_DAY
    return [
        float(out[test & (table.index.month == month)].mean()) for month in range(1, 13)
    ]


if __name__ == "__main__":
    settings = json.loads((model.HERE / "fits/settings.json").read_text())
    table = model.anomalies()
    y = table.to_numpy()
    days = np.flatnonzero(
        (table.index >= model.LAST_FIT_DAY) & (np.arange(len(y)) < len(y) - LEAD)
    )
    came = np.stack([y[days + j] for j in range(1, LEAD + 1)])
    said = {
        way: forecasts(way, y, days, settings)
        for way in ("north", "stand", "alone", "scaled")
    }
    said["today"] = (today(y, days), np.full(came.shape, np.nan))
    error = {way: m - came for way, (m, _) in said.items()}
    rows = [
        dict(
            way=way, lead=j + 1, north=rmse(error[way][j][:, NORTH]), south=rmse(error[way][j][:, :6]),
            inside=float(np.nanmean(np.abs(error[way][j][:, NORTH])[np.isfinite(came[j][:, NORTH])] < 2 * bar[j][:, NORTH][np.isfinite(came[j][:, NORTH])])) if way != "today" else np.nan,
        )
        for way, (_, bar) in said.items() for j in range(LEAD)
    ]  # fmt: skip
    pd.DataFrame(rows).round(4).to_csv(model.HERE / "fits/forecast.csv", index=False)
    rng = np.random.default_rng(CONFIG["seed"])
    against = {
        f"{other}_{j}": difference(
            error["north"][j - 1][:, NORTH], error[other][j - 1][:, NORTH], rng
        )
        for other in ("stand", "alone")
        for j in (1, 3, 7)
    }
    by_gauge = {
        way: [rmse(e[2][:, g]) for g in range(e.shape[2])] for way, e in error.items()
    }
    zero = rmse(came[2][:, NORTH])
    (model.HERE / "fits/forecast.json").write_text(
        json.dumps(
            dict(
                difference=against,
                by_gauge_3_days=by_gauge,
                spread_north=zero,
                surprise_by_month=by_month(table, settings["north"]["settings"]),
            ),
            indent=1,
        )
        + "\n"
    )
    np.savez_compressed(
        model.HERE / "fits/forecasts.npz",
        days=days,
        came=came.astype(np.float32),
        **{
            f"{k}_{n}": v.astype(np.float32)
            for k, pair in said.items()
            if k not in ("today", "scaled")
            for n, v in zip(("said", "bar"), pair, strict=True)
        },
    )
    with ProcessPoolExecutor(4) as pool:
        rows = list(
            pool.map(
                hidden,
                [
                    (way, g, settings)
                    for way in ("north", "stand")
                    for g in range(len(model.KM))
                ],
            )
        )
    pd.DataFrame(rows + [neighbours(g) for g in range(len(model.KM))]).round(4).to_csv(
        model.HERE / "fits/hidden.csv", index=False
    )
    print(
        pd.read_csv(model.HERE / "fits/forecast.csv")
        .pivot(index="lead", columns="way", values="north")
        .round(2)
    )
    print(against, by_gauge, zero, sep="\n")
    print(
        pd.read_csv(model.HERE / "fits/hidden.csv")
        .pivot(index="gauge", columns="way", values="rmse")
        .round(2)
    )
