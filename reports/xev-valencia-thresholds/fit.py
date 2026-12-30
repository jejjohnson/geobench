"""What each line keeps of València's rain, and what the kept days say. Writes `fits/fit.json`."""

import json

import numpy as np
import xarray as xr
from pyrox_xtreme.extraction import (
    exceedance_counts,
    quantile_threshold,
    rolling_threshold,
    temporal_block_maxima,
    temporal_threshold,
)
from scipy.stats import binom, kendalltau
from thresholds import CONFIG as KEPT
from thresholds import (
    HERE,
    YEAR,
    level,
    lines,
    month_levels,
    on_grid,
    rain,
    rolling,
)

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
DAYS = rain()
X, YEARS = DAYS.values, DAYS.time.dt.year.values
MONTH = DAYS.time.dt.month.values


def day(i):
    """A day with its rain."""
    return [str(DAYS.time.values[i])[:10], float(X[i])]


def largest(where, many=3):
    """The wettest of some days."""
    found = np.flatnonzero(where)
    return [day(i) for i in found[np.argsort(-X[found])][:many]]


def kept(line, constant=None):
    """What a line keeps: how many days, when, how small and which large ones it leaves out."""
    line = np.broadcast_to(np.asarray(line, float), X.shape)
    above = X > line
    out = dict(
        many=int(above.sum()),
        smallest=float(X[above].min()),
        median=float(np.median(X[above])),
        small=int((X[above] < CONFIG["small"]).sum()),
        months=np.bincount(MONTH[above], minlength=13)[1:].tolist(),
        line=[float(np.nanmin(line)), float(np.nanmax(line))],
        without=int(np.isnan(line).sum()),
        missed=largest(~above & np.isfinite(X)),
        large=int((X > CONFIG["large"]).sum()),
        large_missed=int((~above & (X > CONFIG["large"])).sum()),
        next_day=int((above[1:] & above[:-1]).sum()),
    )
    if constant is not None:
        out["shared"] = int((above & constant).sum())
    return out


def by_year(u):
    """How many days of each year are above one line for all days."""
    return exceedance_counts(DAYS, u, "YS").values.astype(int)


def percentiles():
    """The same label on two heaps: every day, and the wet days."""
    wet = DAYS.where(DAYS >= KEPT["wet"])
    out = dict(days=int(np.isfinite(X).sum()), wet=int((X >= KEPT["wet"]).sum()))
    for share in CONFIG["shares"]:
        found = [quantile_threshold(d, share) for d in (DAYS, wet)]
        out[str(share)] = [[u, int((X > u).sum())] for u in found]
    # the wet days again, when every drop counts
    drops = DAYS.where(DAYS >= CONFIG["drop"])
    out["drops"] = [quantile_threshold(drops, KEPT["share"]), int(drops.count())]
    return out


def heights():
    """A line at each height: how many days, and how they lie in the years."""
    out = {}
    top = temporal_block_maxima(DAYS, "YS").values
    for u in [*CONFIG["constants"], quantile_threshold(DAYS, KEPT["share"])]:
        many = by_year(u)
        out[f"{u:g}"] = dict(
            many=int(many.sum()),
            none=int((many == 0).sum()),
            most=[int(np.unique(YEARS)[many.argmax()]), int(many.max())],
            not_the_top=int(many.sum() - (top > u).sum()),
        )
    return out


def windows():
    """Rolling lines: with each length, and as they come out when nothing is said about gaps."""
    constant = X > quantile_threshold(DAYS, KEPT["share"])
    short = CONFIG["short"]
    out = dict(
        short=kept(rolling(DAYS, short["share"], short["window"]), constant),
        lengths={
            str(w): kept(rolling(DAYS, KEPT["share"], w), constant)
            for w in CONFIG["windows"]
        },
        silent={},
    )
    for w in CONFIG["windows"][:-1]:
        no_line = rolling_threshold(DAYS, KEPT["share"], w).isnull().values
        late = YEARS >= CONFIG["gaps_from"]
        out["silent"][str(w)] = dict(
            share=float(no_line[late].mean()),
            before=float(no_line[~late].mean()),
            lost=int((no_line & (X > CONFIG["large"])).sum()),
        )
    return out


def each_month():
    """The level that a month passes once in ten years, by a line for all days and by one for each month, and how many years passed it."""
    years, out = np.unique(YEARS), {}
    top = temporal_block_maxima(DAYS, "MS").values.reshape(-1, 12)
    for name in ("constant", "monthly"):
        found = month_levels(X, LINES[name].values, MONTH, CELLS, CONFIG["each"])
        out[name] = dict(
            levels=found, passed=(top > np.array(found)[:, 0]).sum(0).tolist()
        )
    chance = binom.interval(KEPT["inside"], len(years), 1 / CONFIG["each"])
    return out | dict(
        expected=len(years) / CONFIG["each"],
        chance=[int(v) for v in chance],
        top=top.max(0).tolist(),
    )


if __name__ == "__main__":
    LINES, CELLS = lines(DAYS), on_grid()
    constant = X > LINES["constant"].values
    many = by_year(quantile_threshold(DAYS, KEPT["share"]))
    half = np.unique(YEARS) < CONFIG["halves"]
    # one line for each date alone: 88 days each
    dates = temporal_threshold(DAYS, KEPT["share"], "time.dayofyear")
    out = dict(
        percentiles=percentiles(),
        heights=heights(),
        missing=int(np.isnan(X).sum()),
        missing_from=int(YEARS[np.isnan(X)].min()),
        kept={k: kept(v.values, constant) for k, v in LINES.items()}
        | dict(dates=kept(dates.values, constant)),
        same_date=largest(DAYS.time.dt.strftime("%m-%d").values == CONFIG["date"]),
        windows=windows(),
        halves=[float(many[half].mean()), float(many[~half].mean())],
        trend=float(kendalltau(np.unique(YEARS), many).pvalue),
        by_month=[
            float(v)
            for v in (LINES["monthly"].values[MONTH == m][0] for m in range(1, 13))
        ],
        by_season={
            s: float(LINES["seasonal"].values[MONTH == m][0])
            for s, m in dict(winter=1, spring=4, summer=7, autumn=10).items()
        },
        by_date={
            k: [
                float(line.values[DAYS.time.dt.dayofyear.values == n][-1])
                for n in range(1, 367)
            ]
            for k, line in dict(dates=dates, smooth=LINES["smooth"]).items()
        },
        levels={},
        months=each_month(),
    )
    heights_too = {str(u): xr.full_like(DAYS, u) for u in CONFIG["constants"]}
    for name, line in (LINES | heights_too).items():
        found = level(X, line.values, CELLS, CONFIG["periods"])
        out["levels"][name] = dict(
            zip(map(str, CONFIG["periods"]), found[0], strict=True)
        ) | dict(scale=found[1][0], shape=found[1][1], many=found[2])
    (HERE / "fits/fit.json").write_text(json.dumps(out, indent=1))
