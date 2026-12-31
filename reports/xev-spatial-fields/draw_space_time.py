"""The figures of tutorial 13.5, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-spatial-fields/dvc.yaml:draw_space_time
"""

import json

import numpy as np
import pandas as pd
from draw_space_covariates import short
from fields import HERE
from sheets import network
from show import show
from trend import FIRST, LAST, stations

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "record": "The hottest day of each summer",
    "summers": "A hot summer is a map",
    "trends": "How fast each place warms",
    "warmer": "The map at another climate",
    "ahead": "Summers that the fit hasn't seen",
}


def monthly(where):
    """The hottest day of each month from June to September: (station, summer, month)."""
    table = pd.read_csv(HERE / "data/heat_months.csv")
    table = table.pivot(index=["station_id", "year"], columns="month", values="top")
    every = pd.MultiIndex.from_product([where.index, range(FIRST, LAST + 1)])
    return table.reindex(every).to_numpy()


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/trend.json").read_text())
    tests = json.loads((HERE / "fits/trend_tests.json").read_text())
    maps = np.load(HERE / "fits/trend.npz")
    where, y = stations()
    seen, warm = np.isfinite(y), np.asarray(fit["warming"])
    told = tests["models"]
    ends = [r for k in ("apart", "map") for r in told[k]["summers"]] + [[v] * 3 for v in tests["truth"]]
    show(
        "space_time",
        "xev_space_time.md",
        "iberia-space-time",
        FIGURES,
        network()
        | dict(
            ask=CONFIG["ask"],
            start=CONFIG["start"],
            summer=CONFIG["summer"],
            over=CONFIG["over"],
            years=[FIRST, LAST],
            warming=rounded(warm, 3),
            middle=round(fit["middle"], 4),
            pace=round(fit["models"]["together"]["all"][0], 1),
            stations=dict(
                names=[short(n) for n in where.name],
                lat=rounded(where.lat, 3),
                lon=rounded(where.lon, 3),
                alone=[rounded(r, 2) for r in fit["alone"]],
                count=seen.sum(1).tolist(),
                # a line through a record passes its middle
                mean=rounded(np.nanmean(y, 1), 2),
                at=rounded([warm[s].mean() for s in seen], 3),
            ),
            months=pack(monthly(where), scale=10, missing=-999),
            pushes=pack(maps["pushes"].T, "i1", scale=25),
            summers=[rounded(r, 2) for r in fit["summers"]],
            slope=[rounded(r, 2) for r in maps["slope"]],
            level=rounded(maps["level"][:, 0], 2),
            ahead=dict(
                cut=tests["cut"],
                truth=rounded(tests["truth"], 2),
                range=[2 * int(np.min(ends) // 2), 2 * int(-(-np.max(ends) // 2))],
                models={k: [rounded(r, 2) for r in told[k]["summers"]] for k in ("apart", "map")},
            ),
        ),
    )
