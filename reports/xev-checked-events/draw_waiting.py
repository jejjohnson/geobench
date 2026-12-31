"""The figures of tutorial 18.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:draw_waiting
"""

import json

import numpy as np
from season import CONFIG as SEASON
from waiting import CONFIG as RULES, EDGES, HERE, rate_of

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


FITTED = read_settings(HERE / "fit_waiting.py")
REPORTS = HERE.parent
BENCH = "valencia-next-storm"
FIGURES = {
    "wait": "The mean wait from every date",
    "law": "The whole law of the wait",
    "record": "The waits of 88 years",
    "rarer": "Storms that are rarer or more common",
}


if __name__ == "__main__":
    if SEASON["inside"] != 0.9:
        raise ValueError("the figures, and the page, are written for a 90 % range")
    fit = json.loads((HERE / "fits/waiting.json").read_text())
    places = EDGES[: -1 : FITTED["every"]] * 365
    data = dict(
        heavy=SEASON["heavy"],
        usual=round(fit["usual"], 1),
        # storms a year at the middle of each day
        rate=rounded(
            rate_of(fit["beta"]).reshape(365, RULES["grid"] // 365).mean(1), 4
        ),
        days=rounded(places, 2),
        wait=rounded(fit["wait"], 1),
        band=rounded(np.array(fit["band"])[1:], 1),
        real=rounded(fit["real"], 1),
        # where the mean wait of nine in ten made records is, round the wait of their own fit
        off=rounded(fit["off"], 1),
        storms={k: v["storms"] for k, v in fit["rarer"].items()},
        years=SEASON["years"][1] - SEASON["years"][0] + 1,
    )
    print(
        write_page(
            HERE,
            "waiting",
            "xev_waiting.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "waiting.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
