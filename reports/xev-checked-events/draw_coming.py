"""The figures of tutorial 18.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-checked-events/dvc.yaml:draw_coming
"""

import json

import numpy as np
from coming import CONFIG as RULES, HERE, believed, hurricanes, share, totals

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FITTED = read_settings(HERE / "fit_coming.py")
REPORTS = HERE.parent
BENCH = "atlantic-hurricanes-to-come"
FIGURES = {
    "calendar": "Sixty seasons of hurricanes",
    "rest": "How many are still to come",
    "next": "The wait for the next one",
    "soon": "What was said, and what came",
    "decades": "Ten seasons ahead",
}


def on_grid(belief, many, seed):
    """Some draws of L and k, to add up in the browser."""
    rng = np.random.default_rng(seed)
    i = rng.choice(len(belief.weight), many, p=belief.weight)
    return rounded(belief.level[i], 3), rounded(np.log(belief.alike[i]), 3)


if __name__ == "__main__":
    if RULES["inside"] != 0.9:
        raise ValueError("the figures, and the page, are written for a 90 % range")
    fit = json.loads((HERE / "fits/coming.json").read_text())
    table = hurricanes()
    level, alike = on_grid(believed(totals(table)), CONFIG["draws"], CONFIG["seed"])
    data = dict(
        seasons=RULES["seasons"],
        storms=[
            [int(s), round(d, 1), n, int(w)]
            for s, d, n, w in zip(
                table.season, table.day, table.name.fillna(""), table.wind, strict=True
            )
        ],
        share=rounded(share(table.day.to_numpy(), np.arange(366)), 4),
        level=level,
        alike=alike,
        wait={
            date: dict(
                left=rounded(w["left"], 4),
                days=w["days"],
                mean=round(w["mean"], 1),
                none=round(w["none_left"], 3),
                came=rounded(np.sort(fit["waits_that_came"][date]), 1),
            )
            for date, w in fit["wait"].items()
        },
        soon={
            ahead: {
                k: [[g[0], *rounded(g[1:], 3)] for g in s[k]["groups"]]
                for k in ("season", "constant")
            }
            for ahead, s in fit["soon"].items()
        },
        decade=FITTED["decade"],
        decades=[
            [
                d["start"],
                d["came"],
                *(rounded(d[k], 0) for k in ("known", "seasons", "recent")),
            ]
            for d in fit["decades"]
        ],
    )
    print(
        write_page(
            HERE,
            "coming",
            "xev_next_event.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "coming.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
