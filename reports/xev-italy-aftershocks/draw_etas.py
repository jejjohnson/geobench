"""The figures of tutorial 22.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-italy-aftershocks/dvc.yaml:draw_etas
"""

import json

import numpy as np
from etas import HERE, SMALLEST, WINDOW, all_quakes, to_km
from quakes import DAYS, START

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


REPORTS = HERE.parent
FORECAST = read_settings(HERE / "fit_forecast.py")
BENCH = "central-italy-etas"
FIGURES = {
    "quakes": "The quakes so far",
    "children": "The children of one quake",
    "ladder": "What each step gains on the hidden months",
    "family": "Who is whose child",
    "week": "The next seven days",
    "weeks": "Forty-three weeks ahead",
}
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "xev-central-italy/branching.js": ("rows",),
    REPORTS / "xev-permian-looks/shared.js": ("uniform",),
}


def window_and_quakes():
    """What the figures of both pages start from."""
    quakes = all_quakes()
    return dict(
        quakes=dict(
            t=np.round(quakes.time, 4).tolist(),
            x=np.round(quakes.place[:, 0], 1).tolist(),
            y=np.round(quakes.place[:, 1], 1).tolist(),
            m=np.round(quakes.size + SMALLEST, 1).tolist(),
        ),
        window=WINDOW.tolist(),
        towns={
            k: np.round(to_km(*v), 1).tolist() for k, v in FORECAST["towns"].items()
        },
        start=START.strftime("%Y-%m-%d"),
        days=DAYS,
    )


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/etas.json").read_text())
    ahead = json.loads((HERE / "fits/forecast.json").read_text())
    data = window_and_quakes() | dict(
        etas=fit["models"]["etas"]["numbers"],
        ladder={
            k: rounded([m["when"], m["where"]], 3) for k, m in fit["models"].items()
        },
        families=[
            q | dict(share=[round(100 * v) for v in q["share"]])
            for q in fit["families"]
        ],
        first=int(np.argmax([q["magnitude"] for q in fit["families"]])),
        moments=[
            {k: q[k] for k in ("day", "range", "strong", "strong_came", "came", "quakes", "sizes", "ran_away")}
            | dict(map=np.round(q["map"], 3).tolist())
            for q in ahead["moments"]
        ],
        weeks=[[q["day"], *q["range"], q["came"]] for q in ahead["weeks"]],
        inside=ahead["inside"],
        futures=FORECAST["futures"],
        most=read_settings(HERE / "etas.py")["most"],
    )
    print(
        write_page(
            HERE,
            "etas",
            "xev_etas.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "shared.js", HERE / "etas.js"],
            borrowed=BORROWED,
        )
    )
