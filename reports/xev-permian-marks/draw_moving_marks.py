"""The figures of tutorial 19.2, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-permian-marks/dvc.yaml:draw_moving_marks
"""

import json

import numpy as np
import pandas as pd
from plumes import HERE, windy_flights

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


FITTED = read_settings(HERE / "fit_moving_marks.py")
REPORTS = HERE.parent
BENCH = "permian-plumes-and-wind"
FIGURES = {
    "wind": "The median of each flight, by date or by wind",
    "paces": "How often plumes of a size come",
    "through": "One law of leaks, seen through the wind",
    "season": "A trend through 2019",
}


if __name__ == "__main__":
    if FITTED["above"] != (150, 500, 1000):
        raise ValueError("the text of the figure `paces` names these sizes")
    fit = json.loads((HERE / "fits/moving_marks.json").read_text())
    season = json.loads((HERE / "fits/season.json").read_text())
    plumes, _ = windy_flights()
    when = pd.to_datetime(fit["when"])
    pace = fit["pace"]
    seen = {k: v[1] for k, v in fit["seen"].items() if k.startswith(("mu", "log"))}
    data = dict(
        flights=[
            dict(
                date=f"{d.day} {d.month_name()[:3]}",
                day=(d - when[0]).days,
                wind=round(w, 2),
                median=round(m),
                plumes=n,
                hours=round(h, 2),
                small=round(small, 2),
                middle=round(a - b, 2),
                large=round(b, 2),
            )
            for d, w, m, n, h, small, a, b in zip(
                when,
                fit["wind"],
                fit["median"],
                fit["counts"],
                fit["hours"],
                fit["small"],
                pace["150"]["pace"],
                pace["500"]["pace"],
                strict=True,
            )
        ],
        line=[
            fit["fits"]["wind"]["level"][1],
            fit["fits"]["wind"]["slope"][0][1],
            float(np.log(fit["middle_wind"])),
        ],
        halves=FITTED["halves"],
        seen=dict(
            mu=seen["mu"],
            sd=float(np.exp(seen["log_sd"])),
            half=seen["log_half"],
            blur=float(np.exp(seen["log_blur"])),
        ),
        plumes=rounded(np.log(plumes[["wind", "rate"]].to_numpy()), 2),
        season=dict(
            alone=season["alone"],
            aircraft=season["aircraft"],
            lines=season["lines"],
            flights=[
                [round(30 * m, 1), round(v, 2), n, g]
                for m, v, n, g in zip(
                    season["when"],
                    season["level"],
                    season["plumes"],
                    season["gao"],
                    strict=True,
                )
            ],
        ),
    )
    print(
        write_page(
            HERE,
            "moving_marks",
            "xev_moving_marks.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "moving_marks.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
