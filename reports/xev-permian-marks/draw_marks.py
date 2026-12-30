"""The figures of tutorial 19.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-permian-marks/dvc.yaml:draw_marks
"""

import json

import numpy as np
from fit_marks import CONFIG as FITTED, LAWS
from plumes import HERE, flights_of

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page


REPORTS = HERE.parent
BENCH = "permian-plume-sizes"
FIGURES = {
    "record": "Every plume, and the few that carry the sum",
    "few": "The mean of a few plumes",
    "laws": "Four laws for the sizes",
    "sums": "The sum of a flight",
    "flights": "The mean size of each flight",
}


if __name__ == "__main__":
    if FITTED["above"] != (3000, 5000, 10000):
        raise ValueError("the text of the figure `laws` names these sizes")
    fit = json.loads((HERE / "fits/marks.json").read_text())
    plumes, strips = flights_of("2019")
    began = strips.groupby("flight_id").agg(
        day=("began", "first"), who=("aircraft", "first")
    )
    counts = np.bincount(plumes.flight_id)
    names = {"ang": "AVIRIS-NG", "GAO": "GAO"}
    grid = np.logspace(1.3, 4.4, 120)
    data = dict(
        hours=round(fit["hours"], 1),
        hour=rounded(plumes.hour, 2),
        rate=rounded(plumes.rate, 0),
        laws={
            k: [
                [round(float(np.log10(x)), 3), float(f"{y:.3g}")]
                for x, y in zip(
                    grid,
                    fit["plumes"] * law.sf(grid, *fit["laws"][k]["fit"]),
                    strict=True,
                )
            ]
            for k, law in LAWS.items()
        },
        above={k: fit["laws"][k]["above"] for k in LAWS},
        found=fit["found"],
        flights=[
            dict(
                day=f"{d.day_name()[:3]} {d.day} {d.month_name()[:3]}",
                who=names[w],
                plumes=int(n),
                mean=round(m),
                chance=[round(lo), round(hi)],
            )
            for d, w, n, m, lo, hi in zip(
                began.day,
                began.who,
                counts,
                fit["flight_mean"],
                *fit["flight_chance"],
                strict=True,
            )
        ],
        real=rounded(fit["real"], 0),
        expected={k: rounded(v, 0) for k, v in fit["expected"].items()},
        inside=fit["inside"],
    )
    print(
        write_page(
            HERE,
            "marks",
            "xev_marks.md",
            REPORTS.parent / "docs/apps/browser/data" / BENCH,
            FIGURES,
            data,
            drawing=[HERE / "marks.js"],
            borrowed={
                REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
                REPORTS / "gp-red-tide/zoo.js": ("quiet",),
            },
        )
    )
