"""The figures of the page on uneven noise, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-arctic-year/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/uneven.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/uneven.mjs`). The figure on a few readings is computed in the browser.
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)


HERE = Path(__file__).parent
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}
FIGURES = {
    "data": "25 years of days in Longyearbyen",
    "few": "How well do a few readings know the noise?",
    "ways": "Three ways to say how uncertain a day is",
    "alone": "Season or weather?",
    "strange": "Two days that were 11 °C too warm",
    "score": "Month by month, on other years",
}


def figure_data():
    one, rows = (
        json.loads((HERE / f"fits/{n}.json").read_text()) for n in ("one", "sweep")
    )
    z = np.load(HERE / "fits/one.npz")
    every = max(r["every"] for r in rows if r["way"] == "one")
    mean = lambda w, n, k: rounded(
        np.mean(
            [
                r[k]
                for r in rows
                if r["way"] == w and r["many"] == n and r["every"] == every
            ],
            0,
        ),
        4,
    )
    short = lambda q: {
        k: rounded(v, 2)
        for k, v in q.items()
        if k in ("mean", "error", "spread", "noise", "low", "high", "x", "y")
    }
    strange = []
    for q in one["strange"]:
        day = dt.date.fromisoformat(q["date"])
        name = f"{day.day} {day:%B %Y}"
        strange.append(
            q
            | dict(
                day=day.timetuple().tm_yday,
                short=name,
                long=f"{name}, {q['celsius']:.1f} °C".replace("-", "−"),
            )
        )
    return dict(
        grid=z["grid"].tolist(), f=rounded(z["f"], 2), s=rounded(z["s"], 2), x=z["x"].tolist(), y=rounded(z["y"], 1),
        all=dict(day=pack(z["all_day"], "i2"), celsius=pack(z["all_celsius"], "i2", scale=10)),
        fits={w: short(one[w]) for w in ("one", "window", "two")}, alone={e: short(q) | dict(length=q["p"]["length_f"]) for e, q in one["alone"].items()},
        strange=strange, score={w: {n: {k: mean(w, n, k) for k in ("months", "inside", "nats")} for n in (1, 3, 5)} for w in ("one", "window", "two")},
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "gp_uneven.md",
        [HERE / "noise.js"],
        BORROWED,
    )
    print(
        write_figures(
            HERE / "html",
            "uneven",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
