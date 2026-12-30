"""The figures of tutorial 16.4, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-valencia-rain-drivers/dvc.yaml:draw

Writes `html/drivers.mjs`, the module with every figure that pyrox's page loads (`docs/xtreme/figures/drivers.mjs`), and one HTML file a figure. The same files go to `docs/apps/browser/data/`, for the page of the bench `valencia-rain-drivers` in the browser.
"""

import json

import numpy as np
from rain import BACKGROUNDS, CONFIG as KEPT, HERE, daily_rain

from geobench.tutorials.figures import (
    figure_module,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


REPORTS = HERE.parent
CONFIG = read_settings(__file__)
FIT = read_settings(HERE / "fit.py")
BROWSER = REPORTS.parent / "docs/apps/browser/data/valencia-rain-drivers"
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}
FIGURES = {
    "map": "Where a low brings rain to València",
    "parts": "Where the rate of a day comes from",
    "kinds": "Four kinds of days",
    "memory": "A long memory looks like a season",
    "found": "Children that aren't there",
}


def land():
    """The coast of the western Mediterranean, as rings of longitude and latitude."""
    rings = json.loads((REPORTS / "gp-polar-warming/data/land.json").read_text())
    box, out = CONFIG["sea"], []
    for ring in rings:
        lon, lat = np.array(ring[::2]), np.array(ring[1::2])
        # a margin keeps the coast that leaves the picture in one piece
        lat = np.clip(lat, box["south"] - 5, box["north"] + 5)
        lon = np.clip(lon, box["west"] - 5, box["east"] + 5)
        points = np.stack([lon, lat], 1)
        points = points[np.append(True, np.any(np.diff(points, axis=0) != 0, 1))]
        if np.ptp(lon) > 0 and np.ptp(lat) > 0:
            out.append(rounded(points.ravel(), 1))
    return out


def window(name, start, end, fit, rain):
    """The rain of some weeks, and the three parts of each day's rate."""
    inside = (rain.index >= start) & (rain.index < end)
    return dict(
        name=name,
        start=start,
        rain=[None if np.isnan(v) else round(float(v), 1) for v in rain[inside]],
        **{k: rounded(np.array(v)[inside], 4) for k, v in fit["daily"].items()},
    )


if __name__ == "__main__":
    if KEPT["inside"] != 0.9:
        raise ValueError("the figures, and the page, are written for a 90 % range")
    fit = json.loads((HERE / "fits/fit.json").read_text())
    judged, rain = json.loads((HERE / "fits/judged.json").read_text()), daily_rain()
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "xev_drivers.md",
        [HERE / "drivers.js"],
        BORROWED,
    )
    data = dict(
        sea=CONFIG["sea"],
        land=land(),
        place=fit["place"],
        boxes=FIT["boxes"],
        map=[[*row[:3], round(row[3], 3)] for row in fit["map"]],
        usual=fit["wet"] / fit["days"],
        wet=KEPT["wet"],
        windows=[window(*w, fit, rain) for w in CONFIG["windows"]],
        kinds=fit["kinds"],
        said={k: m["said"] for k, m in fit["models"].items()},
        memory={
            b: [[r["delay"], *rounded(r["children"], 3)] for r in fit["memory"][b]]
            for b in BACKGROUNDS
        },
        found=[
            dict(
                truth=r["truth"],
                background=r["background"],
                true=r["true"],
                middles=rounded(r["middles"], 3),
                lows=rounded(r["lows"], 3),
            )
            for r in judged
        ],
    )
    module = with_data(module, data)
    style = REPORTS / "gp-four-forms/start.css"
    for folder in (HERE / "html", BROWSER):
        print(write_figures(folder, "drivers", module, FIGURES, style))
