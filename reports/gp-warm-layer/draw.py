"""The figures of the page on decoupled samples, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-warm-layer/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/decoupled.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/decoupled.mjs`). The small tools and the styles are the introduction's (`../gp-four-forms/`), and
a few more come from `../gp-many-functions/many.js` and `../gp-two-coasts/graph.js`.
"""

import json

import numpy as np
from model import HERE, Visits

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO, KUROSHIO, COASTS = (
    HERE.parent / name
    for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts")
)
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"),
    COASTS / "graph.js": ("mix", "onTheme", "scale"),
}
SHOWN = CONFIG[
    "shown"
]  # the first visit of the figure is close to the pole on this day
AREAS = CONFIG["areas"]  # million km², and the number of bars
PAGE = dict(M=2000, S=100, F=1024)  # the page's own code
FIGURES = {
    "data": "Two years of temperature under the ice",
    "starve": "Shared waves that starve, and waves of its own for each draw",
    "rule": "One draw in three steps",
    "compare": "Against the exact GP",
    "result": "The warm layer of the whole basin",
    "hidden": "Hidden instruments",
    "cost": "Memory to draw a map",
}


def steps(values, size):
    return pack(np.clip(np.round(values / size), 0, 255), np.uint8)


def basin():
    said, saved = (
        json.loads((HERE / "fits/region.json").read_text()),
        np.load(HERE / "fits/region.npz"),
    )
    low, high, bars = AREAS
    areas = {
        name: np.array(said["numbers"][name]["warm"])
        for name in ("places", "places only")
    }
    x, y = saved["squares"].T
    maps = {
        what: dict(
            map=steps(saved[f"places {what} map"], size),
            draws=[steps(one, size) for one in saved[f"places {what}"]],
        )
        for what, size in (("celsius", 0.01), ("metres", 10))
    }
    return maps | dict(
        x=pack(x, np.int16),
        y=pack(y, np.int16),
        chance=steps(saved["warm"], 1 / 200),
        range=[low, high],
        hist={
            name: np.histogram(one, bars, (low, high))[0].tolist()
            for name, one in areas.items()
        },
        areas=areas["places"][: len(maps["celsius"]["draws"])].round(3).tolist(),
        best=said["numbers"]["map, places"]["warm"][0],
        area=said["area"],
    )


def figure_data():
    visits = Visits()
    x, y, day = visits.place.T
    explain = json.loads((HERE / "fits/explain.json").read_text())
    rows = [
        {k: round(v * (100 if k.endswith("spread") else 1), 4) for k, v in row.items()}
        for row in explain["rows"]
    ]
    hidden = json.loads((HERE / "fits/hidden.json").read_text())
    ways = ("nearest visit", "waves", "map, places", "places")
    bins = [
        dict(name=name.replace("200 to 1000", "over 200"))
        | {
            way: {
                k: round(v * (100 if k == "inside" else 1), 3)
                for k, v in row[way]["celsius"].items()
                if k in ("miss", "inside")
            }
            for way in ways
        }
        for name, row in hidden.items()
        if name != "all"
    ]
    land = [
        ring
        for ring in json.loads((HERE / "data/land.json").read_text())
        if len(ring) > 16
    ]
    region = basin()
    return dict(
        land=land,
        instruments=len(np.unique(visits.instrument)),
        visits=dict(
            x=pack(x.round(), np.int16),
            y=pack(y.round(), np.int16),
            day=pack(day.round(), np.int16),
            instrument=pack(visits.instrument, np.uint8),
            celsius=steps(visits.celsius + 2, 0.02),
            first=int(np.argmin(np.hypot(x, y) + 5 * np.abs(day - SHOWN))),
        ),
        explain=rows,
        byChance=round(explain["core by chance"], 4),
        region=region,
        hidden=bins,
        cost=PAGE
        | dict(P=len(np.load(HERE / "fits/region.npz")["squares"]) * len(visits.z)),
    )


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_decoupled.md", [HERE / "warm.js"], BORROWED
        ),
        figure_data(),
    )
    print(
        write_figures(HERE / "html", "decoupled", module, FIGURES, INTRO / "start.css")
    )
