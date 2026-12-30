"""The figures of the page on gaps and limits, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-frozen-mercury/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/gaps.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/gaps.mjs`). The figures on one hidden day and on the four forms are computed in the browser.
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, rounded, with_data, write_figures
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(HERE / "model.py")
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}
FIGURES = {
    "data": "A winter in Yakutsk, and a mercury thermometer",
    "day": "One hidden day",
    "forms": "What a gap does to each form",
    "ways": "Four ways to read the journal",
    "trend": "Do the winters get warmer?",
}


def figure_data():
    rows = json.loads((HERE / "fits/winters.json").read_text())
    ways = ("skip", "limit", "censored", "unsaid")
    first, last = CONFIG["winters"]
    blank = lambda v: [None if u is None or np.isnan(u) else round(u, 1) for u in v]
    any_way = rows["skip"]
    return dict(
        limit=CONFIG["limit"], year=list(range(first, last + 1)),
        truth={y: dict(t=blank(q["truth"]), forgotten=[int(v) for v in q["forgotten"]], cold=[int(v) for v in q["cold"]]) for y, q in any_way["shown"].items()},
        shown={w: {y: dict(blank=[int(v) for v in q["blank"]]) | {k: rounded(q[k], 1) for k in ("filled", "low", "high")} for y, q in rows[w]["shown"].items()} for w in ways},
        means=dict(truth=rounded(any_way["winter"]["truth"], 3)) | {w: rounded(rows[w]["winter"]["means"], 3) for w in ways},
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "gp_gaps.md",
        [HERE / "mercury.js"],
        BORROWED,
    )
    print(
        write_figures(
            HERE / "html",
            "gaps",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
