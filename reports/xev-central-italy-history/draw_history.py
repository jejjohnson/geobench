"""The figures of tutorial 17.5, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-central-italy-history/dvc.yaml:draw_history
"""

import json
from pathlib import Path

import numpy as np
from figures import BORROWED, BROWSER, REPORTS, packed
from quakes import START

from geobench.tutorials.figures import rounded
from geobench.tutorials.pages import write_page
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
FITTED = read_settings(HERE / "fit_history.py")
BENCH = "central-italy-network"
FIGURES = {
    "days": "The rate through two large shocks",
    "after": "What a network learns about one quake",
    "learn": "How many quakes a network needs",
}


def powers(rates):
    """The powers of ten of some rates, rounded."""
    return [rounded(np.log10(one), 3) for one in rates]


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/history.json").read_text())
    first, last, step = FITTED["days"]
    thin = CONFIG["thin"]
    data = dict(
        start=START.strftime("%Y-%m-%d"),
        times=packed([]),
        window=[first, last, step * thin],
        rates={k: powers([v[::thin]])[0] for k, v in fit["days"].items()},
        quakes=[rounded(v, 3) for v in fit["quakes"]],
        since=FITTED["since"],
        magnitudes=FITTED["magnitudes"],
        after={k: powers(v) for k, v in fit["after"].items()},
        learn=[
            dict(kind=one["kind"], quakes=one["quakes"], lost=round(one["lost"], 4))
            for one in fit["curve"]
        ],
    )
    print(
        write_page(
            HERE,
            "history",
            "xev_history.md",
            BROWSER / BENCH,
            FIGURES,
            data,
            drawing=[REPORTS / "xev-central-italy/quakes.js", HERE / "history.js"],
            borrowed=BORROWED
            | {REPORTS / "xev-central-italy/kernels.js": ("lg", "powers")},
        )
    )
