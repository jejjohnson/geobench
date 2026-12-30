"""The figures of the page on scores, from the index and the saved results. Nothing is fitted here.

    pixi run dvc repro reports/gp-el-nino/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/scores.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/scores.mjs`).
"""

import json
from pathlib import Path

import numpy as np
from nino import Record

from geobench.tutorials.figures import figure_module, rounded, with_data, write_figures
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-red-tide/zoo.js": ("quiet", "pdf", "cdf"),
}
FIGURES = {
    "fan": "One forecast of El Niño",
    "crps": "What the CRPS measures",
    "histogram": "Where the truth fell",
    "months": "Month by month",
    "leads": "Four forecasts and their scores",
    "paths": "Whole paths",
}


def figure_data():
    record = Record()
    cut = int(np.flatnonzero(record.year == CONFIG["first"])[0])
    fits, fair, paths = (
        json.loads((HERE / f"fits/{name}.json").read_text())
        for name in ("forecast", "fair", "paths")
    )
    starts, models = np.array(fits["starts"]), fits["models"]
    shown = int(np.flatnonzero(starts == paths["example"]["start"])[0])
    both = {}
    for name, m in models.items():
        # the forecast from the newest month, which nobody can check yet, comes last
        now = fits["settings"].get(name) or fits["now"][name]
        both[name] = dict(
            mean=rounded(np.r_[m["mean_all"], [now["now"]]], 2),
            std=rounded(np.r_[m["std_all"], [now["now_std"]]], 2),
        )
    return dict(
        first=CONFIG["first"], y=rounded(record.y[cut:], 2), starts=[*(starts - cut).tolist(), len(record.y) - 1 - cut], scored=len(starts), shown=shown, models=both,
        fair=dict(low=fair["calm"]["low"], high=fair["calm"]["high"], month=fair["one_month"]),
        by_month={k: rounded(models[k]["by_month"], 3) for k in ("calm", "season")}, crps={k: rounded(m["crps"], 3) for k, m in models.items()}, std={k: rounded(m["std"], 3) for k, m in models.items()},
        example=paths["example"] | dict(start=paths["example"]["start"] - cut), path_scores={k: paths[k] for k in ("paths", "shuffled")},
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "gp_scores.md",
        [HERE / "scores.js"],
        BORROWED,
    )
    print(
        write_figures(
            HERE / "html",
            "scores",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
