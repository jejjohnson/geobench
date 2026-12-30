"""The figures of tutorial 6.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-seville-fits/dvc.yaml:draw_diagnostic_plots
"""

import json

import numpy as np
from fit_diagnostic_plots import value
from laws import CONFIG as SHARED, log_density
from pages import draw
from scipy.stats import norm
from shared import HERE

from geobench.tutorials.figures import rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "views": "Four pictures of one comparison",
    "lineup": "Which one is Seville?",
    "gallery": "What a bad fit looks like",
    "alarms": "What a test can find",
}
CONFIG = read_settings(__file__)
DIGITS = dict(y=1, when=1, p=4, u=4, ulow=4, uhigh=4, model=2, low=2, high=2, curve=2)


def ready(case):
    """A record and its law in few digits, with the law's density and its middle."""
    law = case["law"]
    v = np.linspace(min(case["y"]) - 3, max(case["y"]) + 3, CONFIG["dense"])
    dense = norm.pdf(v, *law) if len(law) == 2 else np.exp(log_density(v, *law))
    return dict(
        {k: rounded(case[k], d) for k, d in DIGITS.items()},
        dense=[[round(a, 2), round(b, 4)] for a, b in zip(v, dense.tolist())],
        half=round(float(value(0.5, law)), 2),
        level=round(float(value(1 - 1 / SHARED["period"], law)), 1),
    )


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/diagnostic_plots.json").read_text())
    asked = read_settings(HERE / "fit_diagnostic_plots.py")
    first, last, many = asked["curve"]
    draw(
        "diagnostic_plots",
        "xev_diagnostic_plots.md",
        "seville-fit-checks",
        FIGURES,
        dict(
            first=fit["first"],
            maxima=rounded(fit["maxima"], 1),
            years=rounded(np.geomspace(first, last, int(many)), 3),
            cases={k: ready(v) for k, v in fit["cases"].items()},
            odd=fit["odd"],
            lineup=[
                {k: rounded(v[k], 1 if k == "y" else 2) for k in ("y", "model")}
                for v in fit["lineup"]
            ],
            spot=CONFIG["spot"],
            power=fit["power"],
            alarm=asked["alarm"],
        ),
    )
