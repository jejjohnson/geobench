"""The figures of tutorial 4.5, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/xev-three-tails/dvc.yaml:draw_levels
"""

import json

from figures import draw
from laws import CONFIG, HERE
from scipy.stats import chi2

from geobench.tutorials.figures import rounded


FIGURES = {
    "ways": "Four error bars for the same curve",
    "pictures": "Why a symmetric range is wrong",
    "misses": "Where the ranges miss",
    "design": "A level for a building",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/levels.json").read_text())
    draw(
        "levels",
        "xev_return_levels.md",
        "seville-error-bars",
        FIGURES,
        dict(
            maxima=rounded(fit["maxima"], 1),
            period=CONFIG["period"],
            drop=round(float(chi2.isf(1 - CONFIG["inside"], 1)) / 2, 4),
            ways={
                k: {t: rounded(b, 2) for t, b in v.items()}
                for k, v in fit["ways"].items()
            },
            curves={k: rounded(v, 3) for k, v in fit["curves"].items()},
            pictures={
                t: {k: rounded(v, 4) for k, v in p.items() if k != "crossing"}
                for t, p in fit["pictures"].items()
            },
            judge=fit["judge"],
            design=[
                dict(
                    d,
                    period=round(d["period"], 1),
                    level=rounded(d["level"], 2),
                    predictive=round(d["predictive"], 2),
                )
                for d in fit["design"]
            ],
        ),
    )
