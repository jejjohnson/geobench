"""The figures of tutorial 8.1, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-moving-heat/dvc.yaml:draw_linear_trend
"""

import json

from moving import HERE
from pages import draw, record

from geobench.tutorials.figures import rounded


FIGURES = {
    "record": "The hottest day of each year, and a line through them",
    "dial": "Lean the line yourself",
    "belief": "What a prior on the slope does",
    "levels": "The 100-year level of each year",
    "judge": "How long a record has to be",
    "ahead": "Who predicts the next year better?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/linear_trend.json").read_text())
    kept = ("sd", "slope", "up", "middle", "scale", "shape", "level")
    lines = {
        k: dict(
            years=[int(v) for v in fit[k]["years"]],
            periods={T: rounded(v, 2) for T, v in fit[k]["periods"].items()},
        )
        for k in ("moves", "stands")
    }
    draw(
        "linear_trend",
        "xev_linear_trend.md",
        "seville-straight-trend",
        FIGURES,
        dict(
            record(),
            origin=fit["origin"],
            priors={k: {q: v[q] for q in kept} for k, v in fit["priors"].items()},
            said={k: rounded(v, 4) for k, v in fit["said"].items()},
            later=fit["later"],
            judge=[
                {k: r[k] for k in ("years", "slope", "shows", "width")}
                for r in fit["judge"]
            ],
            ahead={k: rounded(v, 3) for k, v in fit["ahead"].items()},
            **lines,
        ),
    )
