"""The figures of tutorial 5.3, from the saved fits. Nothing is fitted here.

pixi run dvc repro reports/xev-valencia-peaks/dvc.yaml:draw_rate
"""

import json

import numpy as np
from figures import draw, record
from peaks import HERE, rain, storms

from geobench.tutorials.figures import rounded


FIGURES = {
    "knobs": "A rate and a tail",
    "years_with": "Once in ten years, or one year in ten?",
    "bands": "Who makes the range so wide?",
    "rare": "How rare was 1956?",
    "halves": "What does one half say about the other?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/rate.json").read_text())
    _, place = storms(rain(), fit["line"])
    curve = fit["curve"]
    draw(
        "rate_and_tail",
        "xev_rate_and_tail.md",
        "valencia-return-levels",
        FIGURES,
        dict(
            record=record(),
            place=np.asarray(place).tolist(),
            years=fit["years"],
            half=fit["half"],
            middle=rounded(curve["middle"], 4),
            periods=rounded(fit["periods"], 3),
            curve={
                k: [rounded(r, 1) for r in curve[k]] for k in ("both", "rate", "tail")
            },
            kept={k: rounded(v, 4) for k, v in fit["kept"].items()},
            rare=dict(
                level=fit["rare"]["level"], periods=rounded(fit["rare"]["periods"], 1)
            ),
            halves=fit["halves"],
        ),
    )
