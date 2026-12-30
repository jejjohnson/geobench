"""The figures of the page on error bars.

    pixi run dvc repro reports/kern-error-bars/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/bars.mjs`.
"""

import json
import sys

import numpy as np
from bars import HERE, pixels, some

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "band": "Sixty pixels, with an error bar",
    "score": "The score over both dials",
    "honest": "Are the bars right on a new day?",
    "edge": "The bars where we have no data",
    "keep": "Keep only the sure ones",
}
FEW = CONFIG["few"]


def short(v):
    if isinstance(v, dict):
        return {k: short(q) for k, q in v.items()}
    return (
        [short(q) for q in v]
        if isinstance(v, list)
        else round(v, 3)
        if isinstance(v, float)
        else v
    )


if __name__ == "__main__":
    said = json.loads((HERE / "fits/bars.json").read_text())
    s = some(pixels(), FEW, seed=CONFIG["seed"])
    keep = {k: short(said[k]) for k in ("far", "edges", "shares", "edge", "days")} | {
        k: said[k] for k in ("lengths", "ridges")
    }
    keep |= {k: np.round(said[k], 1).tolist() for k in ("score", "price")}
    write(
        HERE,
        "bars",
        FIGURES,
        keep
        | dict(
            few=dict(
                x=s["X"][:, 1].round(3).tolist(),
                y=(s["y"] - s["X"][:, 0]).round(2).tolist(),
            )
        ),
    )
