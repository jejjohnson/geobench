"""The figures of the page on the two dials.

    pixi run dvc repro reports/kern-two-dials/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/dials.mjs`.
"""

import json
import sys

import numpy as np
from ridge import HERE, pixels, some

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "fit": "Sixty pixels, and two dials",
    "both": "The error over both dials",
    "keeps": "What the ridge keeps",
    "beyond": "Guess the edge from the middle",
    "enough": "How many pixels are enough",
}
FEW = CONFIG["few"]


if __name__ == "__main__":
    said = json.loads((HERE / "fits/dials.json").read_text())
    s = some(pixels(), FEW, seed=CONFIG["seed"])
    x = s["X"][:, 1]
    keep = {
        k: said[k] for k in ("lengths", "ridges", "far", "edges", "sizes", "beyond")
    }
    keep |= {
        k: np.round(said[k], 3).tolist() for k in ("seen", "one_out", "days", "free")
    }
    keep |= dict(
        values=[[float(f"{v:.3g}") for v in row[:60]] for row in said["values"]],
        few=dict(x=x.round(3).tolist(), y=(s["y"] - s["X"][:, 0]).round(2).tolist()),
    )
    write(HERE, "dials", FIGURES, keep)
