"""The figures of the page on maps of the input. The browser computes every kernel, draws from it and fits with it.

    pixi run dvc repro reports/kern-warm-layer/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/input.mjs`.
"""

import json
import sys

import numpy as np
from maps import FITTED, HERE, HIDDEN, readings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import write  # noqa: E402


FIGURES = {
    "columns": "One length, or one for each column",
    "depth": "Metres or doublings",
    "circle": "Time on a line, time on a circle",
    "sink": "The summer arrives later below",
    "tilt": "A tilted kernel",
    "globe": "The other side of the dateline",
}


def figure_data():
    said = json.loads((HERE / "fits/input.json").read_text())
    rows = lambda x, y: np.column_stack([x.round(5), y.round(3)]).tolist()
    x, y, mine = readings(FITTED)
    between, there, known = readings(HIDDEN)
    return dict(
        maps={k: dict(size=v["size"], settings=v["settings"], noise=v["noise"]) for k, v in said["compare"]["maps"].items() if k != "fading"},
        fit=rows(x[mine], y[mine]), later=rows(x[~mine], y[~mine]), hidden=rows(between[known], there[known]), months={k: np.round(v, 2).tolist() for k, v in said["months"].items()},
    )  # fmt: skip


if __name__ == "__main__":
    write(HERE, "input", FIGURES, figure_data())
