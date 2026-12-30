"""The figures of the page on attention.

    pixi run dvc repro reports/kern-slow-waves/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/attention.mjs`.
"""

import json
import sys

import numpy as np
from waves import HERE, KNOTS, LEARN, WEEKS, maps

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)


FIGURES = {
    "drift": "The sea level, week by week",
    "streaks": "One latitude for two years",
    "listen": "Who does a place listen to?",
    "speeds": "The speed that the head has learned",
    "bands": "The error at each latitude",
    "cheap": "Cheaper versions of the same attention",
}
SHOWN = LEARN + 7  # the first map of `drift`, in the years of the test
ROWS = CONFIG["rows"]


if __name__ == "__main__":
    said = json.loads((HERE / "fits/waves.json").read_text())
    D = maps()
    Z, (row, col) = D["Z"], np.nonzero(D["sea"])
    with np.load(HERE / "data/level.npz") as d:
        day = np.floor(d["day"])
    strips = {}
    for north in ROWS:
        grid = np.full((len(Z) - LEARN, D["sea"].shape[1]), -128.0)
        q = np.isclose(D["at"][:, 1], north - 22)
        grid[:, col[q]] = np.clip(4 * Z[LEARN:, q], -120, 120)
        strips[f"{north:.0f}"] = pack(grid, np.int8)
    look = {k: np.round(v, 2).tolist() for k, v in said["look"].items()}
    one = said["heads"]["one"]
    data = dict(
        row=pack(row),
        col=pack(col),
        maps=[
            pack(np.clip(4 * Z[SHOWN + w], -120, 120), np.int8)
            for w in range(WEEKS + 1)
        ],
        days=[str(np.datetime64(int(day[SHOWN + w]), "D")) for w in range(WEEKS + 1)],
        strips=strips,
        head=dict(
            Wq=np.round(one["Wq"][0], 6).tolist(),
            Wk=np.round(one["Wk"][0], 6).tolist(),
            knots=KNOTS.tolist(),
        ),
        look=look,
        bands=[{k: round(v, 2) for k, v in b.items()} for b in said["bands"]],
        cheap={
            k: v if isinstance(v, float) else {n: round(q, 3) for n, q in v.items()}
            for k, v in said["cheap"].items()
        },
        width=said["width"],
    )
    write(HERE, "attention", FIGURES, data)
