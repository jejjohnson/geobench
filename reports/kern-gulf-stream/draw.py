"""The figures of the page on the four readings of a kernel. Nothing is fitted here: the browser solves for the 19 weights itself.

    pixi run dvc repro reports/kern-gulf-stream/dvc.yaml:draw

`module.py` writes `html/<figure>.html` and `html/readings.mjs`.
"""

import json

import numpy as np
from model import ELL, NOISE, RING, SIZE, readings, record, simulated
from module import HERE, write

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


FIGURES = {
    "crossing": "Nineteen readings across the Gulf Stream",
    "similar": "A sum of similarities",
    "bumps": "A sum of bumps",
    "oceans": "Made-up crossings",
    "prices": "The price of a curve",
    "agree": "How far apart the four are",
    "test": "Every minute of the ship",
}
MINUTES = CONFIG["minutes"]  # one point of the full record in the figures


def figure_data():
    x, t = record()
    X, y = readings(x, t)
    with np.load(HERE / "data/brown.npz") as file:
        lat, lon = file["lat"], file["lon"]
    rows = [int(np.flatnonzero(x == v)[0]) for v in X]
    at = np.arange(0, 661, 12.0)
    moved = [readings(x, t, start) for start in range(37)]
    return dict(
        set=dict(ELL=ELL, SIZE=SIZE, NOISE=NOISE, RING=RING),
        x=X.round(2).tolist(), y=y.tolist(), track=np.column_stack([lat, lon])[::20].round(3).tolist(), places=np.column_stack([lat, lon])[rows].round(3).tolist(),
        land=json.loads((HERE / "data/land.json").read_text()), at=at.tolist(), drawn=[simulated(X, y, at, n, 0).round(5).tolist() for n in (100, 1000, 10000, 100000, 400000)],
        moved=[np.column_stack(m).round(2).tolist() for m in moved], all=np.column_stack([x, t])[::MINUTES].round(2).tolist(),
        test=[{k: round(r[k], 4) for k in ("start", "rbf", "lines", "nearest")} for r in json.loads((HERE / "fits/four.json").read_text())["test"]],
    )  # fmt: skip


if __name__ == "__main__":
    write(HERE, "readings", FIGURES, figure_data())
