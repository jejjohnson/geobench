"""The figures of the page on the four verbs. The browser computes the matrix, solves with it and differentiates the solve.

    pixi run dvc repro reports/kern-water-bottles/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/verbs.mjs`.
"""

import json
import sys

import numpy as np
from model import ELL, HERE, RIDGE, bottles, components


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "bottles": "Two cruises off California",
    "matrix": "One matrix",
    "average": "Average it",
    "solve": "Solve with it",
    "decompose": "Decompose it",
    "differentiate": "Differentiate it",
}


def figure_data():
    d, said = bottles(), json.loads((HERE / "fits/verbs.json").read_text())
    key = d["station"] + 1e6 * d["later"]
    names, first, station = np.unique(key, return_index=True, return_inverse=True)
    part = np.select([d["mine"], d["hidden"]], [0, 1], 2)
    values, U = components(d["X"][d["mine"]])
    y = d["nitrate"][d["mine"]] - d["nitrate"][d["mine"]].mean()
    kept = values / (values + RIDGE * len(y))
    signs = np.sign(U.T @ y)
    parts = (U * signs * np.sqrt(len(y)))[:, :8]
    return dict(
        set=dict(ELL=ELL, RIDGE=RIDGE), mean=d["mean"].tolist(), sd=d["sd"].tolist(),
        t=pack(1000 * d["temperature"]), s=pack(1000 * (d["salinity"] - 33)), n=pack(100 * d["nitrate"]), z=pack(10 * d["depth"]), part=part.tolist(), station=station.tolist(),
        places=np.column_stack([d["lat"], d["lon"], part])[first].round(3).tolist(), land=json.loads((HERE / "data/land.json").read_text()),
        average={k: said["average"][k] for k in ("gap", "largest", "halves")} | dict(shuffled=np.round(said["average"]["shuffled"], 5).tolist()),
        parts=[pack(1000 * u) for u in parts.T], share=(values / values.sum())[:60].round(5).tolist(), kept=kept[:60].round(4).tolist(),
        corr=[round(float(np.corrcoef(u, y)[0, 1]), 3) for u in parts.T], adds=((U.T @ y) ** 2 / (y @ y))[:8].round(5).tolist(), bands=said["differentiate"]["bands"],
    )  # fmt: skip


if __name__ == "__main__":
    write(HERE, "verbs", FIGURES, figure_data())
