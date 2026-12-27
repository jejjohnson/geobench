"""The figures of the page on manifold learning.

    pixi run dvc repro reports/kern-lost-dates/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/order.mjs`.
"""

import json
import sys

import numpy as np
from order import HERE, eddy

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


CONFIG = read_settings(__file__)
FIGURES = {
    "film": "Put the maps in order",
    "plane": "The first two coordinates",
    "neighbours": "How many neighbours?",
    "placed": "Where do new maps go?",
}


if __name__ == "__main__":
    said = json.loads((HERE / "fits/order.json").read_text())
    shown, main = said["shown"], said["eddies"]["2020"]
    day, X, good = eddy("2020")
    X = X[:: said["step"]]
    assert day[:: said["step"]].tolist() == shown["day"]
    short = lambda v: [float(f"{x:.4g}") for x in v]
    data = dict(
        cells=pack(np.flatnonzero(good)), day=shown["day"], k=said["k"],
        maps=[pack(np.clip(x, -127, 127), np.int8) for x in X],
        shuffled=np.random.default_rng(CONFIG["seed"]).permutation(len(X)).tolist(),
        **{k: [short(z) for z in shown[k]] for k in ("PCA", "RBF", "graph")},
        distances=shown["distances"], by_k=[short(v) for v in shown["by_k"]], said_k=main["by k"],
        new=dict(day=shown["new"]["day"], coordinate=short(shown["new"]["coordinate"]), neighbours=short(shown["new"]["neighbours"]), linear={k: [short(v) for v in both] for k, both in shown["new"]["linear"].items()}),
        placed={"mean": main["placed"]["neighbours"], **{f"l{m}": main["placed"][f"linear {m}"] for m in ("10", "30")}},
    )  # fmt: skip
    write(HERE, "order", FIGURES, data)
