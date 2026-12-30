"""The figures of the page on kernel CCA.

    pixi run dvc repro reports/kern-sea-and-rain/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/pair.mjs`.
"""

import json
import sys

import numpy as np
from pair import HERE, months

from geobench.tutorials.settings import read_settings


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "months": "The sea and the rain of one month",
    "pairs": "What the two maps share",
    "penalty": "The penalty",
    "one": "The sea as one number",
}
CONFIG = read_settings(__file__)
SHOWN = CONFIG["shown"]
KEPT = CONFIG["kept"]  # patterns of each set of maps, for the code on the page


if __name__ == "__main__":
    said = json.loads((HERE / "fits/pair.json").read_text())
    d = months()
    learn, choose, _ = said["months"]
    rows = [
        np.flatnonzero((d["year"] == y) & (d["month"] == m - 1))[0] for y, m in SHOWN
    ]
    shrunk = {}
    for name in ("sea", "rain"):
        X = d[name]["X"] * d[name]["area"]
        _, s, V = np.linalg.svd(X[:learn], full_matrices=False)
        print(
            name,
            KEPT,
            "patterns hold",
            (s[:KEPT] ** 2).sum() / (s**2).sum(),
            "of the variance",
        )
        shrunk[name] = pack((20 * X @ V[:KEPT].T).ravel())
    data = dict(
        first=int(d["year"][0]), learn=learn, choose=choose, nino=said["nino"],
        sea_cells=pack(np.flatnonzero(d["sea"]["good"])),
        months=[dict(at=int(i), sea=pack(np.clip(20 * d["sea"]["X"][i], -127, 127), np.int8), rain=pack(np.clip(5 * d["rain"]["X"][i], -127, 127), np.int8)) for i in rows],
        path=[10**p for p in np.arange(-8, 0.1, 0.5)],
        pairs={k: dict(P=[r[:3] for r in v["P"]], Q=[r[:3] for r in v["Q"]], sea=v["fields"]["sea"][:3], rain=v["fields"]["rain"][:3], learn=v["learn"], test=v["test"], path={n: [round(r[0], 3) for r in p] for n, p in v["path"].items()}) for k, v in ((k, said[k]) for k in ("linear", "rbf"))},
        one={k: {n: v[n] for n in ("P", "Q", "test")} for k, v in said["one"].items()},
        patterns=shrunk,
    )  # fmt: skip
    write(HERE, "pair", FIGURES, data)
