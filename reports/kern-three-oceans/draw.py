"""The figures of the page on groups.

    pixi run dvc repro reports/kern-three-oceans/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/groups.mjs`.
"""

import json
import sys

import numpy as np
from groups import HERE

sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402

FIGURES = {
    "water": "1,200 samples of sea water",
    "step": "k-means, step by step",
    "graph": "Groups of a graph of neighbours",
    "many": "How many groups?",
}


if __name__ == "__main__":
    said = json.loads((HERE / "fits/groups.json").read_text())
    shown = said["shown"]
    X = np.array(shown["X"])
    data = dict(
        salt=pack(1000 * (X[:, 0] - 35)), warm=pack(1000 * X[:, 1]), sea=pack(shown["sea"], np.int8), seas=said["seas"],
        means=pack(shown["means"], np.int8), RBF={k: pack(v, np.int8) for k, v in shown["RBF"].items()},
        graph={k: pack(v, np.int8) for k, v in shown["graph"].items()}, groups={k: pack(v, np.int8) for k, v in shown["groups"].items()},
        near=said["near"],
        pieces={k: e["pieces"] for k, e in said["draws"][0]["graph"].items()},
        stable={k: [round(o["stable"][k], 4) for o in said["draws"]] for k in said["draws"][0]["stable"]},
        values=[[round(max(v, 0), 5) for v in o["values"][:7]] for o in said["draws"]],
    )  # fmt: skip
    write(HERE, "groups", FIGURES, data)
