"""The figures of the page on kernels from features. The browser computes every kernel and every fit.

    pixi run dvc repro reports/kern-three-patterns/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/basis.mjs`. The four pictures of a kernel are
`../kern-ligurian-sea/recipe.js`.
"""

import json
import sys

import numpy as np
from basis import CENTRE, HERE, SEEN, SPLIT, profiles
from model import sea


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import write  # noqa: E402


FIGURES = {
    "weights": "Waves of a year, with weights",
    "edge": "Sines on a box",
    "project": "Polynomials that make an RBF",
    "modes": "Patterns of the warm layer",
    "profile": "A profile from two readings",
    "rotate": "Other features, the same kernel",
}


def figure_data():
    said = json.loads((HERE / "fits/basis.json").read_text())["patterns"]
    _, year, value = profiles()
    later = year >= SPLIT
    cruises = [
        dict(year=round(float(t - CENTRE), 4), v=v.round(3).tolist())
        for t, v in zip(year[later], value[later], strict=True)
    ]
    # the first cruise to show is one from October 2003, when the warm layer is deep
    first = int(np.argmin(abs(year[later] - 2003.8))) + 1
    patterns = dict(
        depth=said["depth"],
        mean=np.round(said["mean"], 4).tolist(),
        shape=np.round(said["shape"], 6).tolist(),
        variance=said["variance"],
        share=said["share"],
        rbf=said["error"]["rbf"]["settings"][:3],
        seen=SEEN,
        cruises=cruises,
        first=first,
    )
    return dict(sea=sea(), patterns=patterns)


if __name__ == "__main__":
    write(
        HERE,
        "basis",
        FIGURES,
        figure_data(),
        shared=[HERE.parent / "kern-ligurian-sea/recipe.js"],
    )
