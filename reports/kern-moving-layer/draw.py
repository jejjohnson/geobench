"""The figures of the page on kernel PCA.

    pixi run dvc repro reports/kern-moving-layer/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/bend.mjs`.
"""

import json
import sys

import numpy as np
from layer import HERE, LEARN, profiles, some


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "moves": "Slide along the first component",
    "plane": "The first two components",
    "numbers": "How many components?",
    "days": "Rebuild a day from a few numbers",
}


if __name__ == "__main__":
    said = json.loads((HERE / "fits/layer.json").read_text())
    d = profiles()
    q = np.concatenate([some(d, 0, LEARN, 100), some(d, 2008, 9999, 100)])
    data = dict(
        depth=d["depth"].astype(int).tolist(),
        errors=said["errors"],
        **{k: said["shown"][k] for k in ("moves", "plane", "layer", "days")},
        # the days to learn from, and then the days of the test, for the code on the page
        profiles=dict(
            temperature=pack(100 * d["X"][q].ravel()),
            learn=int((d["year"][q] < LEARN).sum()),
        ),
    )
    write(HERE, "bend", FIGURES, data)
