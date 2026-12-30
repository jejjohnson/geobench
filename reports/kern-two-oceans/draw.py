"""The figures of the page on which distance to take.

    pixi run dvc repro reports/kern-two-oceans/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/panama.mjs`.
"""

import json
import sys

import numpy as np
from fit import YEAR
from oceans import HERE, maps


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "map": "The sea on both sides of Panama",
    "globe": "What a degree is worth",
    "reach": "Over land, and by sea",
    "guess": "One kernel with three distances",
}


if __name__ == "__main__":
    said = json.loads((HERE / "fits/panama.json").read_text())
    places, sea, _, graph = maps()
    west, south = places.min(0)
    columns, rows = np.rint((places - [west, south]) / 0.25).astype(int).T
    links = graph.tocoo()
    data = dict(
        grid=dict(
            nx=int(columns.max()) + 1,
            ny=int(rows.max()) + 1,
            west=west,
            south=south,
            cells=pack(rows * (columns.max() + 1) + columns),
            warm=pack(100 * sea[YEAR]),
        ),
        links=[pack(links.row), pack(links.col)],
        first=said["first"],
        guesses={
            k: dict(error=round(v["error"], 3), guess=pack(100 * np.array(v["guess"])))
            for k, v in said["guesses"].items()
        },
    )
    write(HERE, "panama", FIGURES, data, [HERE / "sheet.js"])
