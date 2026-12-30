"""The figures of the page on differences and distances.

    pixi run dvc repro reports/kern-cold-waves/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/difference.mjs`.
"""

import json
import sys

import numpy as np
from waves import BUOYS, HERE, line


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "map": "Cold waves near the equator",
    "pairs": "A table of differences and a table of distances",
    "lags": "How alike two readings are, for every difference",
    "speed": "A pattern that moves",
}


if __name__ == "__main__":
    said = json.loads((HERE / "fits/difference.json").read_text())
    longitude, days, sea = line()
    scan = [
        dict(
            settings=np.round(s["settings"], 3).tolist(),
            evidence=round(s["evidence"], 1),
            error=round(s["error"], 3),
        )
        for s in said["scan"]
    ]
    data = dict(
        lon=longitude.tolist(),
        buoys=np.arange(len(longitude))[BUOYS].tolist(),
        sea=dict(days=len(days), cells=pack(100 * sea)),
        speeds=said["speeds"],
        scan=scan,
        lags=dict(
            east=said["lags"]["east"], corr=pack(1000 * np.array(said["lags"]["corr"]))
        ),
        round=np.round(said["distance"]["settings"][2:], 3).tolist(),
        tilted=np.round(said["difference"]["settings"][2:], 3).tolist(),
    )
    write(HERE, "difference", FIGURES, data)
