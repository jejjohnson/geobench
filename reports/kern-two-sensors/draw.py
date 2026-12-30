"""The figures of the page on several outputs.

    pixi run dvc repro reports/kern-two-sensors/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/share.mjs`.
"""

import json
import sys

import numpy as np
from sensors import BOTTLES, HERE, cruise


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import pack, write  # noqa: E402


FIGURES = {
    "where": "Who measured what, and where",
    "profiles": "Guess the nitrate of a station",
    "curves": "The error for each number of stations",
    "relation": "Nitrate against the other two",
}


if __name__ == "__main__":
    said = json.loads((HERE / "fits/share.json").read_text())
    X, Y, S = cruise(2012)
    with np.load(BOTTLES) as d:
        q = d["year"] == 2012
        lon, lat = d["lon"][q].astype(float), d["lat"][q].astype(float)
    first = [int(np.flatnonzero(S == s)[0]) for s in range(S.max() + 1)]
    data = dict(
        lon=np.round(lon[first], 2).tolist(),
        lat=np.round(lat[first], 2).tolist(),
        land=json.loads((BOTTLES.parent / "land.json").read_text()),
        shown=said["shown"],
        settings=dict(mean=said["mean"], spread=said["spread"], **said["joint"]),
        bottles=dict(
            temperature=pack(100 * Y[:, 0]),
            salinity=pack(100 * Y[:, 1]),
            nitrate=pack(100 * Y[:, 2]),
            depth=pack(10 * (2 ** (X[:, 2] / 20) - 1)),
            station=pack(S),
            east=pack(10 * X[:, 0]),
            north=pack(10 * X[:, 1]),
        ),
        errors={
            k: {m: round(e, 2) for m, e in v.items()} for k, v in said["errors"].items()
        },
    )
    write(HERE, "share", FIGURES, data)
