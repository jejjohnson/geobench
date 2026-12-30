"""The figures of the page on kernels from frequencies. The browser computes every kernel and every fit.

    pixi run dvc repro reports/kern-buoy-gaps/dvc.yaml:draw

`../kern-gulf-stream/module.py` writes `html/<figure>.html` and `html/spectrum.mjs`.
"""

import json
import sys

import numpy as np
from spectrum import GAP, HERE, TEST, windows


sys.path.insert(1, str(HERE.parent / "kern-gulf-stream"))
from module import write  # noqa: E402


FIGURES = {
    "place": "Weight on frequencies",
    "measured": "The spectrum of the sea surface",
    "gap": "A day and a half without the buoy",
    "random": "A kernel from random waves",
    "clock": "A day that knows the hour",
}


def readings(y):
    """The hours of a window. A missing hour is None: the browser neither fits it nor counts it."""
    return [round(float(v), 2) if np.isfinite(v) else None for v in y]


def figure_data():
    said = json.loads((HERE / "fits/spectrum.json").read_text())
    curve = lambda s: dict(
        f=np.round(s["frequency"], 4).tolist(),
        p=[float(f"{v:.3g}") for v in s["power"]],
    )
    models = {
        k: dict(settings=v["settings"], noise=v["noise"], error=v["error"])
        for k, v in said["models"].items()
    }
    # the window to show first is the one whose error with the daily part is in the middle of all
    errors = said["models"]["day"]["windows"]
    first = int(np.argsort(errors)[len(errors) // 2]) + 1
    return dict(
        models=models,
        summer=curve(said["summer"]),
        winter=curve(said["winter"]),
        expected={
            k: [float(f"{v:.3g}") for v in p] for k, p in said["expected"].items()
        },
        inertial=said["inertial"],
        gap=[GAP.start, GAP.stop],
        windows=[dict(hour=h, y=readings(y)) for h, y in windows(TEST)],
        first=first,
        random=said["random"],
        day=said["day"],
    )


if __name__ == "__main__":
    write(HERE, "spectrum", FIGURES, figure_data())
