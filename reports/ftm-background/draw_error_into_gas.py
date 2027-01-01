"""The figures of tutorial 14.6, from the saved numbers."""

import numpy as np
from figures import draw, fit, gas_map, grid

from geobench.tutorials.digits import thin


FIGURES = {
    "bands": "Noise of the camera and error of the background",
    "bar": "Three error bars for one pixel",
    "reach": "False gas has neighbours",
    "squares": "The mean of a square of pixels",
    "total": "The kilograms of a plume that isn't there",
}


if __name__ == "__main__":
    f, m = fit("error"), grid("error")
    good, cov = m["good"], np.array(f["cov"])
    size = np.sqrt(np.diag(cov))
    draw(
        "error_into_gas",
        "methane-background-error",
        FIGURES,
        dict(
            size=[good.shape[1], good.shape[0]],
            nm=thin(f["nm"], 5),
            noise=thin(f["noise"]),
            miss=thin(f["v"]),
            target=thin(f["target"]),
            together=thin(cov / size / size[:, None], 2),
            gas=gas_map(np.where(good, m["gas"], np.nan)),
            pixels=thin(f["pixels"]),
            squares=thin(f["squares"]),
            totals=thin(f["totals"]),
            places=thin([[p[0], p[1], p[2]] for p in f["places"]], 3),
            here=thin(f["here"], 3),
            away=thin(f["away"], 3),
        ),
    )
