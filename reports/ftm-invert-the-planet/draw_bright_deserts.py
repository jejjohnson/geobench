"""The figures of tutorial 33.5, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import WORDS, draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "bias": "A map of the ground in the gas",
    "curve": "The brighter, the lower",
    "paint": "Paint an error, and watch the sources",
    "votes": "Who votes for this source?",
    "ways": "Four ways to live with it",
    "stripes": "Stripes along the flight",
}
WAYS = [
    "corrected",
    "operational_plain",
    "operational",
    "learned",
    "own_top",
    "own_top_plain",
    "corrected_plain",
]


if __name__ == "__main__":
    f = fit("bright_deserts")
    bias = np.array(f["bias"]["map"], float)
    shine = np.array(f["bias"]["shine"], float)
    there = np.isfinite(bias)
    draw(
        "bright_deserts",
        "methane-bright-deserts",
        FIGURES,
        dict(
            bias=dict(
                maps=packed(
                    [
                        np.where(there, bias - f["bias"]["mean"], 0),
                        np.where(there, shine * 100, 0),
                    ],
                    60.0,
                ),
                mean=thin(f["bias"]["mean"]),
                sd=thin(f["bias"]["sd"]),
                curve=thin(f["bias"]["curve"]),
                top=packed(np.nan_to_num(np.array(f["top"]["map"], float)), 60.0),
            ),
            cross=thin(f["cross"], 3),
            desert=thin(f["desert"]["with_offsets"], 3),
            bare=thin(f["desert"]["without"], 3),
            votes=packed(np.array(f["votes"]) * 1000, 30.0),
            ways={
                k: thin(
                    {
                        n: f["answers"][k][n]
                        for n in ("found", "sd", "whole", "flasks", "sat")
                    }
                )
                for k in WAYS
            },
            learned=thin(f["learned"]["found"]),
            knots=f["learned"]["knots"],
            prior=thin(f["prior"]),
            orbits=[
                dict(
                    day=s["day"],
                    lat=thin(s["lat"], 5),
                    lon=thin(s["lon"], 5),
                    operational=[
                        round(v - float(np.median(s["operational"])))
                        for v in s["operational"]
                    ],
                    blended=[
                        round(v - float(np.median(s["blended"]))) for v in s["blended"]
                    ],
                    strips=thin(s["strips"], 3),
                    wide=thin(s["wide"], 3),
                )
                for s in f["stripes"]
            ],
            wide=[5 * n for n in (1, 2, 4, 8, 16, 32, 64)],
            words=list(WORDS.values()),
        ),
        f["sources"],
        f["map"],
    )
