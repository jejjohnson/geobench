"""The figures of tutorial 11.1, from the saved numbers. Nothing is computed here."""

import numpy as np
from figures import draw, fit, flat

from geobench.tutorials.digits import thin
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
FIGURES = {
    "pictures": "Four pictures, and the leak is in one of them",
    "three": "The same leak in three ways",
    "curve": "From the signal to the gas",
    "planted": "Leaks of a known size",
    "season": "Eleven months of one leak",
}


if __name__ == "__main__":
    f, maps = fit("two_bands")
    bands = ["B12", "B11", "B12 before", "B11 before"]
    ways = list(f["ways"])
    draw(
        "two_bands",
        "methane-two-bands",
        FIGURES,
        dict(
            years=True,
            size=maps["B12"].shape[0],
            # each picture from its own darkest to its own brightest percent
            pictures=[
                dict(
                    range=thin(np.quantile(maps[b], [0.01, 0.99])),
                    light=flat(maps[b], "u2", 60000.0),
                )
                for b in bands
            ],
            ways={
                w: thin(f["ways"][w], 3) | dict(map=flat(maps[w], "i2", 0.5))
                for w in ways
            },
            full=CONFIG["full"],
            best=thin(f["best"], 3),
            axis=thin(f["axis"]),
            curves=thin(f["curves"]),
            slopes=thin(f["slopes"]),
            planted=thin(f["planted"], 3),
            season=dict(
                size=maps["season"].shape[1],
                days=[d["day"] for d in f["season"]],
                step=CONFIG["step"],
                maps=flat(maps["season"], "i1", 1 / CONFIG["step"]),
            ),
        ),
    )
