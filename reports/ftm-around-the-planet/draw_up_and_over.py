"""The figures of tutorial 32.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit, packed
from planet import over_globe

from geobench.tutorials.digits import thin


FIGURES = {
    "climb": "How much of the gas gets above six kilometres",
    "column": "Where in the column the gas is",
    "towers": "Where storms lift the air",
    "crossing": "A gas of the north, by latitude",
    "ages": "How long ago the air left the ground",
    "balloons": "The model's age against balloons and planes",
}


if __name__ == "__main__":
    f = fit("up")
    t = f["towers"]
    lifted = np.array([t["january"], t["july"], t["year"]])
    draw(
        "up_and_over",
        "methane-up-and-over",
        FIGURES,
        dict(
            lat=f["lat"],
            climb=thin({k: f[k] for k in ("days", "bands", "places", "climb")}, 3),
            towers=dict(
                maps=packed(lifted),
                mean=thin(over_globe(lifted)),
                column=thin(t["column"]),
            ),
            heavy=thin(f["heavy"]),
            ages=thin(f["ages"], 3),
        ),
    )
