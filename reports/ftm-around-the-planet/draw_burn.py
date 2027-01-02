"""The figures of tutorial 32.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "speed": "Cold air burns slowly",
    "sunlight": "The fire follows the Sun",
    "where": "Where methane burns, month by month",
    "seasons": "The season at seven stations",
    "misses": "Who has the season right",
}
WORDS = {
    "zep": "Svalbard",
    "brw": "Alaska",
    "mhd": "Ireland",
    "mlo": "Mauna Loa",
    "smo": "Samoa",
    "cgo": "Tasmania",
    "spo": "South Pole",
}


if __name__ == "__main__":
    f = fit("burn")
    eaten = np.array(f["eaten"])
    draw(
        "burn",
        "methane-burn",
        FIGURES,
        dict(
            speed=thin(f["speed"]),
            months=thin(dict(oh=f["oh"], rate=f["rate"]), 3),
            eaten=dict(
                packed(eaten.reshape(-1, 46)),
                rows=eaten.shape[1],
                top=thin(eaten.max()),
            ),
            rungs=f["rungs"],
            words=WORDS,
            **thin(
                {
                    k: f[k]
                    for k in ("by_month", "lasts", "says", "seen", "miss", "size")
                },
                3,
            ),
            sites=f["sites"],
        ),
    )
