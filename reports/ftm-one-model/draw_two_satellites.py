"""The figures of tutorial 21.3, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, fit
from figures import packed

from geobench.tutorials.digits import thin


FIGURES = {
    "mornings": "Thirty pairs of satellites",
    "promise": "How often a 95 % bar holds the truth",
    "learned": "What two satellites learn from each other",
    "more": "What more pictures can buy",
    "wait": "How long until the gas forgets?",
    "cloud": "A cloud over the plume",
}
ROWS = slice(13, 37)  # of B's picture, around the plume


if __name__ == "__main__":
    f = fit("two_satellites")
    c = f["clouds"]
    draw(
        "two_satellites",
        "methane-two-satellites",
        FIGURES,
        dict(
            rate=f["rate"],
            noise=f["noise"],
            offset=f["offset"],
            ways=thin(f["ways"]),
            mornings=thin(f["mornings"]),
            learned=thin(f["learned"]),
            waits=thin(f["waits"], 3),
            clouds=thin(c["of"]),
            picture=packed(np.array(c["picture"])[ROWS] * 1e6, 10.0),
            flags=np.array(c["flags"])[ROWS].astype(bool).astype(int).tolist(),
        ),
    )
