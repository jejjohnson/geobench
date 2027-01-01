"""The figures of tutorial 14.4, from the saved numbers."""

import numpy as np
from figures import draw, fit, gas_map, grid, picture

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack


FIGURES = {
    "doors": "How narrow should the door be?",
    "tail": "The filter's score, where there is no gas",
    "rare": "The pixels that the flow has hardly ever seen",
    "found": "A plume in one pixel: how often is it found?",
}


if __name__ == "__main__":
    f, m = fit("learn"), grid("learn")
    good = m["good"]
    order = np.full(good.shape, np.nan)  # the share of pixels that are rarer
    values = m["like"][good]
    order[good] = np.argsort(np.argsort(values)) / values.size
    draw(
        "learned_ground",
        "methane-learned-ground",
        FIGURES,
        dict(
            size=[good.shape[1], good.shape[0]],
            rgb=picture(m["rgb"]),
            order=pack(order * 250, "u1", missing=255),
            score=gas_map(np.where(good, m["score"], np.nan), step=0.05),
            **{k: thin(f[k]) for k in ("doors", "tail", "found", "likelihood", "per", "rare")},
        ),
    )
