"""The score of every pair of size and width, with the trend open and the noise at its best.

pixi run dvc repro reports/gp-every-unknown/dvc.yaml:ridge
"""

import numpy as np
from model import HERE, NODES, Everything, readings

from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


SIZES, WIDTHS = (
    np.geomspace(*CONFIG["sizes"]),
    np.geomspace(*CONFIG["widths"]),
)  # °C, km

if __name__ == "__main__":
    table, mean, factor = readings()
    with np.load(HERE / "fits/maps.npz") as saved:
        noise, best = saved["with_trend"][2], saved["score_trend"]
    zero = np.zeros(3 + len(NODES) + 2 * len(table))
    score = np.array(
        [
            [
                Everything(
                    table, mean, factor, (size, width, noise), True, False, False, False
                )(zero)
                for width in WIDTHS
            ]
            for size in SIZES
        ]
    )
    print("best on the grid", score.max(), "best", best)
    for nats in (2, 5):
        i, j = np.nonzero(score > best - nats)
        print(
            "within",
            nats,
            "nats: size",
            SIZES[i].min().round(2),
            SIZES[i].max().round(2),
            "width",
            WIDTHS[j].min().round(),
            WIDTHS[j].max().round(),
        )
    np.savez(
        HERE / "fits/ridge.npz", size=SIZES, width=WIDTHS, score=score, noise=noise
    )
