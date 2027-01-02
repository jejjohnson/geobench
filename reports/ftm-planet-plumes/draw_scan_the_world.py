"""The figures of tutorial 34.1, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, packed, tile
from fit_scan import CONFIG as SCAN

from geobench.tutorials.digits import thin


FIGURES = {
    "tiles": "Plume or nothing?",
    "world": "A year of finds",
    "curve": "From which leak on?",
}
SHOWN = dict(plumes=(5, 60, 200, 411, 640, 777), empty=(12, 300, 700, 1200, 1700, 2100))


def coarse(field, by=2, how="max"):
    """A map of squares of one degree as squares of two, from 58 S to 76 N."""
    part = field[32:166]
    blocks = part.reshape(part.shape[0] // by, by, part.shape[1] // by, by)
    return getattr(blocks, how)((1, 3))[::-1]


if __name__ == "__main__":
    f = fit("scan")
    sky = np.load(HERE / "fits/sky.npz")
    pictures = [
        dict(kind=k, map=tile(np.load(HERE / f"data/labels_{k}.npz")["gas"][j]))
        for pair in zip(*([(k, j) for j in v] for k, v in SHOWN.items()), strict=True)
        for k, j in pair
    ]
    draw(
        "scan_the_world",
        "methane-scan-the-world",
        FIGURES,
        dict(
            pictures=pictures,
            looks=packed(coarse(sky["looks"]), 1.0),
            finds=packed(coarse(sky["finds"], how="sum"), 1.0),
            chance=thin(
                {
                    k: {n: v[n] for n in ("share", "every")}
                    for k, v in f["chance"].items()
                }
            ),
            winds=SCAN["winds"],
            rates=SCAN["rates"],
        ),
    )
