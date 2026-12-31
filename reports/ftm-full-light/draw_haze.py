"""The figures of tutorial 9.4, from the saved numbers, and a plume for its map."""

import numpy as np
from air import HERE
from figures import draw, fit

from geobench.tutorials.digits import thin
from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings
from geobench.worlds.referees.gaussian_plume import gaussian_plume_column


CONFIG = read_settings(__file__)
FIGURES = {
    "photons": "Sixty photons through desert dust",
    "colours": "The light that the sky itself sends up, colour by colour",
    "three": "Three ways into the satellite",
    "misread": "The methane that somebody reads who forgot the haze",
    "city": "Madrid, with haze and without",
}


def plume(shape):
    """A steady plume that drifts to the right, kg m-2 in each pixel, from the bottom
    up."""
    leak, pixel = CONFIG["leak"], CONFIG["pixel"]
    row, column = leak["source"]
    down, across = (np.arange(n) for n in shape)
    return gaussian_plume_column(
        leak["rate"] / 3600,
        leak["wind"],
        (across - column + 0.5) * pixel,
        (down - (shape[0] - 1 - row)) * pixel,
        pixel,
    ).T


if __name__ == "__main__":
    f = fit("haze")
    ground = np.load(HERE / "data/city.npz")["ground"].astype(float)
    gas = plume(ground.shape) / (fit("layers")["total"] / 1e3 / f["ppb"])
    draw(
        "haze",
        "methane-haze",
        FIGURES,
        dict(
            thin(
                {
                    k: f[k]
                    for k in (
                        "ppb",
                        "plume_ppb",
                        "clean",
                        "examples",
                        "nm",
                        "colours",
                        "centres",
                    )
                }
            ),
            grounds=thin(f["grounds"]),
            skies={
                n: thin(
                    [
                        {
                            k: r[k]
                            for k in (
                                "amount",
                                "depth",
                                "path",
                                "way",
                                "again",
                                "air",
                                "plume",
                            )
                        }
                        for r in rows
                    ]
                )
                for n, rows in f["skies"].items()
            },
            photons=thin(
                {
                    k: f["photons"][k]
                    for k in (
                        "light",
                        "trail",
                        "edges",
                        "ground",
                        "haze",
                        "straight",
                        "mean",
                    )
                },
                3,
            ),
            top=read_settings(HERE / "fit_haze.py")["skies"]["desert dust"]["top"],
            size=[ground.shape[1], ground.shape[0]],
            leak=CONFIG["leak"],
            gas=pack(gas, "u2", scale=10),  # ppb
            # from the bottom up, as the maps are drawn
            city=pack(np.clip(ground[::-1], 0, 1), "u2", scale=65535),
        ),
    )
