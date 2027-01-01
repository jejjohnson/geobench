"""The figures of tutorial 12.4, from the saved numbers. Nothing is computed here."""

import numpy as np
from figures import draw, fit, packed

from geobench.tutorials.digits import thin


FIGURES = {
    "spread": "What clean desert reads",
    "leak": "Put a leak of your own in the desert",
    "chance": "The chance to find a leak",
    "finds": "Plumes, and things that only look like one",
}


if __name__ == "__main__":
    f = fit("smallest_plume")
    keys = ("rates", "chance", "published", "wrong", "amounts", "read", "plume")
    rows, columns = np.shape(f["quiet"])
    draw(
        "smallest_plume",
        "methane-smallest-plume",
        FIGURES,
        dict(
            thin({k: f[k] for k in keys}),
            clean=f["clean"],
            own=f["own"],
            spread={
                n: dict(noise=thin(s["noise"]), bins=s["bins"], beyond=s["beyond"])
                for n, s in f["spread"].items()
            },
            quiet=dict(packed(f["quiet"]), rows=rows, columns=columns),
        ),
    )
