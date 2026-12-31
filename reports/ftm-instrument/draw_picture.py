"""The figures of tutorial 10.2, from the saved numbers of `fit_picture.py`."""

import json
from pathlib import Path

import numpy as np
from panels import draw, thin
from satellites import CONFIG as SKY
from satellites import COLUMN

from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).resolve().parent
CONFIG = read_settings(HERE / "picture.py")
FIGURES = {
    "chain": "From the plume to the picture",
    "blurs": "Blur: the peak falls, the sum stays",
    "places": "Where the leak sits in its pixel",
    "sizes": "Which pixel size is best?",
    "releases": "How many leaks are seen",
}

if __name__ == "__main__":
    fit = json.loads((HERE / "fits/picture.json").read_text())
    ground = np.load(HERE / "data/desert.npy")
    release = read_settings(HERE / "fit_mappers.py")["release"]
    mappers = json.loads((HERE / "fits/mappers.json").read_text())
    draw(
        "blur_pixels_noise",
        "methane-camera",
        FIGURES,
        dict(
            ground=pack(ground, "u1", scale=200),
            shape=list(ground.shape),
            camera={k: CONFIG[k] for k in ("step", "leak", "wind", "plume", "source", "blur", "pixel")},
            noise=float(CONFIG["noise"] * 1e-3 / SKY["background"] * SKY["ppb"]),
            column=COLUMN,
            ppb=SKY["ppb"],
            loss=CONFIG["loss"],
            published=dict(half=release["q50"], spread=mappers["spread"]),
            **{k: thin(fit[k], 6) for k in ("steps", "blurs", "sizes", "places", "releases")},
        ),
    )
