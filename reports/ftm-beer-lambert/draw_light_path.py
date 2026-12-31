"""The figures of tutorial 8.3, from the saved numbers. Nothing is computed here.

pixi run dvc repro reports/ftm-beer-lambert/dvc.yaml:draw_light_path
"""

import json

import numpy as np
from figures import draw
from gas import HERE

from geobench.tutorials.figures import pack, rounded
from geobench.tutorials.settings import read_settings


FIGURES = {
    "path": "Down from the Sun and up to the satellite",
    "year": "The air mass through the year",
    "there": "The same plume, with and without the methane that is in the air anyway",
    "twice": "One plume, crossed twice",
    "shadows": "The plume that a satellite reads",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/path.json").read_text())
    own = read_settings(HERE / "fit_path.py")
    maps = dict(np.load(HERE / "fits/path.npz"))  # kg m-2, along the wind and across it
    most = max(m.max() for m in maps.values())
    every = slice(None, None, 4)
    draw(
        "light_path",
        "methane-light-path",
        FIGURES,
        dict(
            present=round(fit["present"], 8),
            ppm_m=fit["ppm_m"],
            plume=own["plume"],
            first=own["year"],
            slant=rounded(fit["slant"][every], 9),
            curve=rounded(fit["curve"][every], 7),
            year={place: rounded(suns, 1) for place, suns in fit["year"].items()},
            places=[own["names"][place] for place in fit["year"]],
            pixel=read_settings(HERE / "plume.py")["pixel"],
            heights=own["heights"],
            suns=own["suns"],
            seen=own["seen"],
            rows=[
                {n: r[n] for n in ("height", "sun", "area", "true_area")}
                | {n: round(r[n], 5) for n in ("mass", "top")}
                for r in fit["shadows"]
            ],
            most=float(most / fit["ppm_m"]),
            size=[maps["h5_true"].shape[0], maps["h5_true"].shape[1]],
            # turned, so that the wind blows up the picture and the Sun is on the right
            maps={n: pack(m.T / most, "u2", scale=65535) for n, m in maps.items()},
        ),
    )
