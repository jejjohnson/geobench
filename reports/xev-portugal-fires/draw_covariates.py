"""The figures of tutorial 21.2, from the saved fit. Nothing is fitted here.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:draw_covariates
"""

import json

import numpy as np
from fires import HERE, Land
from fit_covariates import CONFIG as FIT
from maps import Country, dots, show

from geobench.tutorials.figures import pack, rounded


FIGURES = {
    "land": "The land, and where the fires were",
    "response": "Fires along one feature",
    "slopes": "What each feature does, and how sure that is",
    "scores": "Hidden summers and hidden squares",
    "boxes": "Expected and counted, square by square",
    "clumps": "Is the clumping explained?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/covariates.json").read_text())
    land = Land()
    place = Country(land)
    table = land.table
    raw = dict(
        people=table.people / land.area,
        trees=table.trees,
        steep=table.rough,
        height=table.height,
        crops=100 * table.crops,
    )
    fires = land.fires[land.fires.year == FIT["year"]]
    rate = np.exp(np.load(HERE / "fits/covariates.npy"))
    show(
        "covariates",
        "xev_covariates.md",
        "portugal-fire-drivers",
        FIGURES,
        dict(
            country=place.data(),
            fires=dots(fires[["x", "y"]]),
            year=str(FIT["year"]),
            raw={k: pack(place.mean(v.to_numpy()), "f4") for k, v in raw.items()},
            rate=pack(100 * place.mean(rate), "u2", scale=100),
            names=fit["names"],
            bins=fit["bins"],
            slope=rounded(fit["slope"], 3),
            sd={k: rounded(v, 4) for k, v in fit["sd"].items()},
            times=fit["times"],
            scores=fit["scores"],
            lead=fit["lead"],
            widths=[f"{km:g}" for km in FIT["widths"]],
            hidden=[f"{km:g}" for km in FIT["hidden"]],
            test=fit["test"],
            boxes={
                k: fit["boxes"][k]
                for k in ("x", "y", "seen", "model", "many", "inside", "chance")
            },
            side=FIT["boxes"],
            least=FIT["least"],
            k=fit["k"],
        ),
    )
