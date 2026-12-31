"""The figures of tutorial 21.4, from the saved fit. Nothing is fitted here.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:draw_burned
"""

import json

import numpy as np
from fires import HERE, Land
from fit_marks import CONFIG as FIT, LINE
from maps import Country, dots, show

from geobench.tutorials.figures import pack, rounded


FIGURES = {
    "record": "Every large fire, and the few that carry the area",
    "laws": "Four laws for the burned area",
    "ways": "Where do fires grow?",
    "two": "A map of fires and a map of hectares",
    "watch": "What a tenth of the land catches",
    "sums": "The burned area of each summer, from the others",
    "alike": "Are neighbours alike?",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/marks.json").read_text())
    maps = np.load(HERE / "fits/marks.npz")
    land = Land()
    place = Country(land)
    fires = land.fires
    large = fires[fires.area > LINE].sort_values("area", ascending=False)
    show(
        "burned",
        "xev_burned.md",
        "portugal-burned-area",
        FIGURES,
        dict(
            country=place.data(),
            fires=dots(large[["x", "y"]]),
            area=pack(large.area, "u2"),
            when=pack(large.year, "u2"),
            line=LINE,
            record=fit["record"],
            curves=fit["curves"],
            scores={
                k: {f: v[f] for f in ("one", "places", "gain", "expected")}
                for k, v in fit["scores"].items()
            },
            passing=fit["passing"],
            names=fit["names"],
            ways={
                k: {f: rounded(v, 4) for f, v in w.items()}
                for k, w in fit["ways"].items()
            },
            rate=pack(100 * place.mean(maps["rate"]), "u2", scale=100),
            hectares=pack(
                100 * place.mean(maps["rate"] * maps["size"]), "u2", scale=10
            ),
            guard={
                k: {f: v[-1] for f, v in w.items()} for k, w in fit["guard"].items()
            },
            guarded=fit["guarded"],
            sums=fit["sums"],
            inside=fit["inside"],
            bySummer=fit["by_summer"],
            alike=fit["alike"],
            days=FIT["days"],
        ),
    )
