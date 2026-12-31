"""The figures of tutorial 21.1, from the saved fit. Nothing is fitted here.

pixi run dvc repro reports/xev-portugal-fires/dvc.yaml:draw_randomness
"""

import json

from fires import HERE, Land
from fit_randomness import CONFIG as FIT
from maps import Country, dots, show

from geobench.tutorials.figures import pack, rounded


FIGURES = {
    "record": "A summer of fires, and the neighbours of one",
    "guess": "Which map made these fires?",
    "curves": "K, L and g of the fires",
    "recipes": "Four patterns with a known recipe",
    "summers": "Every summer against the map of the others",
}


if __name__ == "__main__":
    fit = json.loads((HERE / "fits/randomness.json").read_text())
    land = Land()
    place, year = Country(land), land.fires.year == FIT["year"]
    fires = land.fires[year]
    past = land.smooth(land.counts(land.fires[~year]), fit["width"]) * land.area
    thinner = lambda v: rounded(v, 2)
    show(
        "randomness",
        "xev_randomness.md",
        "portugal-fire-pattern",
        FIGURES,
        dict(
            country=place.data(),
            fires=dots(fires[["x", "y"]]),
            even=pack(place.total(land.area), "u2", scale=100),
            past=pack(place.total(past), "u2", scale=2e6),
            n=fit["fires"],
            area=fit["area"],
            others=fit["others"],
            r=fit["r"],
            k=rounded(fit["k"], 1),
            lifted=thinner(fit["lifted"]),
            g=thinner(fit["g"]),
            nulls={
                k: dict(
                    mean=thinner(v["mean"]),
                    band=[thinner(b) for b in v["band"]],
                    g=[thinner(b) for b in v["g"]],
                )
                for k, v in fit["nulls"].items()
            },
            once=thinner(fit["spots"]["lifted"]),
            examples={
                k: dict(places=dots(v["places"]), lifted=thinner(v["lifted"]))
                for k, v in fit["examples"].items()
            },
            alarms=fit["alarms"],
            tests=fit["tests"],
            edges=FIT["rings"],
            bySummer={
                k: dict(
                    fires=v["fires"], past=thinner(v["past"]), even=thinner(v["even"])
                )
                for k, v in fit["by_summer"].items()
            },
            year=str(FIT["year"]),
        ),
    )
