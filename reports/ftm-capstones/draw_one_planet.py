"""The figures of tutorial 35.4, from the saved numbers. Nothing is computed here."""

import numpy as np
from figuring import REPORTS, draw, fit, pack, packed, thin


FIGURES = {
    "versions": "One year, 108 answers",
    "choose": "Make your own budget",
    "regions": "The budget by region",
    "stations": "Stations that nobody has seen",
    "blame": "Which choice moves which region?",
}
WORDS = {
    "boreal_america": "boreal America",
    "north_america": "North America",
    "tropical_america": "tropical America",
    "south_america": "south of S. America",
    "europe": "Europe",
    "russia": "Russia",
    "south_asia": "South Asia",
    "middle_east": "Middle East",
    "north_africa": "North Africa",
    "tropical_africa": "tropical Africa",
    "southern_africa": "southern Africa",
    "east_asia": "East Asia",
    "southeast_asia": "Southeast Asia",
    "australia": "Australia",
}


def coast():
    """The coasts of the world in tenths of a degree, a large number between lines."""
    lines = fit("coast", REPORTS / "ftm-around-the-planet/data")
    flat = [v for xy in lines for v in [*np.ravel(xy), 32000, 32000]]
    return pack(np.array(flat, float), scale=1.0)


def shown():
    d = fit("one_planet")
    names = [*WORDS, "rest", "wetlands", "world"]
    budget = {n: d["budget"][n] for n in names}
    s = d["stations"]
    miss, sd = np.array(s["miss"]), np.array(s["sd"])
    # what the mixture of all versions says of a hidden station: its middle and spread
    middle = miss.mean(0)
    wide = np.sqrt((sd**2).mean(0) + miss.var(0))
    order = np.argsort([a[0] for a in s["at"]])[::-1]
    return dict(
        words=[*WORDS.values(), "farms, fossil gas, waste", "wetlands", "the world"],
        factors={k: v for k, v in d["factors"].items()},
        versions=d["versions"],
        own=d["own"],
        budget=[
            thin(
                {
                    k: b[k]
                    for k in (
                        "found",
                        "sd",
                        "one",
                        "even",
                        "stacked",
                        "allowed",
                        "inside",
                        "between",
                        "maps",
                    )
                },
                4,
            )
            | dict(effect=thin(b["effect"], 5))
            for b in budget.values()
        ],
        stations=thin(
            [
                [
                    s["names"][k],
                    *s["at"][k],
                    miss[d["own"], k],
                    sd[d["own"], k],
                    middle[k],
                    wide[k],
                ]
                for k in order
            ],
            3,
        ),
        holds=thin(d["holds"], 3),
        levels=d["levels"],
        oh=thin(d["oh"], 1),
        allowed=d["allowed"],
        score=thin(d["score"], 3),
        coast=coast(),
        map=packed(np.array(d["map"], float), 1.0),
    )


if __name__ == "__main__":
    draw(
        "one_planet",
        "methane-one-planet",
        FIGURES,
        shown(),
        kit=[
            REPORTS / "ftm-planet-boxes/planet.js",
            REPORTS / "ftm-around-the-planet/world.js",
        ],
    )
