"""The figures of tutorial 24.3, from the saved numbers. Nothing is computed here."""

import json

import numpy as np
from drawing import HERE, draw, field, fit, gas

from geobench.tutorials.digits import thin


FIGURES = {
    "kinds": "Some kinds of site leak more often",
    "product": "The wind times the map",
    "score": "What the map is worth",
    "switches": "A switch for each of eight neighbours",
}
WORDS = {
    "map": "the map alone",
    "head": "nearest to the upwind end of the plume",
    "flat": "the wind alone, all sites alike",
    "turned": "the wind, and a map that is wrong",
    "kinds": "the wind and the map",
}
COLOURS = dict(map="f4", head="f4", flat="f2", turned="f1", kinds="f3")


if __name__ == "__main__":
    f, made = fit("prior"), json.loads((HERE / "data/field.json").read_text())
    s = f["shown"]
    draw(
        "prior",
        "methane-site-map",
        FIGURES,
        dict(
            field=field(),
            there=made["there"],
            leaking=made["leaking"],
            count=f["count"],
            shown=dict(
                site=s["site"],
                told=round(float(np.degrees(s["told"][0])), 1),
                seen=gas(s["seen"]),
                flat=thin(s["flat"]),
            ),
            score=thin(
                [
                    dict(words=w, value=f["ways"][k]["right"], colour=COLOURS[k])
                    for k, w in WORDS.items()
                ]
            ),
            sweep=thin(f["sweep"]),
            switches=thin(f["switches"]),
        ),
    )
