"""The figures of tutorial 24.2, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import draw, field, fit, gas
from fit_which import CONFIG
from make_cases import CONFIG as MADE
from which import CONFIG as SHARED

from geobench.tutorials.digits import thin


FIGURES = {
    "blame": "Turn the wind, and somebody else gets the blame",
    "cases": "Seven torn plumes",
    "share": "How often is the right site named?",
    "reliable": "Does a chance mean what it says?",
    "innocent": "When the leak is on no map",
}
WORDS = {
    "nearest": "nearest to the strongest gas",
    "upwind": "nearest upwind of it",
    "head": "nearest to the upwind end of the plume",
    "linear": "largest rate of the inversion",
    "chance": "best chance",
}
COLOURS = dict(nearest="f4", upwind="f4", head="f1", linear="f2", chance="f3")


if __name__ == "__main__":
    f = fit("which")
    share = f["share"] | dict(chance=f["rule"]["closed"]["on_map"])
    draw(
        "which",
        "methane-which-site",
        FIGURES,
        dict(
            field=field(),
            prior=SHARED["prior"],
            play=CONFIG["play"],
            pictures=sum(f["winds"]),
            away=MADE["nobody"],
            winds=f["winds"],
            share=thin(
                [
                    dict(words=w, value=share[k], colour=COLOURS[k])
                    for k, w in WORDS.items()
                ]
            ),
            byWind=thin(
                [
                    dict(words=WORDS[k], y=f["by_wind"][k], colour=COLOURS[k])
                    for k in ("nearest", "head", "linear", "chance")
                ]
            ),
            sure=CONFIG["sure"],
            innocent=thin([f["rule"][k]["innocent"] for k in ("closed", "chance")]),
            reliable=thin(
                [
                    dict(colour=c, **f["rule"][k]["reliable"])
                    for k, c in (("closed", "f1"), ("chance", "f3"))
                ]
            ),
            cases=[
                dict(
                    site=c["site"],
                    place=np.round(c["place"]).tolist(),
                    told=round(float(np.degrees(c["told_turn"])), 1),
                    seen=gas(c["seen"]),
                    nearest=c["nearest"],
                    linear=c["linear"],
                    chance=np.round(c["chance"], 4).tolist(),
                )
                for c in f["shown"]
            ],
        ),
    )
    print(share, f["rule"], f["by_wind"])
