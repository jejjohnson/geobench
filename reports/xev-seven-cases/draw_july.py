"""The figures of tutorial 24.1, from the saved fits. Nothing is fitted here."""

import numpy as np
from cases import HERE, read
from panels import draw, grid, thin

from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


FIT = read_settings(HERE / "fit_july.py")
FIGURES = {
    "month": "July 2022, day by day",
    "record": "Every day, and the hottest week of each year",
    "climates": "The same week in other climates",
    "definitions": "Fifty ways to say how rare it was",
    "picked": "The rarest way, picked every year",
    "cells": "How rare the week was in each cell",
}


if __name__ == "__main__":
    fit = read("july")
    with np.load(HERE / "fits/july.npz") as f:
        kept = dict(f)
    with np.load(HERE.parent / "xev-iberia-space-maxima/data/days.npz") as f:
        latitude, longitude = f["latitude"], f["longitude"]
    c = fit["chosen"]
    # the page's own definition has a fit with more draws
    chosen = [list(FIT["sides"]).index(FIT["chosen"][0]), FIT["lengths"].index(FIT["chosen"][1])]
    fit["table"][chosen[0] * len(FIT["lengths"]) + chosen[1]] |= {k: c[k] for k in ("period", "degrees")}
    draw(
        "july_2022",
        "iberia-july-2022",
        FIGURES,
        dict(
            map=grid(latitude, longitude, "places"),
            days=fit["days"],
            daily=thin(fit["daily"], 3),
            away=pack(kept["away"], "i2"),
            series=pack(kept["series"], "i2", scale=100),
            years=fit["years"],
            globe=thin(fit["warming"], 3),
            top=thin(c["top"], 5),
            line=thin(c["line"], 5),
            height=thin(c["height"], 5),
            ahead=thin(fit["ahead"], 4),
            lengths=FIT["lengths"],
            areas=list(FIT["sides"]),
            table=[{k: thin(r[k], 4) for k in ("height", "rank", "period", "degrees")} for r in fit["table"]],
            chosen=chosen,
            picked=thin(fit["rarest"]["picked"], 3),
            fair=thin(fit["rarest"]["fair"], 3),
            period=pack(np.log10(np.clip(kept["period"], 1, 1e5)), "i2", scale=1000),
            rank=kept["rank"].astype(int).tolist(),
            height_here=pack(kept["height"], "i2", scale=10),
        ),
    )
