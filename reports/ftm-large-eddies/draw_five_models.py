"""The figures of tutorial 6.4, from the saved numbers. Nothing is computed here."""

import json

import numpy as np
from drawing import HERE, draw, fit, reading
from fit_models import CONFIG as MODELS
from grid import CONFIG as SHARED

from geobench.tutorials.digits import thin


FIGURES = {
    "means": "The mean plume, by five models",
    "along": "The mean plume along the wind",
    "one": "One picture, and what a model says",
    "stops": "A leak that stops",
    "meadow": "Real gas over a meadow",
}
NAMES = ("plume", "particles", "grid")


if __name__ == "__main__":
    f, ppm = fit("models"), SHARED["ppm"]
    with np.load(HERE / "fits/models_maps.npz") as file:
        maps = dict(file)
    x, y = np.array(f["x"]), np.array(f["y"])
    row = slice(*np.flatnonzero(np.abs(y) <= 1250)[[0, -1]] + [0, 1])
    see = lambda m: reading(m[row] * ppm)
    ahead = (x > 0) & (x <= MODELS["band"][1])
    line = f["line"]
    closures = fit("closures")["scores"]
    # chapter 5 sent plumax's particles over the same meadow
    groups = json.loads((HERE / "../ftm-particles/fits/plain.json").read_text())["groups"]
    meadow = {n: {k: thin(closures[c][k]["middle"]) for k in ("day", "night")} for n, c in dict(plume="briggs", grid="similar").items()}
    meadow["particles"] = {k: thin(groups[k]["plumax"]["by_arc"]) for k in ("day", "night")}
    draw(
        "five_models",
        "methane-five-models",
        FIGURES,
        dict(
            station=SHARED["station"],
            sky=thin(f["sky"]),
            x=thin(x), y=thin(y[row]), steady=MODELS["steady"],
            means={n: see(maps[n]) for n in (*NAMES, "mean")},
            far=thin(x[ahead]),
            along={n: {k: thin(np.array(r[k])[ahead]) for k in ("wide", "axis", "ground")} for n, r in f["mean"].items()},
            puffs=[see(m) for m in maps["puffs"]],
            eddies=[see(m) for m in maps["eddies"]],
            line={n: thin(line[n]) for n in ("minutes", "plume", "puffs", "particles", "grid", "eddies")},
            at=MODELS["line"],
            meadow=meadow,
        ),
    )
