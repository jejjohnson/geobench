"""The figures of tutorial 6.1, from the saved numbers. Nothing is computed here."""

import numpy as np
from drawing import HERE, draw, fit, reading
from fit_grid import CONFIG as GRID
from grid import CONFIG as SHARED

from geobench.tutorials.digits import thin


FIGURES = {
    "walls": "A row of boxes",
    "budget": "Where the gas is",
    "blob": "A leak on the grid, from above",
    "near": "How much of the gas the ground gets",
    "growing": "How wide the plume is",
    "front": "Two winds that meet",
}


if __name__ == "__main__":
    f, ppm = fit("grid"), SHARED["ppm"]
    with np.load(HERE / "fits/grid_maps.npz") as file:
        maps = dict(file)
    sizes = list(GRID["runs"])
    runs = {}
    for blob in GRID["blobs"]:
        for size in sizes:
            r = f[f"{blob}_{size}"]
            runs[f"{blob}_{size}"] = {k: thin(r[k]) for k in ("x", "ground", "says", "wide")} | dict(
                map=reading(maps[f"{blob}_{size}"] * ppm)
            )
    budget = f["one_25"]["budget"]
    w, front = f["changing"], f["front"]
    ahead = np.array(w["x"]) > 0
    draw(
        "boxes",
        "methane-boxes",
        FIGURES,
        dict(
            station=SHARED["station"],
            k=thin(f["k"]),
            calibrated=GRID["calibrated"],
            box=GRID["box"],
            runs=runs,
            budget=thin(budget),
            growing=thin({k: np.array(w[k])[ahead] for k in ("x", "wide", "briggs")}),
            front=dict(
                rule=GRID["front"],
                time=thin(front["time"][1:]),
                x=thin(front["x"]),
                ground=thin(np.array(front["ground"][1:]) * ppm),
                formula=thin(np.array(front["formula"]) * ppm),
                sides=[reading(m[::-1] * ppm) for m in maps["front_side"][1:]],
            ),
        ),
    )
