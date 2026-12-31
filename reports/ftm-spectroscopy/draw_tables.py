"""The figures of tutorial 7.2, from the saved numbers of `fit_shapes.py` and `fit_tables.py`."""

import json

import numpy as np
from panels import HERE, draw, thin

from geobench.tutorials.figures import pack
from geobench.tutorials.settings import read_settings


SHAPES = read_settings(HERE / "fit_shapes.py")
TABLES = read_settings(HERE / "fit_tables.py")
GRID = read_settings(HERE / "fit_lines.py")
CONFIG = read_settings(__file__)
FIGURES = {
    "shape": "Speed and collisions, one shape",
    "without": "The light, with and without each of the two",
    "steps": "How fine must the grid be?",
    "table": "One colour of the table",
    "knots": "How many pressures and temperatures?",
    "whole": "What five gases take from the light",
}

if __name__ == "__main__":
    shapes, tables, lines = (
        json.loads((HERE / f"fits/{n}.json").read_text())
        for n in ("shapes", "tables", "lines")
    )
    light, takes = np.load(HERE / "fits/shapes.npz"), np.load(HERE / "fits/tables.npz")
    low, high = CONFIG["zoom"]
    a, b = (round((v - SHAPES["stretch"][0]) / SHAPES["fine"]) for v in (low, high))
    star, width = lines["records"][0], lines["width"]
    mean = lambda v: v.reshape(-1, CONFIG["mean"]).mean(1)
    page = takes["slice_sigma"]
    draw(
        "voigt_tables",
        "methane-tables",
        FIGURES,
        dict(
            line=dict(
                nu=float(star[3:15]), gamma=float(star[35:40]), n=float(star[55:59])
            ),
            air=dict(lnp=thin(-np.log(width["p"])), z=thin(width["height"])),
            shown=SHAPES["shown"],
            parts={
                k: pack(mean(light[v]), "u1", scale=250)
                for k, v in dict(
                    both="shown", collisions="still", speed="alone"
                ).items()
            },
            kinds=thin(shapes["kinds"]),
            fine=dict(
                low=low, step=SHAPES["fine"], depth=pack(light["depth"][a:b], "f4")
            ),
            path=shapes["path"],
            lost=thin(shapes["lost"], 5),
            steps=[thin(s, 5) for s in shapes["steps"]],
            page=dict(
                low=round(float(takes["slice_nu"][0]), 2),
                step=0.01,
                pressure=thin(tables["grid"]["pressure"]),
                temperature=tables["grid"]["temperature"],
                sigma=pack(np.log10(page), "i2", scale=1000),
            ),
            knots=thin(tables["knots"]),
            shelves=thin(tables["shelves"]),
            window=dict(low=4000.0, step=TABLES["mean"]),
            takes={g: pack(takes[g], "u1", scale=250) for g in TABLES["gases"]},
        ),
    )
