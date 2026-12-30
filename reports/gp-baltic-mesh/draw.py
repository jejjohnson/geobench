"""The figures of the page on the mesh, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-baltic-mesh/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/spde.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/spde.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`
and `../gp-two-coasts/graph.js`.
"""

import json

import hide
import numpy as np
import pandas as pd
from model import HERE, casts, cells, matern, mesh

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
COASTS = HERE.parent / "gp-two-coasts"
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb", "spot"),
    COASTS / "graph.js": ("mix", "onTheme", "scale"),
}
CORNER, STEP, ACROSS = (
    CONFIG["corner"],
    CONFIG["step"],
    CONFIG["across"],
)  # km and cells: the squares of the readings
FIGURES = {
    "data": "The casts, and the triangles",
    "equation": "Noise in, a Matérn field out",
    "triangle": "One reading in its triangle",
    "neighbours": "Who has a say in one node",
    "size": "How large may a triangle be?",
    "edge": "The end of a mesh",
    "shore": "Over land, and through the water",
    "even": "The prior between two coasts",
    "cost": "Memory against the number of readings",
    "result": "The salinity at the surface",
    "hidden": "47 hidden circles",
}


def shares(correlation):
    return pack(np.clip(250 * correlation, 0, 250), np.uint8)


def readings():
    """The casts as a mean per square of 8 km, the salinity in sevenths."""
    places, salt, _ = casts()
    column, row = (((places[:, k] - CORNER[k]) // STEP).astype(int) for k in (0, 1))
    cell, of, count = np.unique(
        row * ACROSS + column, return_inverse=True, return_counts=True
    )
    mean = np.bincount(of, salt) / count
    return dict(
        N=len(salt),
        cx=pack(cell % ACROSS, np.uint8),
        cy=pack(cell // ACROSS, np.uint8),
        cv=pack(np.clip(7 * mean, 0, 255), np.uint8),
    )


def circles():
    """The typical error in each hidden circle, for three ways."""
    table = pd.read_csv(HERE / "fits/hidden.csv")
    table["square"] = (table["said"] - table["truth"]) ** 2
    each = np.sqrt(table.pivot_table(index="circle", columns="model", values="square"))
    about = (
        table[table["model"] == "water"]
        .groupby("circle")
        .agg(n=("x", "size"), truth=("truth", "mean"))
    )
    about["x"], about["y"] = hide.centres(cells(casts()[0]).middle)[about.index].T
    about = about.join(each[["nearest", "straight", "water"]]).round(
        {"x": 0, "y": 0, "truth": 1, "nearest": 2, "straight": 2, "water": 2}
    )
    return about.to_dict("records")


def figure_data():
    explain = json.loads((HERE / "fits/explain.json").read_text())
    held, maps = np.load(HERE / "fits/explain.npz"), np.load(HERE / "fits/maps.npz")
    meshes = {name: mesh(name) for name in ("40", "20", "12")}
    sizes = explain["sizes"]
    drawn = {
        name: dict(
            v=pack(one.nodes * 20, np.int16),
            t=pack(one.corners, np.uint16),
            n=len(one.nodes),
            m=len(one.corners),
            fill=sizes[name]["in_factor"],
        )
        for name, one in meshes.items()
    }
    short = lambda row: {
        key: (round(value, 4) if isinstance(value, float) else value)
        for key, value in row.items()
    }
    patch = [
        short(row)
        | dict(kernel=[None if v is None else round(v, 4) for v in row["kernel"]])
        for row in explain["patch"]
    ]
    places = {
        name: dict(i=i, c=shares(held[f"from_{name}"]))
        for name, i in explain["sources"].items()
    }
    gotland = places.pop("gotland")
    return dict(
        **readings(), land=json.loads((HERE / "data/land.json").read_text()), mesh=drawn, spread=pack(held["spread"] * 50, np.uint8), src=places,
        near=gotland | dict(j=explain["row"]["nodes"], q=[round(w, 4) for w in explain["row"]["weights"]]),
        k1=matern(0.05 * np.arange(121), np.sqrt(8)).round(4).tolist(), patch=patch, readings=explain["on_the_patch"]["casts"],
        matern=[None if v is None else round(v, 4) for v in explain["matern"]], side=[round(v, 3) for v in explain["side"]], corner=[round(v, 3) for v in explain["corner"]],
        big=dict(fill=sizes["6"]["in_factor"]), map=dict(mean=pack(100 * maps["mean"], np.int16), sd=pack(100 * maps["sd"], np.int16)), hidden=circles(),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_spde.md", [HERE / "mesh.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "spde", module, FIGURES, INTRO / "start.css"))
