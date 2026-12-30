"""The figures of the page on Bayesian optimisation, from the saved runs. Nothing is run or fitted here.

    pixi run dvc repro reports/gp-sea-floor/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/bayes_opt.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/bayes_opt.mjs`). The loops along the trench are computed in the browser, on tables of runs.
"""

import json
from pathlib import Path

import numpy as np
from scipy.io import netcdf_file

from geobench.tutorials.figures import (
    figure_module,
    pack,
    rounded,
    with_data,
    write_figures,
)
from geobench.tutorials.settings import read_settings


HERE = Path(__file__).parent
CONFIG = read_settings(__file__)
USE, FAULT, SEARCH, MISFIT = (
    read_settings(HERE / f"{name}.py") for name in ("use", "fault", "search", "misfit")
)
EVERY = read_settings(HERE / "ocean.py")["every"]  # s, between two levels of a run
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-four-forms/start.js": ("cholesky", "forward"),
    REPORTS / "gp-equatorial-waves/waves.js": ("unpack",),
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-grid-holes/holes.js": ("mix", "picture", "legend", "repaint"),
}
FIGURES = {
    "film": "The tsunami of 29 July 2025 in the simulator",
    "waves": "The first wave at eight recorders, measured and simulated",
    "trench": "Choosing the next run, for one unknown",
    "plane": "Choosing the next run, for two unknowns",
    "race": "How fast each rule finds the source",
    "answer": "Where the sea floor went up",
    "ahead": "The first wave at recorders that were not used",
}


def is_sea(lat, lon):
    """Whether the sea floor is below the sea level at the points of a grid."""
    with netcdf_file(HERE / "data/etopo.nc", mmap=False) as file:
        height, rows, columns = (
            np.array(file.variables[k][:], float)
            for k in ("altitude", "latitude", "longitude")
        )
    return (
        height[np.abs(rows[:, None] - lat).argmin(0)][
            :, np.abs(columns[:, None] - lon).argmin(0)
        ]
        < 0
    )


def loaded(name):
    with np.load(HERE / f"fits/{name}.npz") as file:
        return {k: file[k] for k in file.files}


def recorders(film):
    """The windows of the recorders, measured and in the two runs, without their means [cm]."""
    raw, out = np.load(HERE / "data/recorders.npz"), []
    for r, (name, (start, end)) in enumerate(MISFIT["windows"].items()):
        hours = np.arange(np.ceil(start * 60), end * 60) / 60
        level = lambda h, v: rounded(
            (lambda y: y - y.mean())(np.interp(hours, h, v)), 2
        )
        runs = [
            level(np.arange(len(w)) * EVERY / 3600 * (1 + slower), 100 * slip * w[:, r])
            for w, (_, slip, slower) in zip(film["waves"], film["said"], strict=True)
        ]
        place = raw["place"][list(raw["station"]).index(str(name))]
        out.append(
            dict(
                name=str(name),
                place=[float(place[0]), float(place[1] % 360)],
                start=float(hours[0]),
                measured=level(raw[f"hours_{name}"], raw[f"height_{name}"]),
                runs=runs,
            )
        )
    return dict(recorders=out, said=rounded(film["said"], 4))


def figure_data():
    film, tables, race = loaded("film"), loaded("tables"), loaded("race")
    use = json.loads((HERE / "fits/use.json").read_text())
    level, scale = film["level"], CONFIG["steps"]
    close, step = USE["close"], USE["close"]["step"]
    (ny, nx), (south, _), (west, _) = film["up"].shape, close["lat"], close["lon"]
    along, across = tables["along"], tables["across"]
    best = np.minimum.accumulate(race["said"][..., 0], 2)[:, :, SEARCH["first"] - 1 :]
    curves = {
        str(rule): dict(
            zip(
                ("low", "middle", "high"),
                rounded(np.quantile(best[:, k], CONFIG["quantiles"], 0), 4),
                strict=True,
            )
        )
        for k, rule in enumerate(race["rule"])
    }
    cell = float(film["lat"][1] - film["lat"][0])
    everything = use["again"]
    return dict(
        film=dict(
            shape=level.shape, level=pack(np.clip(level, -127 / scale, 127 / scale), "i1", scale=scale), sea=pack(is_sea(film["lat"], film["lon"]), "u1"), scale=scale, minutes=film["minutes"].tolist(),
            south=float(film["lat"][0] - cell / 2), west=float(film["lon"][0] - cell / 2), step=cell, rectangle=rounded(everything[0]["corners"], 3), quake=FAULT["hypocentre"],
        ),
        waves=recorders(film),
        line=dict(along=rounded(tables["line_source"][:, 0], 1), share=rounded(tables["line_said"][:, 0], 4), settings=use["small"]["line"], first=CONFIG["line_first"]),
        plane=dict(along=rounded(along, 1), across=rounded(across, 1), share=rounded(tables["plane_said"][:, 0], 4), settings=use["small"]["plane"], first=[int(a + len(along) * b) for a, b in CONFIG["plane_first"]]),
        race=dict(runs=SEARCH["runs"], least=float(race["said"][..., 0].min()), **curves),
        answer=dict(
            up=pack(film["up"], "i2", scale=1000), sea=pack(is_sea(south + (np.arange(ny) + 0.5) * step, west + (np.arange(nx) + 0.5) * step), "u1"), nx=nx, ny=ny, south=south, west=west, step=step, quake=FAULT["hypocentre"],
            corners=rounded([row["corners"] for row in everything], 3), without=[row["without"] for row in everything[1:]], rows=[{k: rounded(row[k], 2) for k in ("source", "slip", "magnitude")} for row in everything],
        ),
        ahead=[dict(name=name, where=CONFIG["where"][int(name)], start=one["hours"][0], step=float(np.round(np.diff(one["hours"]).mean(), 9)), measured=rounded(np.array(one["measured"]) - np.mean(one["measured"]), 2), runs=[rounded(np.array(r) - np.mean(r), 2) for r in one["runs"]]) for name, one in use["ahead"].items()],
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "gp_bayes_opt.md",
        [HERE / "floor.js"],
        BORROWED,
    )
    print(
        write_figures(
            HERE / "html",
            "bayes_opt",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
