"""The figures of the page on sensor placement, from the saved runs. Nothing is fitted here.

    pixi run dvc repro reports/gp-reef-thermometers/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/sensors.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/sensors.mjs`). The figures where thermometers are placed compute the GP in the browser.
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
REEF, JUDGE = (read_settings(HERE / f"{name}.py") for name in ("reef", "judge"))
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-equatorial-waves/waves.js": ("unpack",),
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
    REPORTS / "gp-grid-holes/holes.js": ("mix", "picture", "legend", "repaint"),
}
FIGURES = {
    "summers": "Six warm months around the Great Barrier Reef",
    "spots": "Where should the next thermometer go?",
    "gains": "What each thermometer adds",
    "every": "Every way to place four thermometers",
    "errors": "How wrong the map is, for each rule",
    "maps": "A map from eight thermometers",
}


def figure_data():
    fits = json.loads((HERE / "fits/judged.json").read_text())
    s = next(
        row
        for row in json.loads((HERE / "fits/settings.json").read_text())["sea"]
        if row["smoothness"] == REEF["smoothness"]
    )
    with np.load(HERE / "fits/sea.npz") as file:
        at, reef, month, warmer = (file[k] for k in ("at", "reef", "month", "warmer"))
    with netcdf_file(HERE / "data/temperature.nc", mmap=False) as file:
        lat, lon = (
            np.array(file.variables[k][:], float) for k in ("latitude", "longitude")
        )
    lat, lon = lat[lat <= at[:, 0].max() + 1e-6], lon[lon >= at[:, 1].min() - 1e-6]
    cell = np.abs(lat[:, None] - at[:, 0]).argmin(0) * len(lon) + np.abs(
        lon[:, None] - at[:, 1]
    ).argmin(0)
    shown = [int(np.nonzero(month == np.datetime64(m))[0][0]) for m in CONFIG["months"]]
    steps, counts = CONFIG["steps"], JUDGE["wrong_count"]
    curve = lambda name: {
        k: [round(row[k], 4) for row in fits["rules"][name]] for k in ("reef", "sea")
    }
    band = np.quantile(np.array(fits["rules"]["random_reef"]), CONFIG["quantiles"], 0)
    return dict(
        sea=dict(
            nx=len(lon), ny=len(lat), north=float(lat[0]), west=float(lon[0]), step=float(lon[1] - lon[0]), reach=float(np.cos(np.radians(REEF["centre"][0]))), noise=REEF["thermometer"], size=s["size"], length=s["length"],
            cell=pack(cell, "u2"), reef=pack(reef, "u1"), warm=pack(np.clip(warmer[shown], -127 / steps, 127 / steps), "i1", scale=steps), steps=steps,
        ),
        months=[str(np.datetime64(m).astype(object).strftime("%b %Y")) for m in CONFIG["months"]],
        count=counts,
        places={k: fits["places"][k][:counts] for k in ("doubt", "sea", "reef")},
        shaky=rounded(REEF["thermometer"] * np.random.default_rng(CONFIG["seed"]).normal(size=(len(shown), counts)), 3),
        nats=dict(greedy=rounded(fits["nats"]["greedy"], 4)),
        every={k: v if k == "sets" else {a: rounded(b, 5) if a == "edge" else b for a, b in v.items()} for k, v in fits["every"].items()},
        curves=dict(counts=fits["counts"], **{k: curve(k) for k in ("doubt", "far", "sea", "reef")}, random_reef={k: dict(zip(("low", "middle", "high"), rounded(band[..., n], 4), strict=True)) for n, k in enumerate(("reef", "sea"))}),
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js",
        "gp_sensors.md",
        [HERE / "reef.js"],
        BORROWED,
    )
    print(
        write_figures(
            HERE / "html",
            "sensors",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
