"""The figures of the page on stochastic dual descent. Nothing is solved here but the small strip at 87° E.

    pixi run dvc repro reports/gp-ship-lane/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/sdd.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/sdd.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`).
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).resolve().parent
INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
}
FIGURES = {
    "data": "A month of NO₂ east of Sri Lanka",
    "rows": "What one step has to look at",
    "valleys": "Two bowls with the same lowest point",
    "descend": "A cut across the lane, solved in two ways",
    "tricks": "Momentum, averages and long steps",
    "patterns": "Which patterns are done first",
    "race": "Who has a good map first",
    "lane": "The lane, and where its middle is",
}
EAST, NORTH = CONFIG["east"], CONFIG["north"]  # km in a degree, as in model.py
HIDDEN, DAY = CONFIG["hidden"], CONFIG["day"]
STRIP, GROUPS = (
    CONFIG["strip"],
    CONFIG["groups"],
)  # ° E, and the means from south to north that the browser solves for


def squares(table):
    """Means in squares of 0.1°, row by row from the south."""
    cell = ((table[:, 1] - 84) * 10).astype(int) + 60 * ((table[:, 2] - 4) * 10).astype(
        int
    )
    n = np.bincount(cell, minlength=2400)
    return np.where(
        n > 0, np.bincount(cell, table[:, 3], 2400) / np.maximum(n, 1), np.nan
    )


def strip(seen, theta):
    """150 means of the pixels within 15 km of 87° E, and the eigenvalues of their A with the readings in its patterns."""
    near = seen[np.abs(seen[:, 1] - STRIP) * EAST < 15]
    step = 4 * NORTH / GROUPS
    group = ((near[:, 2] - 4) * NORTH / step).astype(int)
    y = np.bincount(group, near[:, 3], GROUPS) / np.bincount(group, minlength=GROUPS)
    x = (np.arange(GROUPS) + 0.5) * step
    s = np.sqrt(3) * np.abs(x[:, None] - x) / theta["reach"]
    lam, Q = np.linalg.eigh(theta["size"] ** 2 * (1 + s) * np.exp(-s) + np.eye(GROUPS))
    part = np.abs(Q.T @ (y - y.mean()))
    return np.round(np.c_[x, y], 2).tolist(), [
        [round(float(a), 4), round(float(b), 3)]
        for a, b in zip(lam[::-1], part[::-1], strict=True)
    ]


def figure_data():
    def read(name):
        return json.loads((HERE / "fits" / name).read_text())

    settings, answers = read("settings.json"), read("answers.json")
    table = np.load(HERE / "data/no2.npy").astype(float)
    seen = table[~np.isin(table[:, 0], HIDDEN)]
    mean = settings["mean"]
    assert len(seen) == settings["readings"]  # the same hidden days as in model.py
    means, eig = strip(seen, settings["month"])
    maps, run = (
        np.load(HERE / "fits/maps_days.npz"),
        np.load(HERE / "fits/lane_days.npz"),
    )
    race = {}
    for which in ("month", "days"):
        one = read(f"race_{which}.json")
        rows = {
            name: [row for row in one["rows"] if row["method"] == name]
            for name in ("descent", "prepared", "plain")
        }
        race[which] = {
            name: {
                k: [float(f"{row[k]:.4g}") for row in each] for k in ("off", "hidden")
            }
            for name, each in rows.items()
        }
        final = np.load(HERE / f"fits/maps_{which}.npz")["prepared_30"]
        race[which] |= dict(flat=one["flat"], start=float(np.sqrt(np.mean(final**2))))
        if which == "month":
            seconds = float(np.median([row["seconds"] for row in rows["descent"][1:]]))
    longitudes = (84 + np.arange(0.25, 6, 0.25)).tolist()
    at = 2400 + 221 * longitudes.index(STRIP)
    cut = np.concatenate(
        [run["best"][None, at : at + 221], run["samples"][:, at : at + 221]]
    )
    return dict(
        readings=len(seen), month=pack(100 * squares(seen), missing=-32768), day=pack(100 * squares(seen[seen[:, 0] == DAY]), missing=-32768), strip=means, eig=eig,
        land=json.loads((HERE / "data/land.json").read_text()), month_settings=settings["month"], race=race,
        maps={passes: pack(100 * (maps[f"descent_{passes}"] + mean), missing=-32768) for passes in ("1", "5", "30")}, cut=pack(100 * (cut + mean), missing=-32768),
        answer=dict(lon=longitudes, middle={k: np.round(v, 1).tolist() for k, v in answers["days"]["lane"]["middle"].items()}),
    ) | {"pass": round(seconds, 1)}  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_sdd.md", [HERE / "lane.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "sdd", module, FIGURES, INTRO / "start.css"))
