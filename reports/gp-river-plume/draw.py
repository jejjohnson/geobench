"""The figures of the page on FITC and VFE, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-river-plume/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/fitc_vfe.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/fitc_vfe.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from
`../gp-many-functions/many.js`, `../gp-two-coasts/graph.js` and `../gp-ozone-hole/ozone.js`. The two figures on one line are computed in the browser.
"""

import datetime as dt
import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE = (
    HERE.parent / name
    for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts", "gp-ozone-hole")
)
BORROWED = {
    INTRO / "start.js": ("cholesky", "forward"),
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"),
    COASTS / "graph.js": ("mix", "onTheme", "scale"),
    OZONE / "ozone.js": ("halves",),
}
MAIN = CONFIG["main"]  # the page's window, the 2nd of September
FIRST = dt.date(*CONFIG["first"])
GAP = CONFIG["gap"]  # days between two passes
FIGURES = {
    "data": "The plume in nine days of readings",
    "strip": "The same places with two meanings",
    "peak": "Where each score has its peak",
    "gap": "How far from the exact score",
    "noise": "The noise that each score finds",
    "move": "The places on the move",
    "windows": "Eight windows of 2024",
    "maps": "The maps",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def whole_numbers(values, scale=1.0):
    return np.round(np.asarray(values) * scale)


def cells():
    """Every cell of 25 km in the nine days, with its pass."""
    with np.load(HERE / "data/salinity.npz") as file:
        t = file["day"] - (FIRST - dt.date(2024, 1, 1)).days
        keep = (t >= 0) & (t < 9)
        lon, lat, salinity, up = (
            file[name][keep].astype(float) for name in ("lon", "lat", "salinity", "up")
        )
    t = t[keep]
    order = np.argsort(t)
    number = np.r_[0, np.cumsum(np.diff(t[order]) > GAP)]
    names = [
        dict(
            day=round(float(t[order][number == k].mean()), 2),
            up=bool(up[order][number == k].mean() > 0.5),
            n=int((number == k).sum()),
        )
        for k in range(number[-1] + 1)
    ]
    east, north = (
        (lon[order] + 60) * 111.2 * np.cos(np.radians(9.5)),
        (lat[order] - 2) * 111.2,
    )
    value = np.clip(whole_numbers(salinity[order] - 28, 20), 0, 255)
    return dict(
        x=pack(whole_numbers(east), np.int16),
        y=pack(whole_numbers(north), np.int16),
        v=pack(value, np.uint8),
        **{"pass": pack(number, np.uint8)},
        passes=names,
    )


def places():
    said = load("places")
    rows = [
        dict(way=row["way"], M=row["M"], fixed=round(row["fixed"]["score"], 1), noise=round(row["fitted"]["noise"], 3), north=round(row["fitted"]["north"]), off=round(row["fitted"]["off"], 3))
        for row in said["rows"] if row["way"] != "subset"
    ]  # fmt: skip
    return {
        name: round(said["exact"][name], 3)
        for name in ("score", "noise", "north", "bar")
    }, rows


def moving():
    rows = {row["way"]: row for row in load("move")["rows"]}
    return dict(
        at={w: r["at"] for w, r in rows.items()},
        noise={w: np.round(r["noise_path"], 4).tolist() for w, r in rows.items()},
        score={w: np.round(r["score_path"], 1).tolist() for w, r in rows.items()},
    )


def eight():
    exact, cross, fits = load("settings"), load("crossings")["rows"], load("windows")
    out = []
    for w, (one, pair) in enumerate(zip(exact, cross, strict=True)):
        mine = {row["way"]: row for row in fits if row["window"] == w}
        day = dt.date.fromisoformat(one["first"])
        out.append(dict(
            name=f"{day.day} {day:%b}", exact=round(one["noise"], 3), cross=round(pair["noise"], 3), vfe=round(mine["vfe"]["noise"], 3), fitc=round(mine["fitc"]["noise"], 3),
            vfe_moved=round(mine["vfe"]["moved"]["noise"], 3), fitc_moved=round(mine["fitc"]["moved"]["noise"], 4),
        ))  # fmt: skip
    return out


def pictures():
    said, saved = load("maps"), np.load(HERE / "fits/maps.npz")
    names = tuple(said["maps"])
    return dict(
        x=pack(whole_numbers(saved["new"][:, 0]), np.int16), y=pack(whole_numbers(saved["new"][:, 1]), np.int16),
        mean={name: pack(whole_numbers(saved[f"{name}_mean"], 100), np.int16) for name in names},
        sd={name: pack(np.clip(whole_numbers(saved[f"{name}_sd"], 100), 0, 255), np.uint8) for name in names},
        said={name: {k: round(v, 3) for k, v in row.items()} for name, row in said["maps"].items()},
    )  # fmt: skip


def figure_data():
    exact, rows = places()
    line = load("maps")["line"]
    setting = load("settings")[MAIN]
    return dict(
        land=json.loads((HERE / "data/land.json").read_text()), cells=cells(), line=dict(km=line["km"], y=line["y"]), set={name: setting[name] for name in ("size", "north", "noise")},
        exact=exact, places=rows, cross=round(load("crossings")["rows"][MAIN]["noise"], 3), move=moving(), windows=eight(), maps=pictures(),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_fitc_vfe.md", [HERE / "river.js"], BORROWED
        ),
        figure_data(),
    )
    print(
        write_figures(HERE / "html", "fitc_vfe", module, FIGURES, INTRO / "start.css")
    )
