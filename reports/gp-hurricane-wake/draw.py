"""The figures of the page on SVGP and mini-batches, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-hurricane-wake/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/svgp.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/svgp.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`
and `../gp-two-coasts/graph.js`.
"""

import base64
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, with_data, write_figures
from geobench.tutorials.globe import equal_area_map
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
COASTS = HERE.parent / "gp-two-coasts"
BORROWED = {
    INTRO / "start.js": ("cholesky",),
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"),
    COASTS / "graph.js": ("mix", "onTheme", "scale"),
}
MIDDLE = CONFIG["middle"]
WAYS = ("mean", "running", "adam_0.003", "adam_0.01", "adam_0.03")
METHODS = ("grouped", "alone", "exact", "line")
FIGURES = {
    "data": "What the satellite saw",
    "batches": "A summary that grows batch by batch",
    "guesses": "One batch as a guess of the whole bound",
    "ways": "How fast the summary gets to the top",
    "settings": "Which settings each score likes best",
    "shared": "How far pixels share their error",
    "training": "The settings while we train",
    "cost": "The work for one step",
    "result": "The cold wake of Hurricane Lee",
    "buoys": "Six buoys that the GP never sees",
    "hidden": "Twelve holes that we cut",
}


def read(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def flat(lat, lon):
    """Degrees to km east and north of `MIDDLE`, on a flat map that keeps every area."""
    return equal_area_map(lat, lon, MIDDLE)


def packed(field, low, steps):
    """Steps of 1 / `steps` from `low`; 255 where there is nothing."""
    code = np.where(
        np.isfinite(field),
        np.clip(np.round((np.nan_to_num(field) - low) * steps), 0, 254),
        255,
    )
    return base64.b64encode(code.astype(np.uint8).tobytes()).decode()


def track():
    with (HERE / "data/track.csv").open() as file:
        rows = [
            (datetime.fromisoformat(r["ISO_TIME"]), float(r["LAT"]), float(r["LON"]))
            for r in csv.DictReader(file)
        ]
    rows = [
        ((t - datetime(2023, 9, 1)).total_seconds() / 86400, *flat(lat, lon))
        for t, lat, lon in rows
    ]
    return [
        [round(v, 2) for v in row]
        for row in rows
        if -1200 < row[1] < 1400 and -1100 < row[2] < 1200
    ]


def land():
    shapes = [
        flat(np.array(ring)[:, 1], np.array(ring)[:, 0]).round(1)
        for ring in json.loads((HERE / "data/land.json").read_text())
    ]
    return [
        shape.ravel().tolist()
        for shape in shapes
        if len(shape) > 3 and np.abs(shape).min(0).max() < 1400
    ]


def steps_of_the_page():
    said = read("explain")
    best = said["uncollapsed_at_best"]
    guesses = dict(
        whole=best,
        rows=[
            {k: r[k] for k in ("size", "mean", "sd", "plain", "sample")}
            for r in said["guesses"]
        ],
    )
    ways = dict(
        rows={
            name: [
                [r["step"], round(best - r["bound"], 3)]
                for r in said["ways"][name]["rows"]
            ]
            for name in WAYS
        }
    )
    exact, *rows = said["fitted"]
    fitted = dict(
        exact=exact["settings"],
        rows=[
            dict(
                places=r["places"],
                gap=round(exact["score"] - r["score"], 2),
                settings=r["settings"],
            )
            for r in rows
        ],
    )
    return dict(scan=said["scan"], guesses=guesses, ways=ways, fitted=fitted)


def pixels_share():
    said = read("shared")
    near = [[round(r["km"], 1), round(r["correlation"], 3)] for r in said["far"]]
    hours = [[r["hours"] / 24, round(r["correlation"], 3)] for r in said["later"]]
    nights = [
        [r["nights"], round(r["correlation"], 3)]
        for r in said["nights"]
        if r["nights"] < 10
    ]
    return dict(reach=said["reach"], far=near, hours=hours, nights=nights)


def trained():
    slim = lambda t: dict(
        step=t["step"],
        miss=round(t["miss"], 4),
        settings=[round(v, 4) for v in t["settings"]],
    )
    return {
        name: dict(trace=[slim(t) for t in run["trace"]])
        for name, run in read("fit")["runs"].items()
    }


def result(maps):
    said, out = read("wake"), dict(maps={}, rows={})
    for kind in ("grouped", "alone"):
        out["maps"][kind] = dict(
            mean=[packed(m, 24, 30) for m in maps[f"{kind}_mean"]],
            bar=[packed(b, 0, 200) for b in maps[f"{kind}_bar"]],
        )
        out["rows"][kind] = [
            dict(night=r["night"])
            | {k: round(r[k] / 1e6, 4) for k in ("low", "middle", "high")}
            for r in said[kind]
        ]
    out["top"] = float(
        np.ceil(max(r["high"] for rows in out["rows"].values() for r in rows) * 4) / 4
    )
    return out


def buoys(said):
    places, out = said["places"], []
    for name, (lat, lon) in places.items():
        x, y = flat(lat, lon).round(1).tolist()
        rows = [
            dict(
                night=r["night"],
                water=round(r["water"], 2),
                guess=round(r["water"] + r["grouped"][0], 2),
                bar=round(r["grouped"][1], 3),
                cloudy=r["cloudy"],
            )
            for r in said["rows"]
            if r["buoy"] == name
        ]
        out.append(dict(name=name, lat=lat, lon=lon, x=x, y=y, rows=rows))
    return out


def figure_data():
    maps, hidden, wet = np.load(HERE / "fits/maps.npz"), read("hidden"), read("wake")
    holes = hidden["holes"]
    return dict(
        N=read("fit")["readings"], seen=[packed(m, 24, 30) for m in maps["seen"]], nights=wet["nights"], land=land(), track=track(),
        buoys=buoys(hidden["buoys"]), shared=pixels_share(), training=trained(), exact=hidden["buoys"]["exact_settings"], result=result(maps),
        hidden=dict(holes=holes["holes"], by={way: np.round(holes["by_hole"][way], 3).tolist() for way in METHODS}), **steps_of_the_page(),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_svgp.md", [HERE / "wake.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "svgp", module, FIGURES, INTRO / "start.css"))
