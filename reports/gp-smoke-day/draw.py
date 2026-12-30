"""The figures of the page on expectation propagation, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-smoke-day/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/ep.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/ep.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`,
`../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`. The single report and the single
count of birds are computed in the browser.
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE, TIDE = (
    HERE.parent / name
    for name in (
        "gp-four-forms",
        "gp-many-functions",
        "gp-two-coasts",
        "gp-ozone-hole",
        "gp-red-tide",
    )
)
BORROWED = {
    KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"),
    COASTS / "graph.js": ("mix", "onTheme", "scale"),
    OZONE / "ozone.js": ("halves",),
    TIDE / "zoo.js": ("quiet", "gam", "pdf", "cdf"),
}
GULLS = CONFIG["gulls"]
FIGURES = {
    "data": "How far one could see",
    "one": "One report taken out and put back",
    "gap": "Against the exact answer",
    "settle": "Round after round",
    "settings": "Four numbers for the evidence",
    "nodes": "A count between two nodes",
    "signed": "Sites with a negative precision",
    "map": "Where one can't see 3 miles",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def spot(lat, lon):
    return dict(
        lat=pack((np.asarray(lat) - 42) * 1e3, np.int16),
        lon=pack((np.asarray(lon) + 75) * 1e3, np.int16),
    )


def histogram(values, edges):
    return (np.histogram(values, edges)[0] / len(values)).round(4).tolist()


def figure_data():
    said, saved, ships, told = (
        load("maps"),
        np.load(HERE / "fits/maps.npz"),
        np.load(HERE / "fits/others.npz"),
        np.load(HERE / "fits/told.npz"),
    )
    scale = np.unique(told["miles"][np.isfinite(told["miles"])])
    code = np.where(
        np.isfinite(told["miles"]),
        np.searchsorted(scale, np.nan_to_num(told["miles"])),
        -1,
    )
    lines = json.loads((HERE / "data/land.json").read_text())
    kinds = {}
    for kind in ("full", "yes_no"):
        s = {
            k.removeprefix(kind + "_"): saved[k]
            for k in saved.files
            if k.startswith(kind + "_")
        }
        edges = np.linspace(90, 400, 63) * 1e3
        ways = ("exact", "laplace", "ep")
        kinds[kind] = dict(
            **{k: said[kind][k] for k in ("mean", "size", "km", "sigma", "path")},
            off={w: pack(1000 * (s[w] - s["exact"]), np.int16) for w in ways[1:]},
            sd={
                w: pack(1000 * s[f"{w}_sd"] / s["exact_sd"], np.int16) for w in ways[1:]
            },
            middle=pack(1000 * s["exact"], np.int16),
            low={w: pack(1000 * s[f"{w}_low"], np.int16) for w in ways},
            cells={w: pack(100 * s[f"low_{w}"], np.int8) for w in ways},
            area=dict(
                edges=edges.tolist(),
                v={w: histogram(s[f"area_{w}"], edges) for w in ways},
                said=said[kind]["area"],
            ),
        )
    along = {
        k: [
            {a: round(b, 3) for a, b in r.items() if a not in ("moved", "error")}
            for r in rows
        ]
        for k, rows in said["along"].items()
        if k != "full_sigma"
    }
    gulls = next(
        r
        for r in json.loads(
            (HERE.parent / "gp-winter-birds/fits/surveys.json").read_text()
        )
        if (r["cruise"], r["kind"]) == GULLS
    )
    nodes, weights = np.polynomial.hermite_e.hermegauss(40)
    where = saved["high"]
    return dict(
        lines={k: [np.round(piece, 2).tolist() for piece in v] for k, v in lines.items()},
        told=dict(**spot(told["lat"], told["lon"]), hour=told["hour"].tolist(), scale=scale.tolist(), code=pack(code, np.int8)),
        main=dict(**spot(saved["lat"], saved["lon"]), kind=np.where(np.isinf(where), 0, np.where(saved["miles"] < 3, 1, 2)).tolist(), miles=saved["miles"].round(3).tolist()),
        land=spot(*saved["land"].T), total=said["area"], kinds=kinds, along=along,
        gulls=dict(mean=gulls["mean"], size=gulls["size"], extra=gulls["extra"], nodes=nodes.round(6).tolist(), weights=np.log(weights / weights.sum()).round(6).tolist()),
        ships=dict(**{k: ships[k].round(4).tolist() for k in ("y", "exact", "clamp_mean", "free_mean", "free_precision", "clamp_precision")}, scale=load("others")["ships"]["scale"]),
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_ep.md", [HERE / "ep.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "ep", module, FIGURES, INTRO / "start.css"))
