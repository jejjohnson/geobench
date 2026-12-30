"""The figures of the page on uncertain inputs, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-lost-raft/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/raft.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/raft.mjs`). The front of the second figure is made up and computed in the browser.
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("unpack", "range", "spaced", "choose"),
    REPORTS / "gp-two-coasts/graph.js": ("mix",),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}
FIGURES = {
    "data": "The sea off Newfoundland in June 2012, and the buoys",
    "front": "A place with an error bar, next to a front",
    "way": "Where is the raft?",
    "warm": "How warm is the water there?",
    "parts": "Where the variance comes from",
    "score": "Against the buoys",
}
WAYS = "exact", "line", "points", "particles"


def table(rows):
    """Means over all losses, for each day after."""
    out = []
    for k in sorted({r["k"] for r in rows}):
        mine = [r for r in rows if r["k"] == k]
        mean = lambda f: float(np.mean([f(r) for r in mine]))
        t = dict(
            k=k,
            cases=len(mine),
            place_var=mean(lambda r: r["place_var"]),
            map_var=mean(lambda r: r["map_var"]),
            last_error=mean(lambda r: (r["last"] - r["celsius"]) ** 2) ** 0.5,
        )
        for w in WAYS:
            t |= {
                f"{w}_place": mean(lambda r: r[f"{w}_place"]),
                f"{w}_in": mean(lambda r: r[f"{w}_in"]),
            }
        for w in ("known", "exact", "particles"):
            t |= {
                f"{w}_nats": mean(lambda r: r[f"{w}_nats"]),
                f"{w}_error": mean(lambda r: (r[f"{w}_mean"] - r["celsius"]) ** 2)
                ** 0.5,
            }
        out.append({key: round(v, 4) for key, v in t.items()})
    return out


def figure_data():
    fit, every, one = (
        json.loads((HERE / f"fits/{n}.json").read_text())
        for n in ("settings", "drift", "one")
    )
    z = np.load(HERE / "fits/one.npz")
    maps, buoys = np.load(HERE / "data/maps.npz"), np.load(HERE / "data/buoys.npz")
    n = CONFIG["cells"]
    day = CONFIG["day"]
    water = np.where(maps["water"][day] == -32768, np.nan, maps["water"][day] / 100.0)
    small = water.reshape(water.shape[0] // n, n, water.shape[1] // n, n).mean((1, 3))
    tracks = []
    for name in np.unique(buoys["name"]):
        k = buoys["name"] == name
        cut = np.flatnonzero(np.diff(buoys["day"][k]) > 3) + 1
        tracks += [
            [a.round(2).tolist(), b.round(2).tolist()]
            for a, b in zip(
                np.split(buoys["lon"][k], cut),
                np.split(buoys["lat"][k], cut),
                strict=True,
            )
            if len(a) > 1
        ]
    near = z["water"]
    shown = CONFIG["shown"]
    cells = lambda S: [
        [round(float(v), 1) for v in (s[0, 0], s[0, 1], s[1, 1])] for s in S
    ]
    return dict(
        cold=CONFIG["cold"], home=z["home"].round(2).tolist(), reading=round(fit["reading"], 3),
        sea=dict(water=pack(small, "i1", scale=5, missing=-128), nx=small.shape[1], ny=small.shape[0], frame=CONFIG["frame"], land=json.loads((HERE / "data/land.json").read_text()), tracks=tracks, buoys=len(np.unique(buoys["name"])), low=float(np.nanmin(near[0])), high=float(np.nanmax(near[0]))),
        near=dict(
            water=pack(near, "i1", scale=5, missing=-128), nx=near.shape[2], ny=near.shape[1], dx=float(np.diff(z["east"]).mean()), dy=float(np.diff(z["north"]).mean()), x0=float(z["east"][0] - np.diff(z["east"]).mean() / 2), y0=float(z["north"][0] - np.diff(z["north"]).mean() / 2),
            before=z["before"].round(1).tolist(), truth=z["truth"].round(1).tolist(), shown=shown, cloud=pack(z["cloud"][:, :shown], "i2", scale=10), warm=pack(z["warm"][:, :shown], "i2", scale=100), warm_var=pack(z["warm_var"][:, :shown], "i2", scale=1000),
            **{w: dict(m=z[f"{w}_m"].round(1).tolist(), S=cells(z[f"{w}_S"])) for w in WAYS[:3]},
        ),
        rows=[{k: round(v, 4) for k, v in r.items() if isinstance(v, float)} for r in one["rows"]], table=table(every["rows"]),
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js", "gp_raft.md", [HERE / "raft.js"], BORROWED
    )
    print(
        write_figures(
            HERE / "html",
            "raft",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
