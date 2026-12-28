"""The figures of the page on many starts, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-ringing-bay/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/tops.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/tops.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from
`../gp-many-functions/many.js`, `../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`.
"""

import json
from pathlib import Path

import numpy as np
from model import ARRIVAL, HIDDEN, SEEN, windows

from geobench.tutorials.figures import figure_module, pack, with_data, write_figures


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
    COASTS / "graph.js": ("mix", "onTheme"),
    OZONE / "ozone.js": ("halves",),
    TIDE / "zoo.js": ("quiet",),
    INTRO / "start.js": ("cholesky", "normals"),
}
WAYS = "best", "equal", "weighted"
FIGURES = {
    "data": "Three tsunamis in Monterey harbour",
    "period": "One period moves",
    "land": "Two periods move",
    "climbs": "Every start climbs",
    "tops": "How often a top is found, and how much it weighs",
    "next": "The next three hours",
    "chord": "The periods of all windows",
}


def figure_data():
    z, one = np.load(HERE / "data/harbour.npz"), np.load(HERE / "fits/one.npz")
    events, rows, k = [], [], 0
    for name, since in ARRIVAL.items():
        events.append(
            dict(
                name=name.capitalize(),
                arrival=since,
                y=pack(z[f"{name}_level"] - z[f"{name}_tide"], scale=10),
            )
        )
    for name in ARRIVAL:
        said, kept = (
            json.loads((HERE / f"fits/{name}.json").read_text()),
            np.load(HERE / f"fits/{name}.npz"),
        )
        for w in said:
            _, since, y, truth = windows()[k]
            order = sorted(range(len(w["tops"])), key=lambda i: -w["tops"][i]["top"])
            rank = {i: r for r, i in enumerate(order)}
            climb = kept[f"{k}_climb"]
            rows.append(
                dict(
                    event=name.capitalize(), since=round(since), y=pack(y, scale=10), truth=pack(truth, scale=10),
                    tops=[dict(n=q["starts"], lost=round(w["tops"][order[0]]["top"] - q["top"], 2), w=round(q["weight"], 4), p=np.round(q["period"], 1).tolist(), s=np.round(q["size"], 1).tolist()) for q in (w["tops"][i] for i in order)],
                    which=[rank[i] for i in kept[f"{k}_which"].tolist()],
                    climb=pack(np.maximum(climb - w["tops"][order[0]]["top"], -300), scale=20),
                    steps=climb.shape[1],
                    out={v: [pack(np.minimum(a, 600), scale=50) for a in kept[f"{k}_{v}"]] for v in WAYS},
                    one=pack(np.minimum(kept[f"{k}_tops"][kept[f"{k}_which"][:6]], 600), scale=50),
                    nats={v: round(w["nats"][v], 2) for v in WAYS},
                )
            )  # fmt: skip
            k += 1
    land = one["land"].max() - one["land"]
    return dict(
        seen=SEEN, hidden=HIDDEN, events=events, windows=rows,
        line=[one["periods"].round(2).tolist(), (-land[abs(np.log(one["periods"] / rows[0]["tops"][0]["p"][1])).argmin()]).round(2).tolist()],
        periods=one["periods"].round(2).tolist(), land=pack(np.floor(np.minimum(255, 5 * land)), "u1"),
        judge={v: round(float(np.mean([r["nats"][v] for r in rows])), 2) for v in WAYS},
    )  # fmt: skip


if __name__ == "__main__":
    module = with_data(
        figure_module(INTRO / "start.js", "gp_tops.md", [HERE / "starts.js"], BORROWED),
        figure_data(),
    )
    print(write_figures(HERE / "html", "tops", module, FIGURES, INTRO / "start.css"))
