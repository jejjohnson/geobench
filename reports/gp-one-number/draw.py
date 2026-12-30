"""The figures of the page on the GP-LVM, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-one-number/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/lvm.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/lvm.mjs`).
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, rounded, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)
HERE = Path(__file__).parent
REPORTS = HERE.parent
BORROWED = {
    REPORTS / "gp-many-functions/many.js": ("range", "spaced", "choose"),
    REPORTS / "gp-two-coasts/graph.js": ("mix",),
    REPORTS / "gp-ozone-hole/ozone.js": ("halves",),
    REPORTS / "gp-red-tide/zoo.js": ("quiet",),
}
FIGURES = {
    "data": "300 temperature profiles south of Australia",
    "bend": "One curve through all profiles",
    "meaning": "What is the hidden number?",
    "spare": "Spare numbers are switched off",
    "top": "A profile from its top",
    "score": "Against 300 other profiles",
}


def table(rows):
    """Mean, smallest and largest over the draws of the profiles."""
    out = []
    for key in sorted({(r["way"], r["many"], r["numbers"]) for r in rows}):
        mine = [r for r in rows if (r["way"], r["many"], r["numbers"]) == key]
        over = {
            k: [r[k] for r in mine]
            for k in (
                "error",
                "inside",
                "nats",
                "wider",
                "nats_wider",
                "inside_wider",
                "seconds",
            )
        }
        out.append(
            dict(zip(("way", "many", "numbers"), key, strict=True))
            | {k: rounded([np.mean(v), min(v), max(v)], 4) for k, v in over.items()}
        )
    return out


def figure_data():
    one, sweep = (
        json.loads((HERE / f"fits/{n}.json").read_text()) for n in ("one", "sweep")
    )
    z = np.load(HERE / "fits/one.npz")
    rows = sweep["rows"]
    heavy = [
        [
            sorted(r["weight"], reverse=True)
            for r in rows
            if r["way"] == "bayes" and r["numbers"] == 5 and r["many"] == n
        ]
        for n in (30, 100, 300)
    ]
    near = (z["grid"] > z["mu1"].min() - 0.1) & (z["grid"] < z["mu1"].max() + 0.1)
    return dict(
        levels=z["levels"].tolist(), total=one["total"], colour=int(np.flatnonzero(z["levels"] == 500)[0]), noise=rounded(one["1"]["noise"], 3), draws=max(r["draw"] for r in rows) + 1,
        sea=dict(frame=CONFIG["frame"], land=json.loads((HERE / "data/land.json").read_text())),
        profiles=dict(lat=rounded(z["lat"], 2), lon=rounded(z["lon"], 2), day=rounded(z["day"] % 365.25, 0), height=rounded(z["height"], 3), celsius=rounded(z["celsius"], 2), x1=rounded(z["mu1"][:, 0], 3), sx1=rounded(np.sqrt(z["v1"][:, 0]), 3), x2=rounded(z["mu2"][:, 1], 3), sx2=rounded(np.sqrt(z["v2"][:, 1]), 3)),
        curve=dict(x=rounded(z["grid"][near], 3), y=rounded(z["curve"][near], 2), sd=rounded(z["curve_sd"][near], 2), straight=rounded(z["line"], 2)),
        weights=[dict(many=n, weight=rounded(np.mean([np.array(w) / w[0] for w in h], 0), 4)) for n, h in zip((30, 100, 300), heavy, strict=True)],
        fill=dict(steps=[{k: rounded(v, 3) for k, v in s.items()} for s in one["profile"]["steps"]], celsius=rounded(one["profile"]["celsius"], 2)),
        score=table(rows),
    )  # fmt: skip


if __name__ == "__main__":
    module = figure_module(
        REPORTS / "gp-four-forms/start.js", "gp_lvm.md", [HERE / "lvm.js"], BORROWED
    )
    print(
        write_figures(
            HERE / "html",
            "lvm",
            with_data(module, figure_data()),
            FIGURES,
            REPORTS / "gp-four-forms/start.css",
        )
    )
