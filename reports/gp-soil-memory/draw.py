"""The figures of the page on priors in three fast forms, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-soil-memory/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/fast_priors.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/fast_priors.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from
`../gp-many-functions/many.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`.
The records from white noise are computed in the browser.
"""

import json
from pathlib import Path

import numpy as np

from geobench.tutorials.figures import figure_module, with_data, write_figures
from geobench.tutorials.settings import read_settings


CONFIG = read_settings(__file__)


HERE = Path(__file__).parent
INTRO, KUROSHIO, OZONE, TIDE = (
    HERE.parent / name
    for name in ("gp-four-forms", "gp-many-functions", "gp-ozone-hole", "gp-red-tide")
)
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
    OZONE / "ozone.js": ("halves",),
    TIDE / "zoo.js": ("quiet",),
    INTRO / "start.js": ("cholesky", "normals"),
}
WAYS = "walk", "centred", "white"
# as in model.py, which needs JAX; size and memory on a scale of powers of ten
PRIOR = {
    k: (m, s) if k == "mean" else (np.log10(m), s / np.log(10))
    for k, (m, s) in CONFIG["prior"].items()
}
RANGES = {
    k: r if k == "mean" else tuple(np.log10(r)) for k, r in CONFIG["ranges"].items()
}
FIRST, DAYS = (
    CONFIG["first"],
    CONFIG["days"],
)  # 1 April, and the days until 30 September
FIGURES = {
    "data": "Water in the soil, and the rain",
    "noise": "The same noise, another memory",
    "price": "What a gradient costs",
    "settings": "The settings, from three forms",
    "chains": "A noise that nobody told them",
    "left": "What is left of today",
}


def bump(x, middle, sd):
    return np.exp(-0.5 * ((x - middle) / sd) ** 2) / sd / np.sqrt(2 * np.pi)


def figure_data():
    said, z, soil, price = (
        json.loads((HERE / "fits/ways.json").read_text()),
        np.load(HERE / "fits/ways.npz"),
        np.load(HERE / "data/soil.npz"),
        json.loads((HERE / "fits/price.json").read_text()),
    )
    season = {
        str(d): [None if np.isnan(v) else round(float(v), 1) for v in m[FIRST:][:DAYS]]
        for d, m in zip(soil["depths"], soil["moisture"], strict=True)
    }
    settings = {}
    for name, (low, high) in RANGES.items():
        at = np.linspace(low, high, 70)
        settings[name] = dict(
            at=at.round(4).tolist(), prior=bump(at, *PRIOR[name]).round(4).tolist()
        )
        for way in WAYS:
            x = np.asarray(z[f"{way}_known_{name}"], float).ravel()
            x = x if name == "mean" else np.log10(x)
            settings[name][way] = (
                bump(at[:, None], x, 0.9 * x.std() * len(x) ** -0.2)
                .mean(1)
                .round(4)
                .tolist()
            )
        settings[name]["top"] = max(max(settings[name][w]) for w in WAYS)
    runs = {"walk": "depth_10", "centred": "centred_free"}
    chains = {
        w: np.log10(z[f"{r}_noise"][:, :200]).round(2).tolist() for w, r in runs.items()
    }
    chains |= dict(
        draws=200,
        r_hat={w: said[r]["r_hat"]["noise"] for w, r in runs.items()},
        ess={w: said[r]["ess"]["noise"] for w, r in runs.items()},
    )
    ahead = {
        str(d): [
            dict(h=int(h)) | {k: round(v, 3) for k, v in q.items()}
            for h, q in said[f"depth_{d}"]["ahead"].items()
        ]
        for d in soil["depths"]
    }
    return dict(
        season=season,
        rain=np.nan_to_num(soil["rain"][FIRST:][:DAYS]).tolist(),
        price={
            w: [[r["days"], round(r["ms"], 3)] for r in q] for w, q in price.items()
        },
        settings=settings,
        chains=chains,
        ahead=ahead,
    )


if __name__ == "__main__":
    module = with_data(
        figure_module(
            INTRO / "start.js", "gp_fast_priors.md", [HERE / "memory.js"], BORROWED
        ),
        figure_data(),
    )
    print(
        write_figures(
            HERE / "html", "fast_priors", module, FIGURES, INTRO / "start.css"
        )
    )
