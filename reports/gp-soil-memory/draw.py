"""The figures of the page on priors in three fast forms, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-soil-memory/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/soil_memory.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/soil_memory.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from
`../gp-many-functions/many.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`.
The records from white noise are computed in the browser.
"""

import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
INTRO, KUROSHIO, OZONE, TIDE = (
    HERE.parent / name
    for name in ("gp-four-forms", "gp-many-functions", "gp-ozone-hole", "gp-red-tide")
)
BORROWED = {
    KUROSHIO / "many.js": ("range", "spaced", "choose"),
    OZONE / "ozone.js": ("halves",),
    TIDE / "zoo.js": ("quiet",),
}
WAYS = "walk", "centred", "white"
PRIOR = dict(
    mean=(30.0, 10.0),
    size=(np.log10(7.0), 0.7 / np.log(10)),
    memory=(np.log10(15.0), 1 / np.log(10)),
)  # as in model.py, which needs JAX
RANGES = dict(
    mean=(14.0, 40.0),
    size=(np.log10(4.5), np.log10(30.0)),
    memory=(np.log10(2.5), np.log10(110.0)),
)
FIRST, DAYS = 90, 183  # 1 April, and the days until 30 September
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


def source():
    """The module without its numbers: the tools of four other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    names = {file: names for file, names in BORROWED.items()} | {
        INTRO / "start.js": ("cholesky", "normals")
    }
    borrowed = "\n".join(
        re.search(
            rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M
        )[0]
        for file, wanted in names.items()
        for name in wanted
    )
    top = "// The figures of 'gp_soil_memory.md': written by geobench's reports/gp-soil-memory/draw.py.\n"
    mine = (HERE / "memory.js").read_text(encoding="utf-8")
    return "\n".join(
        [
            top + "const DATA = JSON.parse(`__DATA__`);",
            palette,
            tools,
            borrowed,
            mine,
            intro[intro.index("export default") :],
        ]
    )


if __name__ == "__main__":
    shell = re.search(
        r'^PAGE = """(.*?)"""$',
        (INTRO / "draw.py").read_text(encoding="utf-8"),
        re.S | re.M,
    )[1]
    module = source().replace(
        "__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False)
    )
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "soil_memory.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title,
            css=style,
            script=module.replace("export default", "const figures ="),
            model=json.dumps([["figure", name], ["alt", title]]),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
