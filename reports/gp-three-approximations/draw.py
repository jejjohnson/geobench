"""The figures of the three approximations, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-three-approximations/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/approx.mjs`, the module with every figure
that pyrox's pages load (`docs/gp/figures/approx.mjs`). The small tools that draw a slider, a plot or
a legend, and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
INTRO = HERE.parent / "gp-four-forms"
SATELLITES = ("c2n", "h2b", "j3n", "s3a", "s3b", "s6a-lr", "swon")
PASS = (
    "c2n",
    8,
)  # the pass of the one-dimensional figure: 42 readings, from the lowest to the highest sea
FIGURES = {
    "tracks": ("tracks", "Ten days of seven satellites", None),
    "cuts": ("cuts", "Where each approximation cuts", None),
    "exact": ("exact", "The exact map", None),
    "solver": ("ways", "Approximate the solver", "solver"),
    "model": ("ways", "Approximate the model", "model"),
    "posterior": ("ways", "Approximate the posterior", "posterior"),
    "neighbours": ("neighbours", "Who a place listens to", None),
    "strip": ("strip", "The same buoys, with two meanings", None),
    "flag": ("flag", "A report that is not a number", None),
    "clock": ("clock", "When is it worth it", None),
}


def pack(values, scale, kind=np.int16):
    """Whole numbers in base64: `values` times `scale`."""
    return base64.b64encode(
        np.round(np.asarray(values, float) * scale).astype(kind).tobytes()
    ).decode()


def errors(maps, exact):
    """Each map as its difference from the exact one, in 8 bits, and the size of that difference."""
    found = []
    for wrong in np.asarray(maps, float) - exact:
        step = max(np.abs(wrong).max() / 127, 1e-6)
        found.append(
            dict(
                e=pack(wrong, 1 / step, np.int8),
                s=float(f"{step:.4g}"),
                off=round(float(np.sqrt(np.mean(wrong**2))), 4),
            )
        )
    return found


def figure_data():
    with np.load(HERE / "fits/maps.npz") as saved:
        fit = {key: saved[key] for key in saved.files}
    times, exact, x = pd.read_csv(HERE / "data/times.csv"), fit["exact"], fit["x"]
    here = (fit["satellite"] == PASS[0]) & (fit["track"] == PASS[1])
    start = x[here][0]
    ways = dict(
        solver=dict(words="Steps of the solver", knows="What the solver knows", start="ready", first=4, at=fit["steps"].tolist())
        | {name: errors(fit[f"{name}_maps"], exact) for name in ("plain", "ready")}
        | {f"{name}Left": [float(f"{v:.3g}") for v in fit[f"{name}_residual"][:81]] for name in ("plain", "ready")},
        model=dict(words="Neighbours", knows="What the method knows", first=3, at=fit["neighbours"].tolist(), maps=errors(fit["near_maps"], exact), score=fit["near_score"].round(1).tolist()),
        posterior=dict(words="Buoys", knows="What the method knows", first=2, at=fit["buoy_counts"].tolist(), maps=errors(fit["vfe_maps"], exact), score=fit["vfe_score"].round(1).tolist(),
            spread=fit["vfe_sd"].mean(1).round(2).tolist(), buoys=fit["buoys"][:400].tolist()),
    )  # fmt: skip
    return dict(
        x=pack(x[:, 0], 10), y=pack(x[:, 1], 10), day=pack(x[:, 2], 1000), height=pack(fit["y"], 100),
        sat=pack([SATELLITES.index(s) for s in fit["satellite"]], 1, np.uint8),
        exact=pack(exact, 100), spread=pack(fit["exact_sd"], 100), score=round(float(fit["score"]), 2), ways=ways,
        **{"pass": dict(x=np.hypot(*(x[here][:, :2] - start[:2]).T).round(1).tolist(), y=fit["y"][here].round(2).tolist())},
        times={way: rows[["readings", "seconds"]].to_numpy().tolist() for way, rows in times.groupby("way", sort=False)},
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    solves = "\n".join(
        re.search(rf"^{start}.*$", intro, re.M)[0]
        for start in (r"function cholesky\(", "const forward")
    )
    render = intro[intro.index("export default") :].replace(
        'model.get("solved")', 'model.get("way")'
    )
    top = "// The figures of the 'gp_approx*.md' pages: written by geobench's reports/gp-three-approximations/draw.py.\n"
    mine = (HERE / "approx.js").read_text(encoding="utf-8")
    return "\n".join(
        [
            top + "const DATA = JSON.parse(`__DATA__`);",
            colours,
            tools + solves,
            mine,
            render,
        ]
    )


if __name__ == "__main__":
    shell = re.search(
        r'^PAGE = """(.*?)"""$',
        (INTRO / "draw.py").read_text(encoding="utf-8"),
        re.S | re.M,
    )[1]
    data, blank = figure_data(), source()

    def module(shown):
        return blank.replace("__DATA__", json.dumps(shown, separators=(",", ":")))

    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "approx.mjs").write_text(module(data), encoding="utf-8")
    for name, (figure, title, way) in FIGURES.items():
        model = json.dumps([["figure", figure], ["alt", title], ["way", way]])
        script = module(
            data
            | {
                "ways": {
                    key: value for key, value in data["ways"].items() if key == way
                }
            }
        )  # no file carries the rest
        page = shell.format(
            title=title,
            css=style,
            script=script.replace("export default", "const figures ="),
            model=model,
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
