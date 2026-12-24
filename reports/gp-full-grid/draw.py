"""The figures of the page on a full grid, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-full-grid/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/grid.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/grid.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from model import HERE, SPARE, readings


INTRO = HERE.parent / "gp-four-forms"
FIGURES = {
    "data": "Eleven thermometers through one El Niño",
    "product": "A big matrix made of two small ones",
    "sweep": "One side at a time",
    "patterns": "One pattern from each side",
    "field": "The upper 200 m on every day",
    "dial": "The score against the memory",
    "hidden": "Hide a thermometer",
    "hole": "One missing reading breaks the product",
    "silent": "The silent thermometer, filled in",
}
PATTERN_DAYS = 2  # every second day is enough to draw a pattern


def pack(values, scale=1):
    """Whole numbers in base64: `values` times `scale`."""
    whole = np.round(np.asarray(values, float) * scale)
    assert np.abs(whole).max() < 2**15
    return base64.b64encode(whole.astype(np.int16).tobytes()).decode()


def rounded(values, digits):
    return np.round(np.asarray(values, float), digits).tolist()


def rms(values):
    return round(float(np.sqrt(np.mean(np.square(values)))), 3)


def figure_data():
    table, depths = readings()
    with np.load(HERE / "fits/map.npz") as saved:
        fit = {key: saved[key] for key in saved.files}
    hidden = pd.read_csv(HERE / "fits/hidden.csv")
    # one error bar per depth is enough to draw: it hardly changes from day to day
    assert np.ptp(fit["sd"], axis=0).max() < 0.05
    thermometers = [
        dict(
            depth=int(depth),
            guess=pack(part["guess"], 100),
            sd=round(part["sd"].median(), 3),
            error=rms(part["guess"] - part["truth"]),
            neighbours=rms(part["neighbours"] - part["truth"]),
        )
        for depth, part in hidden[hidden["hidden"] == "depth"].groupby("depth_m")
    ]
    fit_part, volume, score, slope = fit["curve"].T
    return dict(
        days=len(table), depth=depths.astype(int).tolist(),
        T=pack(np.where(np.isnan(table), -9.99, table).T, 100),
        patterns=dict(width=len(table) // PATTERN_DAYS, time=pack(fit["in_time"][::PATTERN_DAYS].T, 10000), depth=rounded(fit["in_depth"], 4), depths=depths[depths != SPARE].astype(int).tolist(),
            gammaT=rounded(fit["gamma_t"][: fit["in_time"].shape[1]], 4), gammaS=rounded(fit["gamma_s"], 5)),
        map=dict(depth=fit["depth"].tolist(), mean=pack(fit["mean"], 100), sd=rounded(np.median(fit["sd"], axis=0), 3)),
        dial=dict(memory=rounded(fit["memory"], 3), fit=rounded(fit_part, 2), volume=rounded(volume, 2), score=rounded(score, 2), slope=rounded(slope, 2)),
        hidden=thermometers,
        silent=dict(day=fit["silent"].tolist(), mean=rounded(fit["fill"], 3), sd=rounded(fit["fill_sd"], 3)),
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    top = "// The figures of 'gp_grid.md': written by geobench's reports/gp-full-grid/draw.py.\n"
    mine = (HERE / "grid.js").read_text(encoding="utf-8")
    return "\n".join(
        [
            top + "const DATA = JSON.parse(`__DATA__`);",
            colours,
            tools,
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
        "__DATA__", json.dumps(figure_data(), separators=(",", ":"))
    )
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "grid.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(
            title=title,
            css=style,
            script=module.replace("export default", "const figures ="),
            model=json.dumps([["figure", name], ["alt", title]]),
        )
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
