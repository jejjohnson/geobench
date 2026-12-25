"""The figures of the page on preconditioned conjugate gradients, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-preconditioned-cg/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/cg.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/cg.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`
and `../gp-two-coasts/graph.js`.
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from model import HERE, around, ships, trend


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
COASTS = HERE.parent / "gp-two-coasts"
BORROWED = {KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb", "spot"), COASTS / "graph.js": ("mix", "onTheme", "scale")}
CROSSING = "642B20160806"  # 99 readings from 35° N, 54° W to 49° N, 14° W in August 2016
SEASONS = ((1, 2, 3), (7, 8, 9))
FIGURES = {
    "data": "The CO₂ in the North Atlantic, winter and summer",
    "steps": "Guess, check, correct on one crossing",
    "curves": "What the solver knows, and what it doesn't",
    "pivots": "The readings that say the most",
    "probes": "The log-determinant from random probes",
    "cost": "Memory and work against the number of readings",
    "result": "Twenty years in one solve",
    "hidden": "110 hidden cruises",
}


def pack(values, kind):
    return base64.b64encode(np.asarray(values, kind).tobytes()).decode()


def cells(sea, y, months):
    """The mean per cell of one degree, whole µatm; −128 where there is no reading."""
    rows = np.isin(sea.month, months)
    where = (np.floor(sea.lat[rows] - 35).astype(int).clip(0, 29) * 70 + np.floor(sea.lon[rows] + 70).astype(int).clip(0, 69)).astype(int)
    count, total = np.bincount(where, minlength=2100), np.bincount(where, y[rows], minlength=2100)
    return pack(np.where(count > 0, np.clip(total / np.maximum(count, 1), -120, 120), -128), np.int8)


def crossing(sea, y):
    with np.load(HERE / "data/hourly.npz") as file:
        rows = sea.cruise == list(file["names"]).index(CROSSING)
    x = sea.where[rows]
    way = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x[:, :3], axis=0), axis=1))]
    parts = dict(x=way.round(1), t=(x[:, 3] - x[0, 3]).round(3), y=y[rows].round(2), lon=sea.lon[rows].round(1), lat=sea.lat[rows].round(1))
    return {name: part.tolist() for name, part in parts.items()}


def cruises():
    """The typical error on each hidden cruise, for every way."""
    table = pd.read_csv(HERE / "fits/hidden.csv")
    off = table[["trend", "box_2", "alone", "all"]].sub(table["truth"], axis=0) ** 2
    each = np.sqrt(off.groupby(table["cruise"]).mean()).round(2).rename(columns={"box_2": "box"})
    return dict(n=table.groupby("cruise").size().tolist(), **{way: each[way].tolist() for way in each})


def figure_data():
    sea = ships()
    y = around(sea, trend(sea))
    one, y_one = sea.pick(sea.year == 2016), y[sea.year == 2016]
    explain, maps = np.load(HERE / "fits/explain.npz"), np.load(HERE / "fits/maps.npz")
    settings = json.loads((HERE / "fits/settings.json").read_text())["both"]["settings"]
    return dict(
        N=len(y_one), settings=list(settings.values()), land=json.loads((HERE / "data/land.json").read_text()),
        lon=pack(np.round((one.lon + 70) * 400), np.uint16), lat=pack(np.round((one.lat - 35) * 400), np.uint16),
        val=pack(np.clip(np.round(y_one), -127, 127), np.int8), month=pack(one.month, np.uint8), cells=[cells(sea, y, months) for months in SEASONS],
        R=explain["ranks"].tolist(), kappa=[float(f"{k:.3g}") for k in explain["kappa"]], piv=pack(explain["pivots"], np.int16),
        res=pack(np.nan_to_num(explain["residual"], nan=1e-9), np.float32), rms=pack(np.nan_to_num(explain["wrong"], nan=1e-9), np.float32),
        ld=float(explain["logdet"]), **{name: part.round(1).tolist() for name, part in zip(("plain", "p400", "p1600"), explain["probes"], strict=True)},
        sec=crossing(sea, y), maps={name: pack(np.round(maps[name] * 100), np.int16) for name in ("feb", "aug")}, hidden=cruises(),
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of three other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, names in BORROWED.items() for name in names)
    top = "// The figures of 'gp_cg.md': written by geobench's reports/gp-preconditioned-cg/draw.py.\n"
    mine = (HERE / "cg.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "cg.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
