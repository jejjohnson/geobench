"""The figures of the page on two coasts. Nothing is fitted here: the maps of 18 June 2013 use the saved settings.

    pixi run dvc repro reports/gp-two-coasts/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/graph.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/graph.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`).
"""

import base64
import json
import re

import fit
import numpy as np
import pandas as pd

import model


HERE = model.HERE
INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("unpack", "range", "spaced", "choose", "rgb")  # of many.js
FIGURES = {
    "data": "Two seas on the night of 18 June 2013",
    "reach": "What one reading says about the rest of the sea",
    "twice": "A tiny sea, written in four ways",
    "patterns": "The patterns that fit into this sea",
    "cut": "The variance that the first patterns keep",
    "cost": "What a score costs",
    "result": "The map by water, and by the straight distance",
    "section": "Across the peninsula at 28.5° N",
    "hidden": "Hide readings, and predict them",
}
SHOWN = 60  # patterns in the figures
LINE, MISSING = 28.5, -9999  # ° N; a node without a reading


def pack(values):
    return base64.b64encode(np.ascontiguousarray(values).tobytes()).decode()


def hundredths(values):
    return pack(np.where(np.isfinite(values), np.round(100 * np.nan_to_num(values)), MISSING).astype(np.int16))


def pixels(night, k):
    """A byte a pixel, north at the top: 0 not seen, 1 to 250 a temperature, 255 land."""
    sst = night.sst[k]
    warm = np.clip(np.round((np.nan_to_num(sst, nan=14) - 14) * 15), 1, 250)
    byte = np.where(night.land, 255, np.where(np.isfinite(sst), warm, 0)).astype(np.uint8)
    return byte if night.y[0, 0] > night.y[-1, 0] else byte[::-1]


def figure_data():
    night, sea, side, readings = fit.load()
    k = list(night.use).index("page")
    seen, y = readings[k]
    settings = json.loads((HERE / "fits/settings.json").read_text())
    every = np.arange(len(sea.cell))
    page = {}
    for name in ("water", "straight", "two"):
        one = settings[name]
        said = model.predict(name, sea, side, None, seen, y, (one["reach"], one["size"], one["noise"]), every)
        page |= {name: hundredths(said.mean), f"{name}_sd": hundredths(said.sd)}
    lam, U = np.linalg.eigh(sea.L.toarray())
    U = U[:, :SHOWN]
    U = U * np.where(U[np.argmax(sea.xy[:, 1] * (sea.xy[:, 0] > 400))] < 0, -1, 1)  # above zero at the head of the Gulf
    field = np.full(len(every), np.nan)
    field[seen] = y
    row = int((LINE - model.SOUTH) * model.KM // sea.h)
    west = np.flatnonzero((sea.cell // sea.shape[1] == row) & (side == 0))
    times = pd.read_csv(HERE / "fits/times.csv")
    hidden = json.loads((HERE / "fits/hidden.json").read_text())
    return dict(
        nx=sea.shape[1], ny=sea.shape[0], h=sea.h, missing=MISSING, keep=pack(sea.cell.astype(np.int16)), y=hundredths(field),
        lam=pack(np.maximum(lam, 0).astype(np.float32)), U=pack(np.round(U / np.abs(U).max(0) * 127).astype(np.int8).T),
        px=pack(pixels(night, k)), pw=night.land.shape[1], ph=night.land.shape[0],
        facts=dict(seen=int(np.isfinite(night.sst[k]).sum()), water=int((~night.land).sum()), links=len(sea.links), readings=len(seen)),
        page=page, line=row, coast=int(west[-1]), kept=[settings[f"patterns_{share:g}"]["count"] for share in fit.SHARES],
        times=[{name: None if np.isnan(v) else v for name, v in one.items()} for one in times.to_dict("records")],
        hidden={kind: {name: {"rmse": round(v["rmse"], 4)} if isinstance(v, dict) else v for name, v in one.items()} for kind, one in hidden.items()},
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_graph.md': written by geobench's reports/gp-two-coasts/draw.py.\n"
    mine = (HERE / "graph.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "graph.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
