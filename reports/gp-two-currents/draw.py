"""The figures of the page on deep kernels, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-two-currents/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/deep_kernel.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/deep_kernel.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`,
`../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`. The figure in which the reader
mixes the readings into the input computes its Gaussian process in the browser.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np
from model import draw, profiles


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE, TIDE = (HERE.parent / name for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts", "gp-ozone-hole", "gp-red-tide"))
BORROWED = {KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"), COASTS / "graph.js": ("mix", "onTheme", "scale"), OZONE / "ozone.js": ("halves",), TIDE / "zoo.js": ("quiet",)}
SHOWN = 1500  # profiles in the picture of the data
FEW = 40  # readings of the figure that computes
FIGURES = {
    "data": "The profiles, and which input tells the temperature",
    "warp": "An input that listens to the readings",
    "learned": "Where the network puts the profiles",
    "grow": "The evidence and the hidden floats, for more and more profiles",
    "dial": "How much a distance may change",
    "pairs": "Distances before and after",
    "maps": "The temperature at 400 m on two days",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def packed(values, low, high):
    """One byte a value between `low` and `high`, base64."""
    v = np.round((np.asarray(values, float) - low) / (high - low) * 255)
    assert v.min() >= 0 and v.max() <= 255, (low, high, np.min(values), np.max(values))
    return base64.b64encode(v.astype(np.uint8).tobytes()).decode()


def short(v, digits=3):
    return float(f"{v:.{digits}g}")


def figure_data():
    d, grow, look = profiles(), load("grow"), load("look")
    pick = np.random.default_rng(3).permutation(len(d["lon"]))[:SHOWN]
    places = {k: [round(float(v), n) for v in d[k][pick]] for k, n in (("lon", 2), ("lat", 2), ("level", 3), ("floor", 0), ("celsius", 1))}
    season = d["day"][pick] / 365.25
    places["season"] = [round(float(v), 3) for v in season - np.floor(season)]
    train = draw(d, FEW, 0)
    hidden = np.random.default_rng(4).permutation(np.flatnonzero(d["hidden"]))[:200]
    warp = {name: [[round(float(d["level"][i]), 3), round(float(d["celsius"][i]), 2)] for i in rows] for name, rows in (("train", train), ("hidden", hidden))}
    inside, frames = look["inside"], []
    for f in inside["frames"]:
        z = np.array(f["train"] + f["hidden"])
        middle, half = z.mean(0), np.abs(z - z.mean(0)).max()
        frames.append(dict(round=f["round"], half=short(half), z=packed((z - middle) / half, -1, 1), neighbour=[round(v, 2) for v in f["neighbour"]], evidence=round(f["evidence"], 2), volume=round(f["volume"], 2), noise=short(f["noise"], 2), nats=short(f["score"]["nats"]), error=round(f["score"]["error"], 2), inside=round(100 * f["score"]["inside"])))
    p = inside["plain"]
    learned = dict(frames=frames, celsius=[round(r["celsius"], 1) for r in inside["train"] + inside["hidden"]], train=len(inside["train"]), plain=dict(neighbour=[round(v, 2) for v in p["neighbour"]], evidence=round(p["evidence"], 2), nats=round(p["score"]["nats"], 2)))
    pairs = {k: [[short(v) for v in side] for side in ((q["before"], q["after"]) if isinstance(q, dict) else (inside["pairs"]["plain"], q))] for k, q in inside["pairs"].items() if k != "plain"}
    keep = ("n", "seed", "kind", "c", "evidence", "hidden_nats", "hidden_error", "hidden_inside", "noise")
    rows = {part: [{k: r[k] if k in ("n", "seed", "kind", "c") else short(r[k], 4) for k in keep} for r in grow[part]] for part in ("grow", "dial")}
    m = look["maps"]
    level = np.array(m["level"])
    dry = np.array(m["floor"]) < 400  # land, and water that is too shallow to have a temperature at 400 m
    sea = [packed(np.where(dry | (v < -5), 0, np.clip((v + 0.8) / 2.2 * 254 + 1, 1, 255)), 0, 255) for v in level]  # 0 is dry
    fields = {k: [dict(mean=packed(np.clip(q["mean"], 0, 20), 0, 20), sd=packed(np.clip(np.log10(q["sd"]), -2.5, 1), -2.5, 1)) for q in m[k]] for k in ("plain", "held", "free 1", "free 2")}
    coast = [[[round(a, 2), round(b, 2)] for a, b in ring] for ring in json.loads((HERE / "data/coast.json").read_text())]
    return dict(places=places, warp=warp, learned=learned, pairs=pairs, **rows, maps=dict(lon=m["lon"], lat=m["lat"], sea=sea, **fields), coast=coast)


def source():
    """The module without its numbers: the tools of five other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, names in BORROWED.items() for name in names)
    top = "// The figures of 'gp_deep_kernel.md': written by geobench's reports/gp-two-currents/draw.py.\n"
    mine = (HERE / "deep_kernel.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", palette, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "deep_kernel.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
