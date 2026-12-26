"""The figures of the page on priors made of waves, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-made-of-waves/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/features.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/features.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`), and four more come from the Kuroshio's (`../gp-many-functions/many.js`).
"""

import base64
import json
import re

import numpy as np
from model import CENTRE, HERE, readings


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("unpack", "range", "spaced", "choose")  # of many.js
FIGURES = {
    "data": "A stormy week, felt by barometers",
    "waves": "Waves drawn at random, and waves of a box",
    "edge": "How wide the box is",
    "gap": "The kernel, from a few waves",
    "patch": "One hour, exactly and from waves",
    "errors": "What the waves lose",
    "result": "The week on one map",
    "hidden": "Hide a barometer, and predict it",
    "cost": "What it costs",
}
HOUR, EVERY = 54, 4  # the hour that is solved in the browser, and every so many hours of the slider
SHOWN = 8  # hidden barometers


def pack(values, scale, kind):
    whole = np.round(np.asarray(values, float) * scale)
    limits = np.iinfo(kind)
    assert whole.min() >= limits.min and whole.max() <= limits.max
    return base64.b64encode(whole.astype(kind).tobytes()).decode()


def places():
    """Latitude and longitude of the readings that passed the buddy check."""
    with np.load(HERE / "data/pressure.npz") as data:
        good = ~data["strange"]
        return data["lat"][good], data["lon"][good]


def hidden_ones(lat, lon, hour, hpa, station):
    """Barometers with a reading in every hour but a few, evenly from west to east, and what three ways say about them."""
    names, many = np.unique(station, return_counts=True)
    full = names[many >= 180]
    order = full[np.argsort([np.median(lon[station == name]) for name in full])]
    found = []
    with np.load(HERE / "fits/hidden.npz") as saved:
        ways = {way: saved[way] for way in ("fixed_small", "fixed_large", "hours")}
    for name in order[np.linspace(0, len(order) - 1, SHOWN).round().astype(int)]:
        mine = np.flatnonzero(station == name)
        mine = mine[np.argsort(hour[mine])]
        one = dict(place=f"{np.median(lat[mine]):.0f}° N, {-np.median(lon[mine]):.0f}° W", hour=hour[mine].astype(int).tolist(), measured=hpa[mine].round(1).tolist())
        found.append(one | {way: ways[way][:, mine].round(2).astype(float).round(2).tolist() for way in ways})
    return found


def figure_data():
    where, hpa, station = readings()
    (lat, lon), hour = places(), where[:, 2] + CENTRE
    shown = np.flatnonzero(hour % EVERY == 0)
    shown = shown[np.argsort(hour[shown], kind="stable")]
    lows = [np.flatnonzero(hour == t)[hpa[hour == t].argmin()] for t in range(0, 192, EVERY)]
    compare = json.loads((HERE / "fits/compare.json").read_text())
    now = hour == HOUR
    with np.load(HERE / "fits/week.npz") as week:
        mean, sd = week["mean"], week["sd"]
    return dict(
        mean=round(float(hpa.mean()), 1), land=json.loads((HERE / "data/land.json").read_text()),
        lat=pack(lat[shown] - 22, 1000, np.uint16), lon=pack(lon[shown] + 180, 1000, np.uint16),
        h=pack(hour[shown], 1, np.uint8), p=pack(hpa[shown] - 900, 10, np.uint16),
        hour=np.stack([lat[now], lon[now], hpa[now]], axis=1).round(2).tolist(),
        low=[[round(float(v[i]), 2) for v in (lat, lon, hpa)] for i in lows],
        err={kind: {way: [[row[0], *(float(f"{v:.4g}") for v in row[1:3])] for row in compare[kind][way]] for way in ("fixed", "random")} for kind in ("rbf", "m52", "m12")},
        week=dict(shape=mean.shape[1:], mean=pack(np.clip(mean, 945, 1047) - 945, 2.5, np.uint8), sd=pack(np.minimum(sd, 6.3), 40, np.uint8)),
        hidden=hidden_ones(lat, lon, hour, hpa, station),
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of two other reports, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_features.md': written by geobench's reports/gp-made-of-waves/draw.py.\n"
    mine = (HERE / "waves.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "features.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
