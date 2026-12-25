"""Every figure of tutorial 8.2, as `html/<name>.html`, one figure a file, and `html/samples.mjs`, the module
with every figure that pyrox's page loads (`docs/gp/figures/samples.mjs`). The small tools that draw a plot or a
key, and the styles, are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few
more come from `../gp-many-functions/many.js` and `../gp-matheron-rule/matheron.js`.
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from model import EAST, HERE, LOST, NORTH, readings


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
SAMOA = HERE.parent / "gp-matheron-rule"
BORROWED = ("unpack", "range", "spaced", "choose", "css")  # of many.js
SOLVES = ("cholesky", "solve", "mix", "legend")  # of matheron.js
FIGURES = {
    "data": "The readings, the lost buoy and its neighbours",
    "routes": "One route on the best map, and thirty on possible seas",
    "waves": "A random sea made of waves",
    "solves": "Nine solves that share their products",
    "cloud": "Where the lost buoy may be",
    "trust": "All 17 buoys",
}


def whole(values):
    """Whole numbers in two bytes each."""
    return base64.b64encode(np.rint(values).astype("<i2").tobytes()).decode()


def figure_data():
    table, fit = readings(), json.loads((HERE / "fits/buoys.json").read_text())
    level = table["height_cm"].mean()
    tracks = np.stack([(table["lon"] - np.mean(EAST)) * 2000, (table["lat"] - np.mean(NORTH)) * 2000, (table["day"] + 5) * 1000, (table["height_cm"] - level) * 50], axis=1)
    buoys = pd.read_csv(HERE / "data/buoys.csv").query("day > -0.01")
    with np.load(HERE / "fits/clouds.npz") as file:
        best, slope, rest = (file[f"{LOST} {way}"] for way in ("best map", "slope", "slope and rest"))
    rows = [row for buoy in fit["buoys"].values() for row in buoy["rows"]]
    middle = lambda take: [round(float(np.median([v for r in rows if r["day"] == day and (v := take(r)) is not None])), 1) for day in range(1, 21)]
    share = lambda way: [round(100 * float(np.mean([r[way]["share"] <= p for r in rows])), 1) for p in np.linspace(0, 1, 21)]
    return dict(
        tracks=whole(tracks), land=json.loads((HERE / "data/land.json").read_text()),
        buoys={str(name): part[["day", "lon", "lat"]].round(2).to_numpy().tolist() for name, part in buoys.groupby("buoy")},
        settings=json.loads((HERE / "fits/settings.json").read_text())["settings"],
        best=best.round(1).astype(float).tolist(), slope=whole(slope * 10), rest=whole(rest * 10),
        far={"stays": middle(lambda r: r["stays"]), "goes on": middle(lambda r: r["goes on"]), "best": middle(lambda r: r["best"]), "middle": middle(lambda r: r["slope and rest"]["middle"])},
        inside=dict(slope=share("slope"), rest=share("slope and rest")),
    )  # fmt: skip


def source():
    """The module without its numbers: the borrowed tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    many = (KUROSHIO / "many.js").read_text(encoding="utf-8")
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", many, re.M)[0] for name in BORROWED)
    samoa = (SAMOA / "matheron.js").read_text(encoding="utf-8")
    borrowed += "\n" + "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", samoa, re.M)[0] for name in SOLVES)
    top = "// The figures of 'gp_samples.md': written by geobench's reports/gp-lost-buoy/draw.py.\n"
    mine = (HERE / "lost.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "samples.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
