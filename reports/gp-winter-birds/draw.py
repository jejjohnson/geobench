"""The figures of the page on Newton and Laplace, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-winter-birds/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/laplace.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/laplace.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`,
`../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`. The climb for one transect, the
three curvatures of one ship and the three Gaussians of one transect are computed in the browser.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE, TIDE = (HERE.parent / name for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts", "gp-ozone-hole", "gp-red-tide"))
BORROWED = {KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"), COASTS / "graph.js": ("mix", "onTheme", "scale"), OZONE / "ozone.js": ("halves",), TIDE / "zoo.js": ("quiet", "gam")}
CRUISE = 8401
FIGURES = {
    "data": "Fulmars of January 1984",
    "hill": "One transect, one hill",
    "climb": "Four ways to climb",
    "often": "268 surveys",
    "settings": "What the evidence is made of",
    "one": "What the summit misses",
    "gap": "Against the exact answer",
    "curve": "A curvature below zero",
    "map": "The map and the total",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def pack(values, kind):
    values = np.round(np.asarray(values, float))
    assert np.iinfo(kind).min <= values.min() and values.max() <= np.iinfo(kind).max, "a number doesn't fit"
    return base64.b64encode(values.astype(kind).tobytes()).decode()


def spot(lat, lon):
    return dict(lat=pack((np.asarray(lat) - 42) * 1e4, np.int16), lon=pack((np.asarray(lon) + 69) * 7e3, np.int16))


def coast():
    """Each piece of the coast as [line, corner]: the corner of the map that the land behind an open line goes around."""
    lines = []
    for piece in json.loads((HERE / "data/land.json").read_text()):
        # the edge of the map cuts a coastline into pieces that belong together
        if lines and lines[-1][:2] != lines[-1][-2:] and lines[-1][-2:] == piece[:2]:
            lines[-1] = lines[-1] + piece[2:]
        elif lines and lines[-1][:2] != lines[-1][-2:] and lines[-1][:2] == piece[-2:]:
            lines[-1] = piece + lines[-1][2:]
        else:
            lines.append(piece)
    out = []
    for line in lines:
        ends = line[:2], line[-2:]
        top = any(lat > 44.59 for _, lat in ends)
        corner = [-73.0, 44.6] if top and any(lon < -72.99 for lon, _ in ends) else [-65.5, 44.6] if top and any(lon > -65.51 for lon, _ in ends) else []
        out.append([line, corner])
    return out


def climbs(said, saved, top):
    """For each rule how far below the summit it is after each step, and the first fields."""
    out = {}
    for name in ("full", "half", "fifth", "halved", "fisher"):
        height = np.array([np.nan if h is None else h for h in said["paths"][name]["height"]], float)
        below = [round(float(v), 7) if np.isfinite(v) else None for v in np.maximum(top - height, 1e-6)][:70]
        fields = saved[f"path_{name}"]
        fields = np.where(np.isfinite(fields), np.clip(fields, -320, 320), 320)
        out[name] = dict(below=below, n=len(fields), v=pack(100 * fields, np.int16))
        if "length" in said["paths"][name]:
            out[name]["length"] = said["paths"][name]["length"]
    return out


def histogram(values, edges):
    return (np.histogram(values, edges)[0] / len(values)).round(4).tolist()


def figure_data():
    said, saved, ships = load("maps"), np.load(HERE / "fits/maps.npz"), np.load(HERE / "fits/ships.npz")
    with np.load(HERE / "data/transects.npz") as file:
        mine = file["cruise"] == CRUISE
        lat, lon, day, area, y = (file[k][mine] for k in ("lat", "lon", "day", "area", "fulmar"))
    birds = dict(**spot(lat, lon), day=(day - day.min()).astype(int).tolist(), area=area.round(2).tolist(), y=y.astype(int).tolist())
    top = max(said["paths"]["halved"]["height"])
    surveys = [[r["cruise"], r["kind"], r["n"], r["seen"], round(r["size"], 2), round(r["extra"], 2), *(r["steps"][k] for k in ("full", "half", "fifth", "fisher", "halved"))] for r in load("surveys")]
    lines = {k: dict(at=np.round(v["at"], 4).tolist(), parts=np.round(v["parts"], 3).tolist()) for k, v in said["evidence"].items() if k in ("size", "km", "alpha")}
    gap = {k: pack(1000 * (saved[v] - saved["exact"]), np.int16) for k, v in dict(laplace="mode", averaged="averaged", moments="moments").items()}
    width = {k: pack(1000 * saved[f"{v}_sd"] / saved["exact_sd"], np.int16) for k, v in dict(laplace="laplace", averaged="averaged", moments="moments").items()}
    empty = {k: pack(1000 * saved[f"empty_{k}"], np.int16) for k in ("exact", "laplace", "averaged", "moments")}
    edges = np.geomspace(20, 5000, 56) * 1e3 if saved["sum_exact"].max() > 1e6 else np.geomspace(5, 2000, 56) * 1e3
    maps = dict(**spot(*saved["sea"].T), v={k: pack(100 * np.clip(saved[f"map_{k}"], -300, 300), np.int16) for k in ("exact", "laplace", "averaged")}, sd=pack(100 * saved["map_sd"], np.int16))
    water = {k: ships[k].round(3).tolist() for k in ("mode",)}
    with np.load(HERE / "data/water.npz") as file:
        water["y"] = file["temperature"][file["who"] == 0].round(1).tolist()
    s = load("ships")
    return dict(
        land=coast(), birds=birds, set={k: said[k] for k in ("mean", "size", "km", "days", "extra")}, climb=climbs(said, saved, top), mode=pack(100 * saved["mode"], np.int16), surveys=surveys,
        lines=lines, judge=said["evidence"]["judge"], gap=dict(off=gap, width=width, empty=empty), ships=dict(**water, sigma=s["extra"]), maps=maps,
        total=dict(edges=edges.tolist(), v={k: histogram(saved[f"sum_{k}"], edges) for k in ("exact", "laplace", "averaged")}, said=said["total"], area=said["area"]),
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of five other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, names in BORROWED.items() for name in names)
    top = "// The figures of 'gp_laplace.md': written by geobench's reports/gp-winter-birds/draw.py.\n"
    mine = (HERE / "laplace.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", palette, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "laplace.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
