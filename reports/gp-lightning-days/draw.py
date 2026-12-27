"""The figures of the page on sites in the fast forms, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-lightning-days/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/fast_sites.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/fast_sites.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from
`../gp-many-functions/many.js`, `../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`.
The chain of forty days is computed in the browser.
"""

import base64
import datetime as dt
import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE, TIDE = (HERE.parent / name for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts", "gp-ozone-hole", "gp-red-tide"))
BORROWED = {KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"), COASTS / "graph.js": ("mix", "onTheme", "scale"), OZONE / "ozone.js": ("halves",), TIDE / "zoo.js": ("quiet",)}
WAYS = "one_gaussian", "grid_gaussian", "grid_vb", "grid_sla"
YEARS = 2010, 2020, 2024, 2025
FIGURES = {
    "data": "Lightning days, a map and a record",
    "chain": "Forty days, and a smoother as the regression",
    "swing": "Newton on a chain, with full and half steps",
    "evidence": "The evidence over the size of the weather",
    "grid": "The grid over the settings",
    "marginals": "The marginals against exact draws",
    "year": "One year of the chain",
    "bars": "Days with lightning in each year",
    "map": "The chance of lightning on one day",
    "cost": "Seconds for one round",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def pack(values, kind):
    values = np.round(np.asarray(values, float))
    assert np.iinfo(kind).min <= values.min() and values.max() <= np.iinfo(kind).max, "a number doesn't fit"
    return base64.b64encode(values.astype(kind).tobytes()).decode()


def bits(values):
    return base64.b64encode(np.packbits(np.asarray(values, bool)).tobytes()).decode()


def day(year, month=1):
    return (dt.date(year, month, 1) - dt.date(1987, 1, 1)).days


def chance(f):
    return 100 / (1 + np.exp(-np.asarray(f)))


def figure_data():
    said, exact, maps, cells, path, z = load("days"), load("exact"), load("maps"), np.load(HERE / "fits/maps.npz"), np.load(HERE / "fits/days.npz"), np.load(HERE / "data/lightning.npz")
    shape = len(z["seen"]), len(z["lat"]), len(z["lon"])
    struck, seen = np.unpackbits(z["struck"], count=int(np.prod(shape))).reshape(shape), z["seen"].astype(bool)
    months = []
    for m in range(1, 13):
        days = slice(day(2021, m), day(2021 + m // 12, m % 12 + 1))
        months.append(dict(k=pack(struck[days][seen[days]].sum(0).ravel(), np.int8), n=int(seen[days].sum())))
    years = {}
    for y in YEARS:
        days = slice(day(y), day(y + 1))
        years[y] = dict(mean=pack(1000 * path["mean"][days], np.int16), sd=pack(1000 * path["sd"][days], np.int16), thunder=pack(z["thunder"][days], np.int8), season=path["season"][days].round(2).tolist())
    points = lambda k: [[round(float(a)), round(float(b), 3), round(float(w), 4)] for (a, b), w in zip(cells[f"{k}_theta"], cells[f"{k}_weight"], strict=True)]
    draws = cells["january_small_draws"][::2]
    shown = {}
    for m in ("august", "january"):
        q = {s: chance(cells[f"{m}_grid_sla_{s}"]) for s in ("low", "high")} | dict(chance=100 * cells[f"{m}_grid_sla_chance"], raw=100 * cells[f"{m}_count"] / maps[m]["days"])
        shown[m] = {k: pack(100 * v, np.int16) for k, v in q.items()}
    part = lambda w, names: {s: pack(1000 * cells[f"january_small_{w}_{s}"], np.int16) for s in names}
    return dict(
        lines=json.loads((HERE / "data/land.json").read_text()), pads=[int(v) for v in z["pads"]], yes=bits(struck[:, z["pads"][0], z["pads"][1]]), seen=bits(seen), months=months,
        swing={k: [round(v, 3) for v in q] for k, q in said["forms"]["swing"].items()}, top=said["forms"]["swing_top"],
        evidence=[{k: round(r[k], 2) for k in ("size", "memory", "exact", "ep", "laplace", "ep_season", "laplace_season")} for r in exact],
        grid=dict(draws=pack(1000 * np.stack([np.log10(draws[:, 0]), np.minimum(draws[:, 1], 30)], 1).ravel(), np.int16), small=points("january_small"), whole=points("january"), small_mode=maps["january"]["small"]["inla"]["one_gaussian"]["mode"], whole_mode=maps["january"]["inla"]["one_gaussian"]["mode"]),
        small=dict(exact=part("exact", ("mean", "sd", "low", "high")), **{w: part(w, ("mean", "low", "high")) for w in WAYS}),
        maps=shown, years=years, bars=[{k: round(v, 2) for k, v in r.items()} for r in said["years"]], cost=load("cost"),
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of five other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, names in BORROWED.items() for name in names)
    top = "// The figures of 'gp_fast_sites.md': written by geobench's reports/gp-lightning-days/draw.py.\n"
    mine = (HERE / "fast.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", palette, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "fast_sites.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
