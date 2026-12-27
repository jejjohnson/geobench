"""The figures of the page on the three ways to write a GP, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-ships-and-drifters/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/three_ways.mjs`, the module with every figure that pyrox's
page loads (`docs/gp/figures/three_ways.mjs`). The small tools that draw a slider, a plot or a legend, and the styles,
are the introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from
`../gp-many-functions/many.js`, `../gp-two-coasts/graph.js`, `../gp-ozone-hole/ozone.js` and `../gp-red-tide/zoo.js`.
The draws from the prior and the two pictures of the funnel are computed in the browser.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE, TIDE = (HERE.parent / name for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts", "gp-ozone-hole", "gp-red-tide"))
BORROWED = {KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"), COASTS / "graph.js": ("mix", "onTheme"), OZONE / "ozone.js": ("halves",), TIDE / "zoo.js": ("quiet",)}
WAYS, KINDS = ("marginal", "centred", "noncentred"), {"ships": 5, "drifters": 7}
PRIOR = dict(mean=(24.0, 3.0), size=(1.5, 0.7), width=(5.0, 0.7), noise=(0.5, 1.0))  # as in model.py, which needs JAX
RANGES = dict(size=(0.6, 9.0), width=(0.8, 28.0), noise=(0.012, 4.0))
FIGURES = {
    "data": "Two ways to measure one sea",
    "prior": "Summers from the prior",
    "settings": "The settings, three ways",
    "funnel": "One value and its size",
    "pairs": "What the sampler has to walk through",
    "sweep": "What a gradient buys",
    "sea": "The sea from the ships",
}


def pack(values):
    values = np.round(np.asarray(values, float))
    assert abs(values).max() <= 32767, "a number doesn't fit"
    return base64.b64encode(values.astype(np.int16).tobytes()).decode()


def histogram(x, name):
    """Density of log10(x), smoothed a little, on a fixed grid."""
    low, high = np.log10(RANGES[name])
    at = np.linspace(low, high, 70)
    x = np.log10(np.asarray(x, float).ravel())
    h = 0.9 * x.std() * len(x) ** -0.2
    return (np.exp(-0.5 * ((at[:, None] - x) / h) ** 2).sum(1) / len(x) / h / np.sqrt(2 * np.pi)).round(3).tolist()


def figure_data():
    said, z, sea, sweep = json.loads((HERE / "fits/ways.json").read_text()), np.load(HERE / "fits/ways.npz"), np.load(HERE / "data/sea.npz"), json.loads((HERE / "fits/sweep.json").read_text())
    every = {}
    for name, code in KINDS.items():
        k = np.flatnonzero(sea["kind"] == code)[:: 1 if name == "ships" else 4]
        every[name] = {n: pack(100 * sea[c][k]) for n, c in (("day", "day"), ("y", "water"), ("lat", "lat"), ("lon", "lon"))}
    settings = {}
    for name, (low, high) in RANGES.items():
        at = np.geomspace(low, high, 70)
        middle, spread = PRIOR[name]
        curve = lambda x, s=spread / np.log(10), m=np.log10(middle): np.exp(-0.5 * ((np.log10(x) - m) / s) ** 2) / s / np.sqrt(2 * np.pi)
        settings[name] = dict(at=at.round(5).tolist(), prior=curve(at).round(3).tolist(), **{k: {w: histogram(z[f"{k}_{w}_{name}"], name) for w in WAYS} for k in KINDS})
        settings[name]["top"] = max(max(v) for k in KINDS for v in settings[name][k].values())
    pairs = {}
    for name in KINDS:
        f, size, width = (z[f"{name}_centred_{k}"] for k in ("f", "size", "width"))
        u, big, mean = (z[f"{name}_noncentred_{k}"] for k in ("f_u", "size", "mean"))
        pairs[name] = dict(centred=pack(1000 * np.stack([np.log10(size / width), f[..., 20] - f[..., 19]], -1).ravel()), noncentred=pack(1000 * np.stack([mean, big * u[..., 0]], -1).ravel()))
    noise = {name: said[f"{name}_marginal"]["middle"]["noise"][1] for name in KINDS}
    rows = {w: [[noise["drifters"], said[f"drifters_{w}"]["per_thousand"], max(said[f"drifters_{w}"]["r_hat"].values())]] for w in WAYS}
    for r in sweep:
        rows[r["way"]].append([float(np.hypot(r["added"], noise["drifters"])), r["per_thousand"], max(r["r_hat"].values())])
    rows["marginal"].append([noise["ships"], said["ships_marginal"]["per_thousand"], max(said["ships_marginal"]["r_hat"].values())])
    curves = dict(best=(z["ships_best"][0], z["ships_best"][1]), average=(z["ships_average"][0], z["ships_average"][1:].sum(0)), tails=(z["tails_noncentred"][0], z["tails_noncentred"][1:].sum(0)))
    return dict(
        frame=[0, 39, 9.5, 44], land=json.loads((HERE / "data/land.json").read_text()), all=every, reports={k: int((sea["kind"] == c).sum()) for k, c in KINDS.items()}, prior=PRIOR,
        readings={k: dict(day=z[k][:, 0].round(2).tolist(), y=z[k][:, 1].round(2).tolist()) for k in KINDS},
        settings=settings, middle={k: said[f"{k}_marginal"]["middle"] for k in KINDS}, pairs=pairs, cost={f"{k}_{w}": dict(steps=said[f"{k}_{w}"]["steps"]) for k in KINDS for w in WAYS},
        sweep={w: [[round(v, 3) for v in r] for r in q] for w, q in rows.items()},
        curves={"new": z["new"].tolist()} | {k: dict(mean=m.round(3).tolist(), sd=np.sqrt(v).round(3).tolist()) for k, (m, v) in curves.items()}, judge=said["judge"],
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of five other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    names = {file: names for file, names in BORROWED.items()} | {INTRO / "start.js": ("cholesky", "normals")}
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, wanted in names.items() for name in wanted)
    top = "// The figures of 'gp_three_ways.md': written by geobench's reports/gp-ships-and-drifters/draw.py.\n"
    mine = (HERE / "ways.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", palette, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "three_ways.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
