"""The figures of the page on likelihoods, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-red-tide/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/zoo.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/zoo.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the introduction's
(`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`,
`../gp-two-coasts/graph.js` and `../gp-ozone-hole/ozone.js`. The likelihood of one bottle, the information that a category
keeps, and the map with one odd reading are computed in the browser.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE = (HERE.parent / name for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts", "gp-ozone-hole"))
BORROWED = {INTRO / "start.js": ("cholesky", "forward"), KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"), COASTS / "graph.js": ("mix", "onTheme", "scale"), OZONE / "ozone.js": ("halves",)}
TURN = np.radians(28.0)  # as in model.py, which needs jax
STATIONS = 12  # of each kind of cast
WORDS = {
    "ordered": "Ordered category", "negbin": "Negative binomial", "plus_one": "log(count + 1)", "censored": "Censored", "softmax": "Softmax", "near_10": "10 nearest bottles",
    "near_1": "Nearest bottle", "all": "Base rate", "poisson": "Poisson",
}  # fmt: skip
FIGURES = {
    "data": "The bottles of August 2018",
    "bottle": "One bottle and four likelihoods",
    "keep": "What a category keeps",
    "coast": "The beach day by day",
    "storms": "Storms in bins",
    "pull": "One odd reading",
    "cast": "The sign built in",
    "hidden": "Pieces of coast that no fit has seen",
    "maps": "The maps",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def pack(values, kind):
    values = np.round(np.asarray(values, float))
    assert np.iinfo(kind).min <= values.min() and values.max() <= np.iinfo(kind).max, "a number doesn't fit"
    return base64.b64encode(values.astype(kind).tobytes()).decode()


def flat(lat, lon):
    """Degrees to km along the coast and away from it, as in model.py."""
    east, north = (np.asarray(lon) + 82.5) * 111.2 * np.cos(np.radians(27.0)), (np.asarray(lat) - 27.0) * 111.2
    return np.stack([north * np.cos(TURN) - east * np.sin(TURN), east * np.cos(TURN) + north * np.sin(TURN)], -1)


def bottles():
    with np.load(HERE / "data/bottles.npz") as file:
        return {name: file[name] for name in file}


def beach(b, saved):
    names = ("poisson", "negbin", "censored")
    km, spots = flat(b["lat"], b["lon"]), flat(*saved["beach"].T)
    far = np.sqrt(((km[:, None] - spots[None]) ** 2).sum(2))
    close = far.min(1) < 6
    near = [[5 * int(far[i].argmin()), int(b["day"][i]), int(round(b["cells"][i] * 0.003))] for i in np.flatnonzero(close)]
    return dict(mean={n: pack(100 * saved[f"{n}_beach_mean"], np.int16) for n in names}, sd={n: pack(100 * np.sqrt(saved[f"{n}_beach_var"]), np.int16) for n in names}, near=near)


def line(b):
    """The salinities of 21 to 31 August within 55 km of the odd one, on one line along the coast."""
    said = load("salinity")["fits"]
    km = flat(b["lat"], b["lon"])
    odd = (b["day"] == 28) & (b["salinity"] == 8.0)
    here = km[odd][0]
    keep = np.isfinite(b["salinity"]) & (b["day"] >= 21) & (abs(km[:, 0] - here[0]) < 55) & (abs(km[:, 1] - here[1]) < 12) & ~((b["day"] == 28) & (b["salinity"] == 13.2))
    along, value = km[keep, 0], b["salinity"][keep]
    fits = {name: dict(mean=round(row["mean"], 2), size=round(row["size"], 2), reach=round(row["along"], 1), noise=round(row["extra"], 2)) for name, row in said.items()}
    return dict(x=along.round(2).tolist(), y=value.round(2).tolist(), odd=int(np.flatnonzero(odd[keep])[0]), low=-20, high=80, set=fits)


def casts():
    saved = np.load(HERE / "fits/casts.npz")
    depth, seen, poor = saved["depth"], saved["seen"], saved["poor"]
    show = seen | (np.arange(len(depth)) % 2 == 1)
    scales, out, first = dict(oxygen=100, density=1000), {}, {}
    for what, other in (("oxygen", "oxygen_positive"), ("density", "density_rising")):
        truth = saved[what][poor] if what == "oxygen" else saved[what]
        rows = np.linspace(0, len(truth) - 1, STATIONS).round().astype(int)
        # the station where the plain GP is the most impossible is one of them, and the first to be shown
        guess = saved[f"{what}_guess"]
        worst = int(guess.min(1).argmin() if what == "oxygen" else (np.maximum.accumulate(guess, 1) - guess).max(1).argmax())
        first[what] = int(abs(rows - worst).argmin()) + 1
        rows[first[what] - 1] = worst
        cut = lambda v, rows=rows: v[rows][:, show]
        out[what] = pack(cut(truth) * scales[what], np.int16)
        for name, tail in ((what, ""), (other, "_sign")):
            for part in ("guess", "low", "high"):
                out[f"{what}{tail}_{part}"] = pack(cut(saved[f"{name}_{part}"]) * scales[what], np.int16)
    return dict(depth=depth[show].astype(int).tolist(), seen=np.flatnonzero(seen[show]).tolist(), n=STATIONS, first=first, scale=scales, v=out)


def storms():
    said = load("storms")
    rows = [dict(count=r["count"], mean=np.round(r["mean"][2::5], 3).tolist(), sd=np.round(r["sd"][2::5], 3).tolist(), peak=r["peak"], rate=r["rate"], low=r["low"], high=r["high"]) for r in said["rows"]]
    return dict(seasons=said["seasons"], rows=rows)


def figure_data():
    b, saved = bottles(), np.load(HERE / "fits/maps.npz")
    fits = {row["name"]: row for row in load("settings")}
    tests = load("hidden")
    dots = dict(lon=pack((b["lon"] + 84) * 1e4, np.int16), lat=pack((b["lat"] - 27) * 1e4, np.int16), day=pack(b["day"], np.uint8), count=pack(np.maximum(np.round(b["cells"] * 0.003), b["cells"] > 0), np.int32), km=pack(flat(b["lat"], b["lon"])[:, 0], np.int16))
    sea = saved["sea"]
    chances = dict(lat=pack((sea[:, 0] - 27) * 1e4, np.int16), lon=pack((sea[:, 1] + 84) * 1e4, np.int16), v={n: pack(200 * saved[f"{n}_chance"], np.uint8) for n in ("negbin", "poisson", "ordered", "fish", "seen")})
    methods = {n: {k: round(v, 4) for k, v in tests["methods"][n].items()} for n in WORDS}
    return dict(
        land=json.loads((HERE / "data/land.json").read_text()), bottles=dots, set=dict(alpha=fits["negbin"]["extra"], sigma=fits["ordered"]["extra"]), beach=beach(b, saved), storms=storms(), line=line(b), casts=casts(),
        hidden=dict(words=WORDS, methods=methods, bins={n: tests["bins"][n] for n in WORDS}), maps=chances,
    )  # fmt: skip


def source():
    """The module without its numbers: the tools of four other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, names in BORROWED.items() for name in names)
    top = "// The figures of 'gp_zoo.md': written by geobench's reports/gp-red-tide/draw.py.\n"
    mine = (HERE / "zoo.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", palette, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "zoo.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
