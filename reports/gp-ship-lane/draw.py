"""The figures of the page on stochastic dual descent. Nothing is solved here but the small strip at 87° E.

    pixi run dvc repro reports/gp-ship-lane/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/sdd.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/sdd.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/`).
"""

import base64
import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
BORROWED = ("range", "spaced", "choose")  # of many.js
FIGURES = {
    "data": "A month of NO₂ east of Sri Lanka",
    "rows": "What one step has to look at",
    "valleys": "Two bowls with the same lowest point",
    "descend": "A cut across the lane, solved in two ways",
    "tricks": "Momentum, averages and long steps",
    "patterns": "Which patterns are done first",
    "race": "Who has a good map first",
    "lane": "The lane, and where its middle is",
}
EAST, NORTH = 110.7, 110.6  # km in a degree, as in model.py
HIDDEN, DAY = (7, 14, 21, 28), 13
STRIP, GROUPS = 87.0, 150  # ° E, and the means from south to north that the browser solves for


def pack(values):
    """Hundredths as 16-bit integers, with -32768 for no value."""
    whole = np.where(np.isfinite(values), np.rint(100 * np.nan_to_num(values)), -32768)
    return base64.b64encode(whole.astype("<i2").tobytes()).decode()


def squares(table):
    """Means in squares of 0.1°, row by row from the south."""
    cell = ((table[:, 1] - 84) * 10).astype(int) + 60 * ((table[:, 2] - 4) * 10).astype(int)
    n = np.bincount(cell, minlength=2400)
    return np.where(n > 0, np.bincount(cell, table[:, 3], 2400) / np.maximum(n, 1), np.nan)


def strip(seen, theta):
    """150 means of the pixels within 15 km of 87° E, and the eigenvalues of their A with the readings in its patterns."""
    near = seen[np.abs(seen[:, 1] - STRIP) * EAST < 15]
    step = 4 * NORTH / GROUPS
    group = ((near[:, 2] - 4) * NORTH / step).astype(int)
    y = np.bincount(group, near[:, 3], GROUPS) / np.bincount(group, minlength=GROUPS)
    x = (np.arange(GROUPS) + 0.5) * step
    s = np.sqrt(3) * np.abs(x[:, None] - x) / theta["reach"]
    lam, Q = np.linalg.eigh(theta["size"] ** 2 * (1 + s) * np.exp(-s) + np.eye(GROUPS))
    part = np.abs(Q.T @ (y - y.mean()))
    return np.round(np.c_[x, y], 2).tolist(), [[round(float(a), 4), round(float(b), 3)] for a, b in zip(lam[::-1], part[::-1], strict=True)]


def figure_data():
    def read(name):
        return json.loads((HERE / "fits" / name).read_text())

    settings, answers = read("settings.json"), read("answers.json")
    table = np.load(HERE / "data/no2.npy").astype(float)
    seen = table[~np.isin(table[:, 0], HIDDEN)]
    mean = settings["mean"]
    assert len(seen) == settings["readings"]  # the same hidden days as in model.py
    means, eig = strip(seen, settings["month"])
    maps, run = np.load(HERE / "fits/maps_days.npz"), np.load(HERE / "fits/lane_days.npz")
    race = {}
    for which in ("month", "days"):
        one = read(f"race_{which}.json")
        rows = {name: [row for row in one["rows"] if row["method"] == name] for name in ("descent", "prepared", "plain")}
        race[which] = {name: {k: [float(f"{row[k]:.4g}") for row in each] for k in ("off", "hidden")} for name, each in rows.items()}
        final = np.load(HERE / f"fits/maps_{which}.npz")["prepared_30"]
        race[which] |= dict(flat=one["flat"], start=float(np.sqrt(np.mean(final**2))))
        if which == "month":
            seconds = float(np.median([row["seconds"] for row in rows["descent"][1:]]))
    longitudes = (84 + np.arange(0.25, 6, 0.25)).tolist()
    at = 2400 + 221 * longitudes.index(STRIP)
    cut = np.concatenate([run["best"][None, at : at + 221], run["samples"][:, at : at + 221]])
    return dict(
        readings=len(seen), month=pack(squares(seen)), day=pack(squares(seen[seen[:, 0] == DAY])), strip=means, eig=eig,
        land=json.loads((HERE / "data/land.json").read_text()), month_settings=settings["month"], race=race,
        maps={passes: pack(maps[f"descent_{passes}"] + mean) for passes in ("1", "5", "30")}, cut=pack(cut + mean),
        answer=dict(lon=longitudes, middle={k: np.round(v, 1).tolist() for k, v in answers["days"]["lane"]["middle"].items()}),
    ) | {"pass": round(seconds, 1)}  # fmt: skip


def source():
    """The module without its numbers: the borrowed tools, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    many = (KUROSHIO / "many.js").read_text(encoding="utf-8")
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", many, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_sdd.md': written by geobench's reports/gp-ship-lane/draw.py.\n"
    mine = (HERE / "lane.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "sdd.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
