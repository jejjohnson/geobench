"""The figures of the page on guide families, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-sky-river/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/guides.mjs`, the module with every figure that pyrox's page
loads (`docs/gp/figures/guides.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the
introduction's (`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`
and `../gp-two-coasts/graph.js`.
"""

import base64
import json
import re

import numpy as np
from model import HERE, HOURS, SATELLITES, flat, read_week


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
COASTS = HERE.parent / "gp-two-coasts"
BORROWED = {INTRO / "start.js": ("cholesky",), KUROSHIO / "many.js": ("unpack", "range", "choose", "spaced", "rgb"), COASTS / "graph.js": ("mix", "onTheme", "scale")}
CELL, HALF = 100.0, (3300.0, 2100.0)  # km, the map of whole.py
WINDOW = 12.0  # hours
NONE, RAIN = 255, 254
FAMILY = dict(full="full", each="each", each_white="white")
FIGURES = {
    "data": "Five days of water vapour over the North Pacific",
    "together": "How the errors of the inducing variables go together",
    "race": "One family in three coordinates",
    "split": "Few averages for the error bars, many for the mean",
    "lost": "Values against averages along a line",
    "compare": "Every family against the exact GP",
    "result": "The atmospheric river, and the water off California",
    "hidden": "The mean of every hidden pass",
}


def pack(values, kind):
    return base64.b64encode(np.asarray(values, kind).tobytes()).decode()


def read(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def cells(where):
    """The cell of the map that each place is in, row by row from the south-west, or −1."""
    column, row = (np.floor((where[:, k] + HALF[k]) / CELL).astype(int) for k in (0, 1))
    nx, ny = (int(2 * h / CELL) for h in HALF)
    return np.where((column >= 0) & (column < nx) & (row >= 0) & (row < ny), row * nx + column, -1), nx * ny


def seen():
    week, rain = read_week(), read_week(flags=True)
    (cell, n), (cell_rain, _) = cells(week.where), cells(rain.where)
    out = dict(maps=[], count=[], rain=[], passes=[])
    for start in np.arange(0, HOURS, WINDOW):
        now, wet = ((part.where[:, 2] >= start) & (part.where[:, 2] < start + WINDOW) for part in (week, rain))
        good, bad = now & (cell >= 0), wet & (cell_rain >= 0)
        N, lost = np.bincount(cell[good], minlength=n), np.bincount(cell_rain[bad], minlength=n)
        mean = np.bincount(cell[good], week.vapour[good], n) / np.maximum(N, 1)
        out["maps"].append(pack(np.where(lost > N, RAIN, np.where(N > 0, np.clip(np.round(4 * mean), 0, 253), NONE)), np.uint8))
        out["count"].append(int(now.sum()))
        out["rain"].append(int(wet.sum()))
        out["passes"].append(len(np.unique(week.orbit[now])))
    return out


def outline():
    """The coast and a few degrees, on the flat map: x and y in turn."""
    turn = lambda lon, lat: flat(np.asarray(lat, float), np.asarray(lon, float)).round(0).ravel().tolist()
    land = [turn(part[::2], part[1::2]) for part in json.loads((HERE / "data/land.json").read_text())]
    net = [dict(words=f"{lat}° N", line=turn(np.arange(175, 256, 2), np.full(41, lat)), at=turn([188], [lat])) for lat in (20, 30, 40)]
    net += [dict(words=f"{360 - lon}° W", line=turn(np.full(24, lon), np.arange(8, 56, 2)), at=turn([lon], [14.3])) for lon in (190, 205, 220, 235)]
    return land, net


def around(cells, inside):
    """The outline of a patch of cells, x and y in turn: the sides that only one of its cells has, one after the other."""
    sides = {}
    for x, y in cells[inside]:
        a, b, c, d = (x - 50, y - 50), (x + 50, y - 50), (x + 50, y + 50), (x - 50, y + 50)
        for side in ((a, b), (b, c), (c, d), (d, a)):
            if side[::-1] in sides:
                del sides[side[::-1]]
            else:
                sides[side] = True
    after = dict(sides)
    follow = {}
    for a, b in after:
        follow.setdefault(a, []).append(b)
    loops = []
    while follow:
        first = now = next(iter(follow))
        loop = []
        while now in follow:
            loop += [float(now[0]), float(now[1])]
            step = follow[now].pop()
            if not follow[now]:
                del follow[now]
            now = step
            if now == first:
                break
        loops.append(loop)
    return max(loops, key=len)


def patch():
    said, saved = read("patch"), np.load(HERE / "fits/patch.npz")
    families = {kind: {short: [] for short in FAMILY.values()} for kind in ("place", "average")}
    for row in said["families"]:
        families[row["kind"]][FAMILY[row["family"]]].append(dict(M=row["M"], gap=round(row["gap"]), off=round(row["off"], 3), bar=round(row["bar"], 3), whole=round(row["means"][-1], 4)))
    # the boxes of the middle layer, in the order east, north, time
    side, layers = 8, 5
    middle = np.arange(side * side) * layers + layers // 2
    corr = np.round(100 * saved["average_corr"][np.ix_(middle, middle)])
    curves = {short: next(r["means"] for r in said["families"] if (r["kind"], r["M"], FAMILY[r["family"]]) == ("average", side * side * layers, short)) for short in FAMILY.values()}
    together = dict(side=side, corr=pack(np.clip(corr, -100, 100), np.int8), sides=said["sides"], means={k: np.round(v, 4).tolist() for k, v in (curves | dict(exact=said["means"])).items()})
    race = read("race")
    rows = [{k: round(r[k], 3) for k in ("few", "more", "gap", "off", "bar")} for r in said["decoupled"]]
    split = dict(few=sorted({r["few"] for r in rows}), rows=rows, full=families["average"]["full"], steps=race["steps"])
    # of each guide, the run with the smallest gap at the end
    runs = {}
    for name, tried in race["runs"].items():
        best = min((r for r in tried if np.isfinite(r["curve"][-1][1])), key=lambda r: np.mean([g for _, g in r["curve"][-10:]]))
        runs[name] = dict(rate=best["rate"], milliseconds=round(best["milliseconds"], 2), curve=[[t, round(g, 2)] for t, g in best["curve"]])
    return families | dict(exact=said["means"][-1]), together, split, dict(turns=race["turns"], runs=runs)


def whole():
    said, saved = read("whole"), np.load(HERE / "fits/whole.npz")
    wet, n = saved["wet"], len(saved["wet"])

    def layer(values, step):
        out = np.full(n, NONE, np.uint8)
        out[wet] = np.clip(np.round(values * step), 0, 253)
        return pack(out, np.uint8)

    result = dict(mean=[layer(v, 4) for v in saved["mean"]], sd=[layer(v, 30) for v in saved["sd"]], off=around(saved["cells"], saved["off"]))
    series = np.array(said["average"]["water"])
    low, high = 10 * np.floor((series[:, 1] - 4).min() / 10), 10 * np.ceil((series[:, 1] + 4).max() / 10)
    water = dict(hours=series[:, 0].tolist(), mean=series[:, 1].round(3).tolist(), low=low, high=high, area=said["area"])
    water |= {short: series[:, 2 + k].round(4).tolist() for k, short in enumerate(FAMILY.values())}
    passes = [dict(s=SATELLITES.index(p["satellite"]), h=round(p["hour"], 1), m=round(p["mean"], 3), b=round(p["bar"], 3)) for p in said["passes"]]
    return result, water, dict(names=SATELLITES, passes=passes)


def figure_data():
    land, net = outline()
    families, together, split, race = patch()
    result, water, hidden = whole()
    return dict(land=land, net=net, seen=seen(), together=together, race=race, split=split, families=families, result=result, water=water, hidden=hidden)


def source():
    """The module without its numbers: the tools of three other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", file.read_text(encoding="utf-8"), re.M)[0] for file, names in BORROWED.items() for name in names)
    top = "// The figures of 'gp_guides.md': written by geobench's reports/gp-sky-river/draw.py.\n"
    mine = (HERE / "river.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", palette, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "guides.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
