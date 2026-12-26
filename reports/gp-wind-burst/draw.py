"""The figures of the page on Gaussian sites, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-wind-burst/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/sites.mjs`, the module with every figure that pyrox's page loads
(`docs/gp/figures/sites.mjs`). The small tools that draw a slider, a plot or a legend, and the styles, are the introduction's
(`../gp-four-forms/start.js` and `start.css`), and a few more come from `../gp-many-functions/many.js`,
`../gp-two-coasts/graph.js` and `../gp-ozone-hole/ozone.js`. The single reading, the Gauss–Hermite points and the straight
line through a bent function are computed in the browser.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np


HERE = Path(__file__).parent
INTRO, KUROSHIO, COASTS, OZONE = (HERE.parent / name for name in ("gp-four-forms", "gp-many-functions", "gp-two-coasts", "gp-ozone-hole"))
BORROWED = {KUROSHIO / "many.js": ("unpack", "range", "spaced", "choose", "rgb"), COASTS / "graph.js": ("mix", "onTheme", "scale"), OZONE / "ozone.js": ("halves",)}
START, DAYS, PLACES, DOTS = 240.0, 10, 9, 160  # hours since 25 September; days on the map; places and draws in the figure of the judge
DEGREE, RISE = 111.2, np.log(10 / 1.5e-4) / np.log(4 / 1.5e-4)  # as in model.py, which needs jax
FIGURES = {
    "data": "Speeds, buoys, and what ASCAT saw",
    "ring": "One speed and what we believe",
    "hermite": "A few points instead of an integral",
    "growth": "Points and errors against the dimension",
    "straight": "Two straight lines for a bent instrument",
    "judge": "The exact answer and three Gaussians",
    "known": "Who gains from a speed",
    "maps": "The wind over ten days",
}


def load(name):
    return json.loads((HERE / f"fits/{name}.json").read_text())


def pack(values, kind):
    values = np.round(np.asarray(values, float))
    assert np.iinfo(kind).min <= values.min() and values.max() <= np.iinfo(kind).max, "a number doesn't fit"
    return base64.b64encode(values.astype(kind).tobytes()).decode()


def file(path):
    with np.load(HERE / path) as f:
        return {k: f[k] for k in f}


def readings():
    """The three instruments: a dot every 100 km of track, an arrow for each buoy and day, and ASCAT in squares of 2.5°."""
    s, b, a = (file(f"data/{n}.npz") for n in ("speeds", "buoys", "scatterometer"))
    keep = np.flatnonzero(s["hour"] >= START)
    keep = keep[np.lexsort((s["hour"][keep], s["satellite"][keep]))]
    whole = len(keep) // 14 * 14  # 14 seconds are 100 km
    row = lambda k: s[k][keep][:whole].reshape(-1, 14)
    one = np.ptp(row("hour"), axis=1) * 3600 < 20
    speeds = {k: row(k)[one].mean(1) for k in ("hour", "lat", "lon", "speed")}
    late = b["hour"] >= START
    hour, lat, lon, east, north = (a[k][a["hour"] >= START].astype(float) for k in ("hour", "lat", "lon", "east", "north"))
    square = ((hour - START) // 24).astype(int) * 10000 + np.floor((lon - 160) / 2.5).astype(int) * 100 + np.floor((lat + 12.5) / 2.5).astype(int)
    ids, back, many = np.unique(square, return_inverse=True, return_counts=True)
    mean = lambda v: np.bincount(back, v) / many
    enough = many >= 12
    return dict(
        speeds=dict(day=pack((speeds["hour"] - START) // 24, np.uint8), lat=pack(100 * speeds["lat"], np.int16), lon=pack(100 * (speeds["lon"] - 185), np.int16), v=pack(10 * speeds["speed"], np.uint8)),
        buoys=np.round(np.stack([(b["hour"][late] - START) // 24, b["lat"][late], b["lon"][late] - 185, RISE * b["east"][late], RISE * b["north"][late]], 1), 1).tolist(),
        ascat=dict(day=pack((ids // 10000)[enough], np.uint8), i=pack((ids // 100 % 100)[enough], np.uint8), j=pack((ids % 100)[enough], np.uint8), u=pack(10 * mean(east)[enough], np.int16), v=pack(10 * mean(north)[enough], np.int16)),
        cells=int(len(hour)), seconds=len(keep),
    )  # fmt: skip


def places():
    """Nine pieces of track from the second piece of two days: from no idea of the direction to a good one."""
    j = file("fits/judge.npz")
    known = np.hypot(*j["buoys_mean"].T) / np.sqrt((j["buoys_sd"] ** 2).mean(1))
    own = lambda name: np.stack([j[f"{name}_cov"].reshape(-1, 4, 2, 4, 2)[:, k, :, k] for k in range(4)], 1).reshape(-1, 2, 2)
    covs = {n: own(n) for n in ("round_1", "round_10", "slope_10")}
    # one piece in the middle of each reading, sorted
    middle = np.arange(1, len(known), 4)
    middle = middle[np.argsort(known[middle])]
    out = []
    for n in middle[(np.linspace(0.02, 0.9, PLACES) * len(middle)).astype(int)]:
        x, d = j["where"][n], j["draws"][n, ::max(1, j["draws"].shape[1] // DOTS)]
        ways = {w: np.round([*j[f"{w}_mean"][n], *covs[w][n][[0, 0, 1], [0, 1, 1]]], 2).tolist() for w in covs}
        ways["buoys"] = np.round([*j["buoys_mean"][n], j["buoys_sd"][n, 0] ** 2, 0, j["buoys_sd"][n, 1] ** 2], 2).tolist()
        ways["exact"] = np.round([*j["mean"][n], *j["sd"][n]], 2).tolist()
        out.append(dict(lat=round(float(x[1] / DEGREE), 1), lon=round(float(185 + x[0] / DEGREE), 1), hour=round(float(x[2] - START), 1), known=round(float(known[n]), 1), speed=round(float(j["speed"][n // 4]), 1), draws=np.round(d, 1).tolist(), ways=ways))
    return out


def belts():
    """The mean wind of each day in two belts, in the same squares of 2°: ASCAT, only the buoys, and buoys with speeds."""
    m, a = file("fits/maps.npz"), file("data/scatterometer.npz")
    keep = a["hour"] >= START
    hour, lat, lon, east, north = (a[k][keep].astype(float) for k in ("hour", "lat", "lon", "east", "north"))
    day, square = ((hour - START) // 24).astype(int), ((lat + 13) // 2).astype(int) * 25 + ((lon - 160) // 2).astype(int)
    out = {}
    for name, south, end in (("equator", -3, 3), ("south", -13, -7)):
        rows = []
        for d in range(DAYS):
            here = (day == d) & (lat > south) & (lat < end)
            many = np.bincount(square[here], minlength=325)
            seen = [np.bincount(square[here], v[here], minlength=325)[many > 3] / many[many > 3] for v in (east, north)]
            said = [m[f"{w}_mean"].reshape(DAYS, 2, 325, 2)[d].mean(0)[many > 3].mean(0) for w in ("buoys", "round_1")]
            rows.append([round(float(v), 1) for v in (*(k.mean() for k in seen), *said[0], *said[1])])
        out[name] = rows
        print(name, "ASCAT, buoys, buoys and speeds:", np.mean(rows, 0).round(2).tolist())
    return out


def maps():
    m = file("fits/maps.npz")
    shape = (len(m["hours"]), len(m["lat"]), len(m["lon"]))
    out = dict(lat=m["lat"].tolist(), lon=m["lon"].tolist(), hours=m["hours"].tolist())
    for way in ("buoys", "round_1"):
        mean, cov = m[f"{way}_mean"].reshape(*shape, 2), m[f"{way}_cov"].reshape(*shape, 2, 2)
        out[way] = dict(u=pack(10 * mean[..., 0], np.int16), v=pack(10 * mean[..., 1], np.int16), sd=pack(10 * np.sqrt(np.trace(cov, axis1=-2, axis2=-1) / 2), np.uint8))
    return out


def figure_data():
    said, rules = load("maps"), load("rules")
    names = ("slope_10", "round_1", "round_2", "round_10")
    known = [dict(low=b["low"], high=b["high"], share=b["share"], ways={n: dict(gain=round(b["ways"][n]["log"] - b["ways"]["buoys"]["log"], 3), east=b["ways"][n]["rmse"][0], north=b["ways"][n]["rmse"][1]) for n in ("buoys", *names)}) for b in said["known"]]
    return dict(data=readings(), rules=rules["rows"], line=dict(mean=rules["line"]["mean"], sd=rules["line"]["sd"], exact={k: v["exact"] for k, v in rules["line"]["cases"].items()}), judge=places(), known=known, belts=belts(), maps=maps())


def source():
    """The module without its numbers: the tools of other reports, then this report's figures."""
    intro = (INTRO / "start.js").read_text(encoding="utf-8")
    palette = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", path.read_text(encoding="utf-8"), re.M)[0] for path, names in BORROWED.items() for name in names)
    top = "// The figures of 'gp_sites.md': written by geobench's reports/gp-wind-burst/draw.py.\n"
    mine = (HERE / "sites.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", palette, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":")))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "sites.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({name: (folder / f"{name}.html").stat().st_size for name in FIGURES})
