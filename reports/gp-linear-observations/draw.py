"""The figures of linear observations, from the saved fits. Nothing is fitted here.

    pixi run dvc repro reports/gp-linear-observations/dvc.yaml:draw

Writes `html/<figure>.html`, one figure a file, and `html/linear.mjs`, the module with every figure that
pyrox's page loads (`docs/gp/figures/linear.mjs`). The small tools that draw a slider, a plot or a legend,
and the styles, are the introduction's (`../gp-four-forms/`); the colours of a map are the Kuroshio's
(`../gp-many-functions/many.js`).
"""

import base64
import json
import re

import numpy as np
import pandas as pd
from fit import LINE_NORTH, ON_PAGE, SHOWN, measured_errors
from model import HERE, Blurred, Day, Sea, matern52, tables, to_km


INTRO, KUROSHIO = HERE.parent / "gp-four-forms", HERE.parent / "gp-many-functions"
FIGURES = {
    "start": "Microwave pixels next to the ice",
    "matrix": "One covariance for four kinds of readings",
    "beam": "What a footprint does",
    "edge": "The edge of the ice as a reading",
    "slope": "A front is a slope",
    "maps": "Four maps of 21 March",
}
BORROWED = ("unpack", "range", "spaced", "choose", "rgb", "palette", "css", "spot")  # of many.js
SEA_KM = 50.0  # the sea of the footprint's figure
BESIDE = 12.0  # km: how far from the line a reading may be to be shown with it


def pack(values, scale=1):
    """Whole numbers in base64, and their scale."""
    whole = np.round(np.asarray(values, float) * scale)
    assert np.abs(whole).max() < 2**15
    return dict(v=base64.b64encode(whole.astype(np.int16).tobytes()).decode(), s=scale)


def rounded(values, digits):
    return np.round(np.asarray(values, float), digits).tolist()


def open_npz(name):
    with np.load(HERE / "fits" / name) as saved:
        return {key: saved[key] for key in saved.files}


def four_kinds(size, wide, along):
    """Correlations of values, pixels, edge points and slopes at the same places on a line."""
    blurred, step = Blurred(wide), 1e-2
    gap = along[:, None] - along[None]
    d = np.abs(gap)

    def slope(f):
        return (f(np.abs(gap + step)) - f(np.abs(gap - step))) / (2 * step)

    point, pixel, both = (lambda r: matern52(r, wide)), blurred.one, blurred.two
    bend = -(point(np.abs(gap + step)) - 2 * point(d) + point(np.abs(gap - step))) / step**2
    left = {("p", "p"): point(d), ("p", "a"): pixel(d), ("a", "a"): both(d), ("s", "p"): slope(point), ("s", "a"): slope(pixel), ("s", "s"): bend}
    kinds = ("p", "a", "p", "s")
    whole = np.block([[left[r, c] if (r, c) in left else left[c, r].T for c in kinds] for r in kinds])
    scale = np.sqrt(np.diag(whole))
    return whole / np.outer(scale, scale)


def figure_data():
    day, maps, line = Day(tables(), SHOWN), open_npz("maps.npz"), open_npz("line.npz")
    scores = pd.read_csv(HERE / "fits/scores.csv").query("day == @SHOWN").set_index("model")
    edges = pd.read_csv(HERE / "fits/edge.csv").sort_values("edge_sd", ascending=False)
    at = to_km(maps["lon"], maps["lat"])
    grid = {f"{name}_{what}": pack(maps[f"{name}_{what}"], 10000 if what == "front" else 1000) for name in ON_PAGE for what in ("mean", "sd", "front")}
    for name in ON_PAGE:
        row = scores.loc[name]
        sea = Sea(day.x, day.y, day.edge, name, measured_errors(SHOWN))
        sea.settings = row[["size", "width_km"]].to_numpy(float)
        sea.L, sea.white, sea.ones, sea.mean, _ = sea.solve(np.log(np.r_[sea.settings, np.nan_to_num(row["noise"], nan=1.0)]))
        grid[f"{name}_at"] = pack(sea.predict(day.s)[0], 1000)

    near_line = day.line[np.abs(day.line[:, 1] - LINE_NORTH) < 15]
    ice = np.interp(LINE_NORTH, *near_line[np.argsort(near_line[:, 1])].T[::-1])  # where the line leaves the ice
    x = line["east"] - ice
    order = np.argsort(-line["edge_sd"])

    def beside(at_, values):
        here = (np.abs(at_[:, 1] - LINE_NORTH) < BESIDE) & (at_[:, 0] < line["east"][-1]) & np.isfinite(values)
        return [[round(float(a), 1), round(float(b), 4)] for a, b in zip(at_[here, 0] - ice, values[here], strict=True)]

    full, d = np.arange(0, 101, 5), np.arange(0, 201, 5.0)
    blurs = [Blurred(SEA_KM, max(f, 1e-3) / 2.35482) for f in full]
    match = pd.read_csv(HERE / "fits/blur.csv").pivot(index="footprint_km", columns="day", values="spread")
    size, wide = scores.loc["averages_edge", ["size", "width_km"]]
    matrix = four_kinds(size, wide, np.arange(14) * 25.0)
    blocks = np.abs(matrix).reshape(4, 14, 4, 14).max((1, 3))
    return dict(
        pixels=dict(x=pack(day.x[:, 0], 10), y=pack(day.x[:, 1], 10), t=pack(day.y, 100)),
        infrared=dict(x=pack(day.s[:, 0], 10), y=pack(day.s[:, 1], 10), t=pack(day.t, 100)),
        ice=rounded(day.ice, 0), land=rounded(day.land, 0), edge=rounded(day.edge, 1),
        grid=dict(x=pack(at[:, 0], 10), y=pack(at[:, 1], 10), w=pack(11.12 * np.cos(np.radians(maps["lat"])), 100)),
        maps=grid,
        scores={name: dict(rms=float(scores.loc[name, "rms_all"]), inside=float(scores.loc[name, "inside_all"])) for name in ON_PAGE},
        matrix=dict(places=14, values=pack(matrix, 1000), largest=rounded(blocks, 3)),
        beam=dict(one=[rounded(b.one(d), 4) for b in blurs], two=[rounded(b.two(d), 4) for b in blurs], full=match.index.tolist(), match={str(k): rounded(v, 4) for k, v in match.items()}),
        line=dict(
            x=rounded(x, 1), pixels=beside(day.x, day.y), infrared=beside(day.s, day.t), slopes=beside(day.s, day.slope_seen()[:, 0]),
            edge=dict(sd=[None if np.isinf(v) else float(v) for v in edges["edge_sd"]], mean=rounded(line["edge_mean"][order], 3), band=rounded(line["edge_band"][order], 3), error=rounded(edges["rms_ice"], 3), inside=rounded(edges["inside_ice"], 3)),
            models={name: {what: rounded(line[f"{name}_{what}"], 4) for what in ("mean", "sd", "slope", "slope_sd")} for name in ON_PAGE},
        ),
    )  # fmt: skip


def source():
    """The module without its numbers: the introduction's tools, the Kuroshio's colours, then this report's figures."""
    intro, kuroshio = ((folder / name).read_text(encoding="utf-8") for folder, name in ((INTRO, "start.js"), (KUROSHIO, "many.js")))
    colours = re.search(r"^const COLOURS = `.*?`;$", intro, re.S | re.M)[0]
    tools = intro[intro.index("// ---- small tools") : intro.index("// ---- the model")]
    tools = re.sub(r"^const place = .*\n", "", tools, flags=re.M)  # only for the ring
    borrowed = "\n".join(re.search(rf"^(?:const|function) {name}\b.*$", kuroshio, re.M)[0] for name in BORROWED)
    top = "// The figures of 'gp_linear.md': written by geobench's reports/gp-linear-observations/draw.py.\n"
    mine = (HERE / "linear.js").read_text(encoding="utf-8")
    return "\n".join([top + "const DATA = JSON.parse(`__DATA__`);", colours, tools, borrowed, mine, intro[intro.index("export default") :]])


if __name__ == "__main__":
    shell = re.search(r'^PAGE = """(.*?)"""$', (INTRO / "draw.py").read_text(encoding="utf-8"), re.S | re.M)[1]
    module = source().replace("__DATA__", json.dumps(figure_data(), separators=(",", ":"), allow_nan=False))
    style = (INTRO / "start.css").read_text(encoding="utf-8").replace(":host", ":root")
    folder = HERE / "html"
    folder.mkdir(exist_ok=True)
    (folder / "linear.mjs").write_text(module, encoding="utf-8")
    for name, title in FIGURES.items():
        page = shell.format(title=title, css=style, script=module.replace("export default", "const figures ="), model=json.dumps([["figure", name], ["alt", title]]))
        (folder / f"{name}.html").write_text(page, encoding="utf-8")
    print({path.name: path.stat().st_size for path in sorted(folder.iterdir())})
